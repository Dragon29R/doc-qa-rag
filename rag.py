"""Local PDF Retrieval-Augmented Generation (RAG) pipeline and CLI."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
import time

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
import numpy as np
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = os.getenv("MODEL", "gemini-3.5-flash-lite")
DEFAULT_DB_PATH = "chroma_db"
DEFAULT_COLLECTION = "docs_clean"
DEFAULT_LOG_FILE = "retrieval_logs.jsonl"

LOWER = "a-záàâãçéêíóôõúü"

# Inclusive 1-indexed PDF page ranges to exclude when building cleaned indices.
SKIP: dict[str, list[tuple[int, int]]] = {
    "Automated_Dressing_Saturation_Analysis.pdf": [(10, 16), (85, 88)],
    "league-of-legends-beginners-guide_compress.pdf": [(2, 5), (34, 36)],
    "python.pdf": [],
    "Revolucao_cravos.pdf": [(20, 22)],
}


class DecomposedQuery(BaseModel):
    sub_queries: list[str]


# ---------------------------------------------------------------------------
# Client & Vector Store Helpers
# ---------------------------------------------------------------------------


def get_client() -> genai.Client:
    return genai.Client()


def get_collection(db_path: str = DEFAULT_DB_PATH, name: str = DEFAULT_COLLECTION):
    db = chromadb.PersistentClient(path=db_path)
    return db.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


# ---------------------------------------------------------------------------
# Ingestion, Cleaning & Indexing
# ---------------------------------------------------------------------------


def in_skip(
    source: str,
    page: int,
    skip_map: dict[str, list[tuple[int, int]]] = SKIP,
) -> bool:
    return any(a <= page <= b for a, b in skip_map.get(source, []))


def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")                                   # soft hyphens
    text = re.sub(rf"([{LOWER}])-\n([{LOWER}])", r"\1\2", text)         # "nor-\nmally" -> "normally"
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)                        # single newline -> space
    text = re.sub(r"[ \t]+", " ", text)                                 # collapse spaces
    return text.strip()


def load_pages(
    folder: str = "data",
    clean: bool = True,
    skip_map: dict[str, list[tuple[int, int]]] = SKIP,
) -> list[dict]:
    pages = []
    pdf_files = sorted(Path(folder).glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in '{folder}'")

    for pdf in pdf_files:
        reader = PdfReader(pdf)
        for i, page in enumerate(reader.pages, start=1):
            if clean and in_skip(pdf.name, i, skip_map):
                continue
            text = page.extract_text() or ""
            if clean:
                text = clean_text(text)
            pages.append({"source": pdf.name, "page": i, "text": text})
    return pages


def chunk_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            last_space = text.rfind(" ", start, end)
            if last_space > start + size // 2:
                end = last_space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = end - overlap
    return chunks


def build_chunks(
    pages: list[dict],
    size: int = 800,
    overlap: int = 100,
    min_len: int = 100,
) -> list[dict]:
    chunks = []
    for p in pages:
        for n, piece in enumerate(chunk_text(p["text"], size, overlap), start=1):
            if len(piece) < min_len:
                continue
            chunks.append({
                "id": f'{p["source"]}-p{p["page"]}-c{n}',
                "text": piece,
                "source": p["source"],
                "page": p["page"],
            })
    assert len({c["id"] for c in chunks}) == len(chunks), "duplicate chunk ids"
    return chunks


def get_embeddings(
    client: genai.Client,
    texts: list[str],
    task: str = "RETRIEVAL_DOCUMENT",
    model: str = EMBEDDING_MODEL,
) -> np.ndarray:
    response = client.models.embed_content(
        model=model,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task),
    )
    assert len(response.embeddings) == len(texts), "embedding count mismatch"
    return np.array([e.values for e in response.embeddings])


def embed_and_store(
    client: genai.Client,
    chunks: list[dict],
    col,
    batch_size: int = 50,
    per_minute: int = 90,
) -> None:
    if not chunks:
        print("No chunks to store.")
        return

    done = set(col.get(ids=[c["id"] for c in chunks])["ids"])
    todo = [c for c in chunks if c["id"] not in done]
    print(f"{len(done)} already stored, {len(todo)} to embed")

    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        for attempt in range(4):
            try:
                vecs = get_embeddings(client, [c["text"] for c in batch]).tolist()
                break
            except Exception as e:
                wait = 20 * (attempt + 1)
                print(f"failed: {str(e)[:100]} | retrying in {wait}s")
                time.sleep(wait)
        else:
            raise RuntimeError("batch failed after 4 attempts")

        col.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=vecs,
            metadatas=[{"source": c["source"], "page": c["page"]} for c in batch],
        )
        stored = min(i + batch_size, len(todo))
        print(f"stored {stored}/{len(todo)}")
        if stored < len(todo):
            time.sleep(60 * len(batch) / per_minute)


# ---------------------------------------------------------------------------
# Retrieval & Query Decomposition
# ---------------------------------------------------------------------------


def retrieve(
    client: genai.Client,
    col,
    question: str,
    k: int = 4,
    verbose: bool = False,
) -> list[dict]:
    qv = get_embeddings(client, [question], task="RETRIEVAL_QUERY")[0].tolist()
    res = col.query(
        query_embeddings=[qv],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    chunks_retrieved = []
    if verbose:
        print(f"\n=== Chunks Retrieved for: '{question}' ===")
    for cid, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        item = {
            "id": cid,
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "distance": round(float(dist), 4),
        }
        chunks_retrieved.append(item)
        if verbose:
            print(f"[{item['distance']:.3f}] {item['source']} (p. {item['page']}) | ID: {item['id']}")
            print(f"{item['text'][:200]}...\n---")

    return chunks_retrieved


def decompose_query(
    client: genai.Client,
    question: str,
    model: str = GENERATION_MODEL,
) -> list[str]:
    system_instruction = (
        "You are a search query optimizer. Break the user's complex, multi-part question "
        "into independent, single-topic questions that are optimized for semantic vector search. "
        "If the question is already simple and single-topic, return a list containing just that question."
    )

    response = client.models.generate_content(
        model=model,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=DecomposedQuery,
        ),
    )

    parsed = json.loads(response.text)
    sub_queries = [q.strip() for q in parsed.get("sub_queries", []) if q.strip()]
    return sub_queries or [question]


def retrieve_multi(
    client: genai.Client,
    col,
    question: str,
    k_per_query: int = 4,
    include_original: bool = True,
    verbose: bool = False,
) -> list[dict]:
    sub_queries = decompose_query(client, question)

    # Keep the original full query alongside sub-queries (deduplicated) so context
    # that ranks better on the combined query is not lost during decomposition.
    raw_queries = ([question] + sub_queries) if include_original else list(sub_queries)
    seen: set[str] = set()
    queries: list[str] = []
    for q in raw_queries:
        q_clean = q.strip()
        key = q_clean.lower()
        if q_clean and key not in seen:
            seen.add(key)
            queries.append(q_clean)

    if verbose:
        print(f"\n[Query Decomposition] Original: '{question}'")
        print(f"[Query Decomposition] Queries executed: {queries}")

    all_chunks: dict[str, dict] = {}
    for q in queries:
        chunks = retrieve(client, col, q, k=k_per_query, verbose=verbose)
        for c in chunks:
            cid = c["id"]
            if cid not in all_chunks or c["distance"] < all_chunks[cid]["distance"]:
                all_chunks[cid] = c

    final_chunks = sorted(all_chunks.values(), key=lambda c: c["distance"])
    if verbose:
        print(f"\n[Query Decomposition] Total unique chunks retrieved: {len(final_chunks)}\n")

    return final_chunks


# ---------------------------------------------------------------------------
# Logging & Generation
# ---------------------------------------------------------------------------


def log_call(
    question: str,
    chunks: list[dict],
    answer: str,
    log_file: str = DEFAULT_LOG_FILE,
) -> None:
    record = {
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "retrieved_chunks": chunks,
        "answer": answer,
    }
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_answer(
    client: genai.Client,
    col,
    question: str,
    k: int = 4,
    decompose: bool = True,
    include_original: bool = True,
    model: str = GENERATION_MODEL,
    log_file: str | None = DEFAULT_LOG_FILE,
    verbose: bool = False,
) -> dict:
    if decompose:
        chunks = retrieve_multi(
            client,
            col,
            question,
            k_per_query=k,
            include_original=include_original,
            verbose=verbose,
        )
    else:
        chunks = retrieve(client, col, question, k=k, verbose=verbose)

    blocks_context = [
        f"[File: {c['source']}, Page: {c['page']}]\n{c['text']}" for c in chunks
    ]
    context_str = "\n\n---\n\n".join(blocks_context)

    prompt_system = (
        "You are a rigorous question-answering assistant.\n"
        "Mandatory Rules:\n"
        "1. Only answer based on the context given below.\n"
        "2. If the answer isn't explicit in the context, answer with "
        "'I can't answer based on the given documents.'. Do not invent information or use external knowledge.\n"
        "3. You are allowed to give partial answers. If the context only supports part of a multi-part question, "
        "answer what you can and explicitly state which part you cannot answer based on the documents.\n"
        "4. Always cite the file and page from which you got the information in the body of the answer "
        "(format: [File: name.pdf, Page: X])."
    )

    prompt_user = f"CONTEXT:\n{context_str}\n\nQUESTION: {question}"

    response = client.models.generate_content(
        model=model,
        contents=prompt_user,
        config=types.GenerateContentConfig(
            system_instruction=prompt_system,
            temperature=0.1,
        ),
    )

    text_answer = (response.text or "").strip()
    sources = sorted({f"{c['source']} (p. {c['page']})" for c in chunks})
    final_answer = (
        f"{text_answer}\n\nRetrieved sources:\n"
        + "\n".join(f"- {s}" for s in sources)
    )

    if log_file:
        log_call(question, chunks, text_answer, log_file=log_file)

    return {
        "answer": text_answer,
        "sources": sources,
        "chunks": chunks,
        "formatted_output": final_answer,
    }


# ---------------------------------------------------------------------------
# CLI Commands
# ---------------------------------------------------------------------------


def _ensure_populated(col, collection_name: str) -> None:
    if col.count() == 0:
        print(
            f"Collection '{collection_name}' is empty. "
            f"Run 'python rag.py index --collection {collection_name}' first.",
            file=sys.stderr,
        )
        sys.exit(1)


def cmd_index(args: argparse.Namespace) -> None:
    client = get_client()
    col = get_collection(args.db, args.collection)

    pages = load_pages(folder=args.data, clean=not args.no_clean)
    chunks = build_chunks(pages, size=args.chunk_size, overlap=args.overlap)
    print(f"Loaded {len(pages)} pages -> {len(chunks)} chunks (clean={not args.no_clean})")

    if args.save_chunks:
        with open(args.save_chunks, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        print(f"Saved chunks to {args.save_chunks}")

    embed_and_store(client, chunks, col, batch_size=args.batch_size)
    print(f"Collection '{args.collection}' now has {col.count()} items.")


def cmd_ask(args: argparse.Namespace) -> None:
    client = get_client()
    col = get_collection(args.db, args.collection)
    _ensure_populated(col, args.collection)

    result = generate_answer(
        client,
        col,
        args.question,
        k=args.k,
        decompose=not args.single,
        include_original=not args.no_original,
        log_file=None if args.no_log else args.log_file,
        verbose=args.verbose,
    )
    print(result["formatted_output"])


def cmd_chat(args: argparse.Namespace) -> None:
    client = get_client()
    col = get_collection(args.db, args.collection)
    _ensure_populated(col, args.collection)

    mode = "single" if args.single else (
        "decomp+original" if not args.no_original else "decomp-only"
    )
    print(
        f"Interactive RAG chat (collection='{args.collection}', k={args.k}, mode={mode}). "
        "Type 'exit' or 'quit' to stop.\n"
    )
    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break

        result = generate_answer(
            client,
            col,
            question,
            k=args.k,
            decompose=not args.single,
            include_original=not args.no_original,
            log_file=None if args.no_log else args.log_file,
            verbose=args.verbose,
        )
        print(f"\n{result['formatted_output']}\n")


def cmd_eval(args: argparse.Namespace) -> None:
    from rag_eval import run_eval

    client = get_client()
    col = get_collection(args.db, args.collection)
    _ensure_populated(col, args.collection)

    def pipeline(q: str) -> dict:
        return generate_answer(
            client,
            col,
            q,
            k=args.k,
            decompose=not args.single,
            include_original=not args.no_original,
            log_file=None if args.no_log else args.log_file,
            verbose=False,
        )

    run_eval(
        pipeline,
        label=args.label,
        eval_path=args.eval_set,
        out_dir=args.out_dir,
        pause=args.pause,
    )


def _add_query_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="ChromaDB directory")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="ChromaDB collection name")
    parser.add_argument("-k", type=int, default=4, help="Chunks to retrieve per query")
    parser.add_argument("--single", action="store_true", help="Disable query decomposition")
    parser.add_argument(
        "--no-original",
        action="store_true",
        help="When decomposing, search only sub-queries (exclude original full query)",
    )
    parser.add_argument("--log-file", default=DEFAULT_LOG_FILE, help="JSONL log path")
    parser.add_argument("--no-log", action="store_true", help="Disable writing to retrieval_logs.jsonl")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local PDF RAG pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Load, chunk, embed, and store PDFs into ChromaDB")
    p_index.add_argument("--data", default="data", help="Folder containing PDF files")
    p_index.add_argument("--db", default=DEFAULT_DB_PATH, help="ChromaDB directory")
    p_index.add_argument("--collection", default=DEFAULT_COLLECTION, help="ChromaDB collection name")
    p_index.add_argument("--no-clean", action="store_true", help="Skip page filtering and text normalization")
    p_index.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument_overlap = p_index.add_argument("--overlap", type=int, default=100)
    p_index.add_argument("--batch-size", type=int, default=50)
    p_index.add_argument("--save-chunks", default=None, help="Optional path to export chunks JSON")
    p_index.set_defaults(func=cmd_index)

    p_ask = sub.add_parser("ask", help="Ask a single question")
    p_ask.add_argument("question", help="Question to answer")
    _add_query_flags(p_ask)
    p_ask.add_argument("-v", "--verbose", action="store_true", help="Print retrieved chunks and distances")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="Start an interactive Q&A session")
    _add_query_flags(p_chat)
    p_chat.add_argument("-v", "--verbose", action="store_true", help="Print retrieved chunks and distances")
    p_chat.set_defaults(func=cmd_chat)

    p_eval = sub.add_parser("eval", help="Run automated evaluation against eval_set.json")
    p_eval.add_argument("--label", required=True, help="Run label for results/<label>.json and summary.csv")
    _add_query_flags(p_eval)
    p_eval.add_argument("--eval-set", default="eval_set.json", help="Path to evaluation JSON")
    p_eval.add_argument("--out-dir", default="results", help="Output directory for eval results")
    p_eval.add_argument("--pause", type=float, default=8.0, help="Seconds to pause between questions")
    p_eval.set_defaults(func=cmd_eval)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()