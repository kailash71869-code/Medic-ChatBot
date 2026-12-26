import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from src.helper import download_hugging_face_embeddings, text_split
from src.medical_answer import clean_pdf_chunk, is_junk_chunk

logging.getLogger("pypdf").setLevel(logging.ERROR)

DEFAULT_DATA_DIR = BASE_DIR / "Data"
TRACKER_NAME = ".indexed_pdfs.json"


def _load_tracker(data_path: Path) -> dict:
    tracker_file = data_path / TRACKER_NAME
    if not tracker_file.exists():
        return {}
    try:
        data = json.loads(tracker_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_tracker(data_path: Path, tracker: dict) -> None:
    tracker_file = data_path / TRACKER_NAME
    tracker_file.write_text(json.dumps(tracker, indent=2), encoding="utf-8")


def _pdf_signature(pdf_path: Path) -> dict:
    stat = pdf_path.stat()
    return {"size": stat.st_size, "mtime": int(stat.st_mtime)}


def _wait_until_index_ready(pc: Pinecone, index_name: str, timeout: int = 60) -> None:
    """Wait for a newly created serverless Pinecone index to report ready."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        info = pc.describe_index(index_name)
        status = getattr(info, "status", None)
        ready = False
        if isinstance(status, dict):
            ready = bool(status.get("ready"))
        elif status is not None:
            ready = bool(getattr(status, "ready", False))
        if ready:
            return
        time.sleep(1.5)


def store_index(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    index_name: str | None = None,
    force: bool = False,
    single_file: str | Path | None = None,
):
    """Index PDFs into Pinecone, automatically uploading only NEW/changed PDFs unless force=True.

    To add more PDFs later: drop them into Data/ and run `python src/store_index.py`.
    """
    load_dotenv(BASE_DIR / ".env")

    resolved_index = (index_name or os.environ.get("PINECONE_INDEX_NAME") or "medical-chatbot").strip()
    pinecone_api_key = (os.environ.get("PINECONE_API_KEY") or "").strip().strip('"').strip("'")
    if not pinecone_api_key:
        raise ValueError("PINECONE_API_KEY is not set in environment or .env")
    os.environ["PINECONE_API_KEY"] = pinecone_api_key

    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    if single_file:
        target = Path(single_file)
        if not target.exists():
            raise FileNotFoundError(f"PDF file not found: {target}")
        pdf_files = [target]
    else:
        pdf_files = sorted(data_path.glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in: {data_path}")

    pc = Pinecone(api_key=pinecone_api_key)

    if not pc.has_index(resolved_index):
        print(f"Creating Pinecone index '{resolved_index}'...", flush=True)
        pc.create_index(
            name=resolved_index,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1",
            ),
        )
        _wait_until_index_ready(pc, resolved_index)

    index = pc.Index(resolved_index)
    stats = index.describe_index_stats()
    existing_count = (
        stats.get("total_vector_count", 0)
        if isinstance(stats, dict)
        else getattr(stats, "total_vector_count", 0)
    )

    tracker = _load_tracker(data_path)
    # Seed tracker for the pre-existing PDF if vectors already exist and no tracker was created yet
    if existing_count > 0 and not tracker and not force and not single_file and len(pdf_files) == 1:
        only_pdf = pdf_files[0]
        tracker[only_pdf.name] = _pdf_signature(only_pdf)
        _save_tracker(data_path, tracker)
        print(
            f"Index '{resolved_index}' already has {existing_count} vectors ({only_pdf.name} marked indexed).",
            flush=True,
        )
        embeddings = download_hugging_face_embeddings()
        return PineconeVectorStore.from_existing_index(index_name=resolved_index, embedding=embeddings)

    pending_pdfs = [
        p for p in pdf_files if force or tracker.get(p.name) != _pdf_signature(p)
    ]

    if not pending_pdfs:
        print(
            f"All {len(pdf_files)} PDF(s) are already indexed in '{resolved_index}' ({existing_count} vectors). "
            "Add a new PDF to Data/ or pass --force to re-index.",
            flush=True,
        )
        embeddings = download_hugging_face_embeddings()
        return PineconeVectorStore.from_existing_index(index_name=resolved_index, embedding=embeddings)

    embeddings = download_hugging_face_embeddings()
    vectorstore = PineconeVectorStore(index=index, embedding=embeddings)

    for pdf_idx, pdf_path in enumerate(pending_pdfs, start=1):
        print(f"[{pdf_idx}/{len(pending_pdfs)}] Loading {pdf_path.name}...", flush=True)
        docs = PyPDFLoader(str(pdf_path)).load()
        raw_chunks = text_split(docs)

        chunks = []
        skipped = 0
        for chunk in raw_chunks:
            cleaned = clean_pdf_chunk(chunk.page_content)
            if not cleaned or is_junk_chunk(cleaned):
                skipped += 1
                continue
            chunk.page_content = cleaned
            chunks.append(chunk)

        if not chunks:
            print(f"  -> No usable text chunks found in {pdf_path.name}, skipping.", flush=True)
            continue

        batch_size = 200
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectorstore.add_documents(batch)

        tracker[pdf_path.name] = _pdf_signature(pdf_path)
        _save_tracker(data_path, tracker)
        print(
            f"  -> Upserted {len(chunks)} clean chunks from {pdf_path.name} (skipped {skipped} junk chunks)",
            flush=True,
        )

    print("Indexing complete!", flush=True)
    return vectorstore


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index medical PDFs into Pinecone.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Folder containing PDF files")
    parser.add_argument("--file", default=None, help="Index a single PDF file")
    parser.add_argument("--index", default=None, help="Pinecone index name (defaults to PINECONE_INDEX_NAME)")
    parser.add_argument("--force", action="store_true", help="Re-index PDFs even if already tracked")
    args = parser.parse_args()
    store_index(data_dir=args.data_dir, index_name=args.index, force=args.force, single_file=args.file)
