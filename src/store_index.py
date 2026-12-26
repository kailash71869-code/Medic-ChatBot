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
):
    """Load PDFs, clean and split into chunks, create Pinecone index if needed, and upsert vectors."""
    load_dotenv(BASE_DIR / ".env")

    resolved_index = (index_name or os.environ.get("PINECONE_INDEX_NAME") or "medical-chatbot").strip()
    pinecone_api_key = (os.environ.get("PINECONE_API_KEY") or "").strip().strip('"').strip("'")
    if not pinecone_api_key:
        raise ValueError("PINECONE_API_KEY is not set in environment or .env")
    os.environ["PINECONE_API_KEY"] = pinecone_api_key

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
    existing_count = stats.get("total_vector_count", 0) if isinstance(stats, dict) else getattr(stats, "total_vector_count", 0)

    if existing_count > 0:
        print(f"Index '{resolved_index}' already has {existing_count} vectors. Skipping upload.", flush=True)
        embeddings = download_hugging_face_embeddings()
        return PineconeVectorStore.from_existing_index(
            index_name=resolved_index,
            embedding=embeddings,
        )

    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    pdf_files = sorted(data_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {data_path}")

    embeddings = download_hugging_face_embeddings()
    vectorstore = PineconeVectorStore(index=index, embedding=embeddings)

    for pdf_idx, pdf_path in enumerate(pdf_files, start=1):
        print(f"[{pdf_idx}/{len(pdf_files)}] Loading {pdf_path.name}...", flush=True)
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
        print(
            f"  -> Upserted {len(chunks)} clean chunks from {pdf_path.name} (skipped {skipped} junk chunks)",
            flush=True,
        )

    print("Indexing complete!", flush=True)
    return vectorstore


if __name__ == "__main__":
    store_index()
