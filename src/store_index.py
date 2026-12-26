import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from src.helper import download_hugging_face_embeddings, text_split

logging.getLogger("pypdf").setLevel(logging.ERROR)

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "Data"


def store_index(data_dir: str | Path = DEFAULT_DATA_DIR, index_name: str = "medical-chatbot"):
    """Load PDFs, split into chunks, create Pinecone index if needed, and upsert vectors."""
    load_dotenv()

    pinecone_api_key = os.environ.get("PINECONE_API_KEY")
    if not pinecone_api_key:
        raise ValueError("PINECONE_API_KEY is not set in environment or .env")
    os.environ["PINECONE_API_KEY"] = pinecone_api_key

    pc = Pinecone(api_key=pinecone_api_key)

    if not pc.has_index(index_name):
        print(f"Creating Pinecone index '{index_name}'...", flush=True)
        pc.create_index(
            name=index_name,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1",
            ),
        )

    index = pc.Index(index_name)
    embeddings = download_hugging_face_embeddings()
    stats = index.describe_index_stats()
    existing_count = stats.get("total_vector_count", 0)
    if existing_count > 0:
        print(f"Index '{index_name}' already has {existing_count} vectors. Skipping upload.", flush=True)
        return PineconeVectorStore.from_existing_index(
            index_name=index_name,
            embedding=embeddings,
        )

    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    pdf_files = sorted(data_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {data_path}")

    vectorstore = PineconeVectorStore(index=index, embedding=embeddings)

    for pdf_idx, pdf_path in enumerate(pdf_files, start=1):
        print(f"[{pdf_idx}/{len(pdf_files)}] Loading {pdf_path.name}...", flush=True)
        docs = PyPDFLoader(str(pdf_path)).load()
        chunks = text_split(docs)
        batch_size = 200
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectorstore.add_documents(batch)
        print(f"  -> Upserted {len(chunks)} chunks from {pdf_path.name}", flush=True)

    print("Indexing complete!", flush=True)
    return vectorstore


if __name__ == "__main__":
    store_index()
