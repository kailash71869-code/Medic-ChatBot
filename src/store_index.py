from pathlib import Path
import logging
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyPDFLoader
from langchain_pinecone import PineconeVectorStore
from src.helper import load_pdf_file, text_split, download_hugging_face_embeddings

logging.getLogger("pypdf").setLevel(logging.ERROR)


def store_index(data_dir: str = "Data/", index_name: str = "medical-chatbot"):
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
                region="us-east-1"
            )
        )

    index = pc.Index(index_name)
    embeddings = download_hugging_face_embeddings()
    stats = index.describe_index_stats()
    existing_count = stats.get("total_vector_count", 0)
    if existing_count > 0:
        print(f"Index '{index_name}' already has {existing_count} vectors. Skipping upload.", flush=True)
        return PineconeVectorStore.from_existing_index(
            index_name=index_name,
            embedding=embeddings
        )

    pdf_files = sorted(Path(data_dir).glob("*.pdf"))
    vectorstore = PineconeVectorStore(index=index, embedding=embeddings)

    for pdf_idx, pdf_path in enumerate(pdf_files, start=1):
        print(f"[{pdf_idx}/{len(pdf_files)}] Loading {pdf_path.name}...", flush=True)
        docs = PyPDFLoader(str(pdf_path)).load()
        chunks = text_split(docs)
        batch_size = 200
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            vectorstore.add_documents(batch)
        print(f"  -> Upserted {len(chunks)} chunks from {pdf_path.name}", flush=True)

    print("Indexing complete!", flush=True)
    return vectorstore


if __name__ == "__main__":
    store_index()

