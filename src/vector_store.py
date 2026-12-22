from pathlib import Path
import os
import time
import chromadb

from dotenv import load_dotenv
from openai import OpenAI
from src.ingestion import load_documents

load_dotenv()

# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "chroma_db"

EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "medreg_regulations_v1"
BATCH_SIZE = 50


def get_collection():
    """Connect to the persistent vector database."""

    client = chromadb.PersistentClient(
        path=str(DB_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": EMBEDDING_MODEL
        }
    )

    return collection


def generate_embeddings(texts):
    """Convert text passages into numerical vectors."""

    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        timeout=120.0,
        max_retries=0
    )

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )

    embeddings = [
        item.embedding
        for item in sorted(
            response.data,
            key=lambda item: item.index
        )
    ]

    return embeddings, response.usage.total_tokens


def index_documents():
    """Generate embeddings and index regulatory documents."""

    start_time = time.perf_counter()

    chunks = load_documents()
    collection = get_collection()

    existing_ids = set(collection.get(
        include=[]
    )["ids"])

    pending_chunks = [
        chunk for chunk in chunks
        if chunk["id"] not in existing_ids
    ]

    print(f"Total document chunks: {len(chunks)}")
    print(f"Already indexed: {len(chunks) - len(pending_chunks)}")
    print(f"Pending chunks: {len(pending_chunks)}")

    total_tokens = 0

    for start in range(0, len(pending_chunks), BATCH_SIZE):

        batch = pending_chunks[
            start:start + BATCH_SIZE
        ]

        texts = [
            chunk["text"] for chunk in batch
        ]

        embeddings, tokens = generate_embeddings(texts)

        total_tokens += tokens

        collection.upsert(
            ids=[
                chunk["id"] for chunk in batch
            ],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "source": chunk["source"],
                    "regulation": chunk["regulation"],
                    "page": chunk["page"],
                    "chunk_number": chunk["chunk_number"],
                    "document_hash": chunk["document_hash"]
                }
                for chunk in batch
            ]
        )

        processed = start + len(batch)

        print(
            f"Indexed {processed}/{len(pending_chunks)} "
            f"pending chunks"
        )

    elapsed_time = time.perf_counter() - start_time

    print("\n" + "=" * 50)
    print("Indexing completed successfully")
    print("=" * 50)

    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Stored vectors: {collection.count()}")
    print(f"Embedding tokens used: {total_tokens}")
    print(f"Processing time: {elapsed_time:.2f} seconds")
    print(f"Database location: {DB_DIR}")


if __name__ == "__main__":

    print("=" * 50)
    print("MedReg AI - Vector Database Indexing")
    print("=" * 50)

    index_documents()
