import time

from src.vector_store import (
    get_collection,
    generate_embeddings
)


def retrieve_documents(
    question,
    regulation="Both",
    top_k=5
):
    """Retrieve relevant regulatory passages."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if regulation not in ["EU MDR", "EU AI Act", "Both"]:
        raise ValueError("Invalid regulatory framework.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    start_time = time.perf_counter()

    collection = get_collection()

    if collection.count() == 0:
        raise ValueError(
            "Vector database is empty. "
            "Run document indexing first."
        )

    # Convert the question into an embedding
    embeddings, embedding_tokens = generate_embeddings(
        [question]
    )

    # Configure metadata filtering
    where_filter = None

    if regulation != "Both":
        where_filter = {
            "regulation": regulation
        }

    # Search the vector database
    results = collection.query(
        query_embeddings=embeddings,
        n_results=min(top_k, collection.count()),
        where=where_filter,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_documents = []

    for index, document in enumerate(
        results["documents"][0]
    ):

        metadata = results["metadatas"][0][index]
        distance = results["distances"][0][index]

        similarity = 1 - distance

        retrieved_documents.append({
            "rank": index + 1,
            "id": results["ids"][0][index],
            "text": document,
            "source": metadata["source"],
            "regulation": metadata["regulation"],
            "page": metadata["page"],
            "chunk_number": metadata["chunk_number"],
            "document_hash": metadata["document_hash"],
            "similarity": round(similarity, 4)
        })

    elapsed_time = time.perf_counter() - start_time

    return {
        "question": question,
        "regulation": regulation,
        "documents": retrieved_documents,
        "retrieval_time": round(elapsed_time, 3),
        "embedding_tokens": embedding_tokens
    }


if __name__ == "__main__":

    print("=" * 60)
    print("MedReg AI - Regulatory Retrieval Test")
    print("=" * 60)

    question = (
        "What does Annex VIII Rule 11 of the EU MDR "
        "state about software used for diagnostic decisions?"
    )

    result = retrieve_documents(
        question=question,
        regulation="EU MDR",
        top_k=5
    )

    print(f'\nQuestion: {result["question"]}')
    print(f'Regulation: {result["regulation"]}')
    print(f'Retrieval time: {result["retrieval_time"]} seconds')
    print(f'Embedding tokens: {result["embedding_tokens"]}')
    print(f'Documents retrieved: {len(result["documents"])}')

    for document in result["documents"]:

        print("\n" + "=" * 60)

        print(f'Rank: {document["rank"]}')
        print(f'Source: {document["source"]}')
        print(f'PDF page: {document["page"]}')
        print(f'Chunk ID: {document["id"]}')
        print(f'Similarity: {document["similarity"]}')

        print("\nRetrieved passage:")
        print(document["text"])

    print("\nRetrieval test completed successfully.")
