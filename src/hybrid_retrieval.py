import re
import time

from rank_bm25 import BM25Okapi

from src.vector_store import get_collection
from src.retrieval import retrieve_documents


RRF_CONSTANT = 60
CANDIDATE_K = 20


def tokenize(text):
    """Convert regulatory text into searchable tokens."""

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


def keyword_search(
    question,
    regulation="Both",
    top_k=CANDIDATE_K
):
    """Retrieve passages using BM25 keyword search."""

    collection = get_collection()

    where_filter = None

    if regulation != "Both":

        where_filter = {
            "regulation": regulation
        }

    results = collection.get(
        where=where_filter,
        include=[
            "documents",
            "metadatas"
        ]
    )

    documents = results["documents"]

    if not documents:
        return []

    tokenized_documents = [
        tokenize(document)
        for document in documents
    ]

    bm25 = BM25Okapi(tokenized_documents)

    query_tokens = tokenize(question)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: (
            -float(scores[index]),
            results["ids"][index]
        )
    )

    retrieved = []

    for index in ranked_indices:

        if scores[index] <= 0:
            continue

        metadata = results["metadatas"][index]

        retrieved.append({
            "rank": len(retrieved) + 1,
            "id": results["ids"][index],
            "text": documents[index],
            "source": metadata["source"],
            "regulation": metadata["regulation"],
            "page": metadata["page"],
            "chunk_number": metadata["chunk_number"],
            "document_hash": metadata["document_hash"],
            "bm25_score": round(
                float(scores[index]),
                4
            )
        })

        if len(retrieved) >= top_k:
            break

    return retrieved


def reciprocal_rank_fusion(
    dense_documents,
    keyword_documents
):
    """Combine semantic and keyword rankings."""

    fused = {}

    search_results = [
        ("dense", dense_documents),
        ("keyword", keyword_documents)
    ]

    for method, documents in search_results:

        for rank, document in enumerate(
            documents,
            start=1
        ):

            document_id = document["id"]

            if document_id not in fused:

                fused[document_id] = {
                    **document,
                    "dense_rank": None,
                    "keyword_rank": None,
                    "similarity": None,
                    "bm25_score": None,
                    "rrf_score": 0.0
                }

            fused[document_id]["rrf_score"] += (
                1 / (RRF_CONSTANT + rank)
            )

            if method == "dense":

                fused[document_id]["dense_rank"] = rank

                fused[document_id]["similarity"] = (
                    document["similarity"]
                )

            else:

                fused[document_id]["keyword_rank"] = rank

                fused[document_id]["bm25_score"] = (
                    document["bm25_score"]
                )

    ranked_documents = sorted(
        fused.values(),
        key=lambda document: (
            -document["rrf_score"],
            document["id"]
        )
    )

    return ranked_documents


def hybrid_retrieve(
    question,
    regulation="Both",
    top_k=5
):
    """Retrieve evidence using hybrid search."""

    if not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    if regulation not in [
        "EU MDR",
        "EU AI Act",
        "Both"
    ]:

        raise ValueError(
            "Invalid regulatory framework."
        )

    if top_k < 1:

        raise ValueError(
            "top_k must be at least 1."
        )

    start_time = time.perf_counter()

    candidate_k = max(
        CANDIDATE_K,
        top_k
    )

    # Step 1: Semantic retrieval
    dense_result = retrieve_documents(
        question=question,
        regulation=regulation,
        top_k=candidate_k
    )

    dense_documents = dense_result["documents"]

    # Step 2: BM25 keyword retrieval
    keyword_start = time.perf_counter()

    keyword_documents = keyword_search(
        question=question,
        regulation=regulation,
        top_k=candidate_k
    )

    keyword_time = (
        time.perf_counter() - keyword_start
    )

    # Step 3: Combine rankings
    fusion_start = time.perf_counter()

    fused_documents = reciprocal_rank_fusion(
        dense_documents,
        keyword_documents
    )

    final_documents = fused_documents[:top_k]

    for rank, document in enumerate(
        final_documents,
        start=1
    ):

        document["rank"] = rank

        document["rrf_score"] = round(
            document["rrf_score"],
            6
        )

    fusion_time = (
        time.perf_counter() - fusion_start
    )

    total_time = (
        time.perf_counter() - start_time
    )

    return {
        "question": question,
        "regulation": regulation,
        "retrieval_method": "Hybrid BM25 + Dense",
        "documents": final_documents,
        "retrieval_time": round(total_time, 3),
        "dense_time": dense_result["retrieval_time"],
        "keyword_time": round(keyword_time, 3),
        "fusion_time": round(fusion_time, 3),
        "embedding_tokens": dense_result["embedding_tokens"],
        "dense_candidates": len(dense_documents),
        "keyword_candidates": len(keyword_documents),
        "unique_candidates": len(fused_documents)
    }


if __name__ == "__main__":

    print("=" * 60)
    print("MedReg AI - Hybrid Retrieval Test")
    print("=" * 60)

    question = (
        "What does Annex VIII Rule 11 of the EU MDR "
        "state about software used for diagnostic decisions?"
    )

    result = hybrid_retrieve(
        question=question,
        regulation="EU MDR",
        top_k=5
    )

    print(f"\nQuestion: {question}")

    print("\nRETRIEVAL METRICS")

    for key in [
        "retrieval_method",
        "retrieval_time",
        "dense_time",
        "keyword_time",
        "fusion_time",
        "embedding_tokens",
        "dense_candidates",
        "keyword_candidates",
        "unique_candidates"
    ]:

        print(f"{key}: {result[key]}")

    for document in result["documents"]:

        print("\n" + "=" * 60)

        print(f'Final rank: {document["rank"]}')
        print(f'Source: {document["source"]}')
        print(f'PDF page: {document["page"]}')
        print(f'Chunk ID: {document["id"]}')
        print(f'Dense rank: {document["dense_rank"]}')
        print(f'Keyword rank: {document["keyword_rank"]}')
        print(f'Similarity: {document["similarity"]}')
        print(f'BM25 score: {document["bm25_score"]}')
        print(f'RRF score: {document["rrf_score"]}')

        print("\nRetrieved passage:")
        print(document["text"])

    print("\nHybrid retrieval test completed.")
