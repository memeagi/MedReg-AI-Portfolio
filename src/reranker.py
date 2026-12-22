import time
from functools import lru_cache

from sentence_transformers import CrossEncoder

from src.hybrid_retrieval import hybrid_retrieve


# ==================================================
# RERANKING CONFIGURATION
# ==================================================

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

DEVICE = "cpu"

MAX_LENGTH = 512

BATCH_SIZE = 8

RERANK_CANDIDATES = 20


# ==================================================
# LOAD AND CACHE THE CROSS-ENCODER
# ==================================================

@lru_cache(maxsize=1)
def get_reranker():

    model = CrossEncoder(
        RERANKER_MODEL,
        device=DEVICE,
        max_length=MAX_LENGTH
    )

    return model


# ==================================================
# RERANK REGULATORY PASSAGES
# ==================================================

def rerank_documents(
    question,
    documents,
    top_k=5
):

    if not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    if top_k < 1:

        raise ValueError(
            "top_k must be at least 1."
        )

    if not documents:

        raise ValueError(
            "No documents available for reranking."
        )

    start_time = time.perf_counter()

    # Load the model or reuse the cached instance

    model_start = time.perf_counter()

    model = get_reranker()

    model_load_time = (
        time.perf_counter() - model_start
    )

    # Construct question-passage pairs

    pairs = [
        [question, document["text"]]
        for document in documents
    ]

    # Calculate neural relevance scores

    inference_start = time.perf_counter()

    scores = model.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=False
    )

    inference_time = (
        time.perf_counter() - inference_start
    )

    # Preserve the original retrieval information

    reranked_documents = []

    for document, score in zip(
        documents,
        scores
    ):

        updated_document = document.copy()

        updated_document["original_rank"] = (
            document["rank"]
        )

        updated_document["reranker_score"] = (
            float(score)
        )

        reranked_documents.append(
            updated_document
        )

    # Sort from highest to lowest relevance

    reranked_documents.sort(
        key=lambda document: (
            -document["reranker_score"],
            document["original_rank"]
        )
    )

    # Select the highest-scoring passages

    final_documents = (
        reranked_documents[:top_k]
    )

    # Assign new ranks after reranking

    for rank, document in enumerate(
        final_documents,
        start=1
    ):

        document["rank"] = rank

        document["reranker_score"] = round(
            document["reranker_score"],
            6
        )

        document["rank_change"] = (
            document["original_rank"] - rank
        )

    total_time = (
        time.perf_counter() - start_time
    )

    return {
        "documents": final_documents,
        "reranker_model": RERANKER_MODEL,
        "reranker_device": DEVICE,
        "reranking_candidates": len(documents),
        "model_load_time": round(
            model_load_time, 3
        ),
        "inference_time": round(
            inference_time, 3
        ),
        "reranking_time": round(
            total_time, 3
        )
    }


# ==================================================
# COMPLETE HYBRID RETRIEVAL + RERANKING
# ==================================================

def retrieve_and_rerank(
    question,
    regulation="Both",
    top_k=5,
    candidate_k=RERANK_CANDIDATES
):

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

    if candidate_k < top_k:

        raise ValueError(
            "candidate_k must be greater than "
            "or equal to top_k."
        )

    start_time = time.perf_counter()

    # Stage 1: Hybrid candidate retrieval

    hybrid_result = hybrid_retrieve(
        question=question,
        regulation=regulation,
        top_k=candidate_k
    )

    # Stage 2: Neural relevance reranking

    reranking_result = rerank_documents(
        question=question,
        documents=hybrid_result["documents"],
        top_k=top_k
    )

    total_time = (
        time.perf_counter() - start_time
    )

    return {
        "question": question,
        "regulation": regulation,
        "retrieval_method": (
            "Hybrid + Cross-Encoder Reranking"
        ),
        "documents": (
            reranking_result["documents"]
        ),
        "retrieval_time": round(
            total_time, 3
        ),
        "hybrid_retrieval_time": (
            hybrid_result["retrieval_time"]
        ),
        "embedding_tokens": (
            hybrid_result["embedding_tokens"]
        ),
        "dense_time": (
            hybrid_result["dense_time"]
        ),
        "keyword_time": (
            hybrid_result["keyword_time"]
        ),
        "fusion_time": (
            hybrid_result["fusion_time"]
        ),
        "dense_candidates": (
            hybrid_result["dense_candidates"]
        ),
        "keyword_candidates": (
            hybrid_result["keyword_candidates"]
        ),
        "unique_candidates": (
            hybrid_result["unique_candidates"]
        ),
        "reranker_model": (
            reranking_result["reranker_model"]
        ),
        "reranker_device": (
            reranking_result["reranker_device"]
        ),
        "reranking_candidates": (
            reranking_result[
                "reranking_candidates"
            ]
        ),
        "model_load_time": (
            reranking_result["model_load_time"]
        ),
        "inference_time": (
            reranking_result["inference_time"]
        ),
        "reranking_time": (
            reranking_result["reranking_time"]
        )
    }


# ==================================================
# TERMINAL TEST
# ==================================================

if __name__ == "__main__":

    question = (
        "What does Annex VIII Rule 11 of the "
        "EU MDR state about software used "
        "for diagnostic decisions?"
    )

    print("\n" + "=" * 65)

    print(
        "MEDREG AI - CROSS-ENCODER RERANKING TEST"
    )

    print("=" * 65)

    print(f"\nQuestion: {question}")

    result = retrieve_and_rerank(
        question=question,
        regulation="EU MDR",
        top_k=5,
        candidate_k=20
    )

    print("\nPERFORMANCE METRICS")

    print("-" * 65)

    for key, value in result.items():

        if key not in [
            "question",
            "regulation",
            "documents"
        ]:

            print(f"{key}: {value}")

    print("\nRERANKED REGULATORY EVIDENCE")

    print("=" * 65)

    for document in result["documents"]:

        print(
            f'\nRank: {document["rank"]}'
        )

        print(
            f'Original RRF rank: '
            f'{document["original_rank"]}'
        )

        print(
            f'Rank change: '
            f'{document["rank_change"]}'
        )

        print(
            f'Source: {document["source"]}'
        )

        print(
            f'PDF page: {document["page"]}'
        )

        print(
            f'Chunk ID: {document["id"]}'
        )

        print(
            f'Dense rank: '
            f'{document.get("dense_rank")}'
        )

        print(
            f'BM25 rank: '
            f'{document.get("keyword_rank")}'
        )

        print(
            f'RRF score: '
            f'{document.get("rrf_score")}'
        )

        print(
            f'Cross-encoder score: '
            f'{document["reranker_score"]}'
        )

        print(
            f'\nText: {document["text"]}'
        )

        print("-" * 65)

    print("\nReranking test completed.")
