import time

from src.reranker import retrieve_and_rerank


# ==================================================
# RANK FUSION CONFIGURATION
# ==================================================

FUSION_CONSTANT = 60

HYBRID_WEIGHT = 0.70

RERANK_CANDIDATES = 20


# ==================================================
# WEIGHTED RANK FUSION
# ==================================================

def fuse_rankings(
    documents,
    top_k=5,
    hybrid_weight=HYBRID_WEIGHT,
    fusion_constant=FUSION_CONSTANT
):

    if not documents:
        raise ValueError(
            "No documents available for fusion."
        )

    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1."
        )

    if not 0 <= hybrid_weight <= 1:
        raise ValueError(
            "Hybrid weight must be between 0 and 1."
        )

    if fusion_constant < 0:
        raise ValueError(
            "Fusion constant cannot be negative."
        )

    neural_weight = 1 - hybrid_weight

    start_time = time.perf_counter()

    fused_documents = []

    for document in documents:

        updated_document = document.copy()

        hybrid_rank = document["original_rank"]

        neural_rank = document["rank"]

        hybrid_component = (
            hybrid_weight
            / (fusion_constant + hybrid_rank)
        )

        neural_component = (
            neural_weight
            / (fusion_constant + neural_rank)
        )

        fused_score = (
            hybrid_component
            + neural_component
        )

        updated_document["hybrid_rank"] = (
            hybrid_rank
        )

        updated_document["neural_rank"] = (
            neural_rank
        )

        updated_document["fused_score"] = (
            fused_score
        )

        fused_documents.append(
            updated_document
        )

    fused_documents.sort(
        key=lambda document: (
            -document["fused_score"],
            document["hybrid_rank"]
        )
    )

    final_documents = (
        fused_documents[:top_k]
    )

    for rank, document in enumerate(
        final_documents,
        start=1
    ):

        document["rank"] = rank

        document["fused_score"] = round(
            document["fused_score"],
            8
        )

        document["rank_change"] = (
            document["hybrid_rank"] - rank
        )

    fusion_time = (
        time.perf_counter() - start_time
    )

    return {
        "documents": final_documents,
        "hybrid_weight": hybrid_weight,
        "neural_weight": round(
            neural_weight, 4
        ),
        "fusion_constant": fusion_constant,
        "rank_fusion_time": round(
            fusion_time, 6
        )
    }


# ==================================================
# COMPLETE FUSED RETRIEVAL PIPELINE
# ==================================================

def retrieve_with_rank_fusion(
    question,
    regulation="Both",
    top_k=5,
    candidate_k=RERANK_CANDIDATES,
    hybrid_weight=HYBRID_WEIGHT
):

    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1."
        )

    if candidate_k < top_k:
        raise ValueError(
            "candidate_k must be at least top_k."
        )

    if not 0 <= hybrid_weight <= 1:
        raise ValueError(
            "Hybrid weight must be between 0 and 1."
        )

    start_time = time.perf_counter()

    # Retain all reranked candidates

    reranking_result = retrieve_and_rerank(
        question=question,
        regulation=regulation,
        top_k=candidate_k,
        candidate_k=candidate_k
    )

    # Combine hybrid and neural ranks

    fusion_result = fuse_rankings(
        documents=reranking_result["documents"],
        top_k=top_k,
        hybrid_weight=hybrid_weight
    )

    total_time = (
        time.perf_counter() - start_time
    )

    return {
        **reranking_result,
        **fusion_result,
        "retrieval_method": (
            "Hybrid + Neural Rank Fusion"
        ),
        "retrieval_time": round(
            total_time, 3
        )
    }


# ==================================================
# TERMINAL TEST
# ==================================================

if __name__ == "__main__":

    question = (
        "What are the regulatory requirements "
        "for AI-based MRI and CT diagnostic "
        "software that provides recommendations "
        "which a radiologist can accept or reject?"
    )

    print("\n" + "=" * 65)

    print(
        "MEDREG AI - WEIGHTED RANK FUSION TEST"
    )

    print("=" * 65)

    print(f"\nQuestion: {question}")

    result = retrieve_with_rank_fusion(
        question=question,
        regulation="EU MDR",
        top_k=5,
        candidate_k=20,
        hybrid_weight=0.70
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

    print("\nFINAL REGULATORY EVIDENCE")

    print("=" * 65)

    for document in result["documents"]:

        print(
            f'\nFinal rank: {document["rank"]}'
        )

        print(
            f'Hybrid rank: '
            f'{document["hybrid_rank"]}'
        )

        print(
            f'Neural rank: '
            f'{document["neural_rank"]}'
        )

        print(
            f'PDF page: {document["page"]}'
        )

        print(
            f'Chunk ID: {document["id"]}'
        )

        print(
            f'Neural score: '
            f'{document["reranker_score"]}'
        )

        print(
            f'Fused score: '
            f'{document["fused_score"]}'
        )

        print(
            f'\nText: {document["text"]}'
        )

        print("-" * 65)

    print("\nRank fusion test completed.")
