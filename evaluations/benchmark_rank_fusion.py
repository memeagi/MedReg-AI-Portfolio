from src.reranker import retrieve_and_rerank
from src.rank_fusion import fuse_rankings


QUESTION = (
    "What are the regulatory requirements "
    "for AI-based MRI and CT diagnostic "
    "software that provides recommendations "
    "which a radiologist can accept or reject?"
)


TARGETS = {
    "Software qualification": (
        "71f1b6b6d69def53_p4_c1"
    ),
    "Rule 11": (
        "71f1b6b6d69def53_p144_c1"
    )
}


WEIGHTS = [
    0.00,
    0.25,
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    1.00
]


print("\n" + "=" * 65)

print(
    "MEDREG AI - RANK FUSION SENSITIVITY BENCHMARK"
)

print("=" * 65)


# Retrieve and score candidates only once

result = retrieve_and_rerank(
    question=QUESTION,
    regulation="EU MDR",
    top_k=20,
    candidate_k=20
)

candidates = result["documents"]


print(
    f"\nCandidates: {len(candidates)}"
)

print(
    f'Initial retrieval time: '
    f'{result["retrieval_time"]} s'
)


# Evaluate different fusion weights

for weight in WEIGHTS:

    fused = fuse_rankings(
        documents=candidates,
        top_k=5,
        hybrid_weight=weight
    )

    documents = fused["documents"]

    ranks = {
        document["id"]: document["rank"]
        for document in documents
    }

    qualification_rank = ranks.get(
        TARGETS["Software qualification"]
    )

    rule_11_rank = ranks.get(
        TARGETS["Rule 11"]
    )

    recovered_targets = sum(
        target_id in ranks
        for target_id in TARGETS.values()
    )

    recall_at_5 = (
        recovered_targets / len(TARGETS)
    )

    reciprocal_rank = (
        1 / rule_11_rank
        if rule_11_rank is not None
        else 0
    )

    print("\n" + "-" * 65)

    print(
        f"Hybrid weight: {weight:.0%}"
    )

    print(
        f"Neural weight: {1-weight:.0%}"
    )

    print(
        f"Software qualification rank: "
        f"{qualification_rank}"
    )

    print(
        f"Rule 11 rank: {rule_11_rank}"
    )

    print(
        f"Critical passages recovered: "
        f"{recovered_targets}/2"
    )

    print(
        f"Target Recall@5: {recall_at_5:.3f}"
    )

    print(
        f"Rule 11 reciprocal rank@5: "
        f"{reciprocal_rank:.3f}"
    )

    print(
        f'Rank fusion time: '
        f'{fused["rank_fusion_time"]} s'
    )

    print(
        "Final pages:",
        [
            document["page"]
            for document in documents
        ]
    )


print("\n" + "=" * 65)

print("Weight sensitivity benchmark completed.")

print("=" * 65)
