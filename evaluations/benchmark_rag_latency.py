import time
from statistics import mean


print("\n" + "=" * 65)
print("MEDREG AI - RAG LATENCY PROFILING")
print("=" * 65)


# ==================================================
# MEASURE MODULE IMPORT TIMES
# ==================================================

print("\nMODULE IMPORT PROFILING")
print("-" * 65)


start_time = time.perf_counter()

from src.rag import generate_rag_answer

rag_import_time = (
    time.perf_counter() - start_time
)

print(
    f"RAG module import: "
    f"{rag_import_time:.3f} s"
)


start_time = time.perf_counter()

from src.rank_fusion import (
    retrieve_with_rank_fusion
)

neural_import_time = (
    time.perf_counter() - start_time
)

print(
    f"Neural dependency import: "
    f"{neural_import_time:.3f} s"
)


start_time = time.perf_counter()

from src.rank_fusion import (
    retrieve_with_rank_fusion
)

cached_import_time = (
    time.perf_counter() - start_time
)

print(
    f"Cached neural import: "
    f"{cached_import_time:.6f} s"
)


# ==================================================
# END-TO-END BENCHMARK CONFIGURATION
# ==================================================

QUESTION = (
    "What are the regulatory requirements "
    "for AI-based MRI and CT diagnostic "
    "software that provides recommendations "
    "which a radiologist can accept or reject?"
)

NUMBER_OF_RUNS = 3

TARGET_IDS = {
    "71f1b6b6d69def53_p4_c1",
    "71f1b6b6d69def53_p144_c1"
}

results = []


# ==================================================
# RUN REPEATED RAG REQUESTS
# ==================================================

for run in range(
    1,
    NUMBER_OF_RUNS + 1
):

    print(f"\nRUN {run}")
    print("-" * 65)

    request_start = time.perf_counter()

    result = generate_rag_answer(
        question=QUESTION,
        regulation="EU MDR",
        top_k=5,
        retrieval_method="fused"
    )

    external_latency = (
        time.perf_counter()
        - request_start
    )

    total_latency = result["latency"]

    retrieval_time = result[
        "retrieval_time"
    ]

    generation_time = result[
        "generation_time"
    ]

    other_overhead = (
        total_latency
        - retrieval_time
        - generation_time
    )

    reranking = result[
        "reranking_metrics"
    ]

    citations = result[
        "citation_validation"
    ]

    source_ids = {
        document["id"]
        for document in result["sources"]
    }

    recovered_targets = len(
        TARGET_IDS & source_ids
    )

    target_recall = (
        recovered_targets
        / len(TARGET_IDS)
    )

    results.append({
        "run": run,
        "latency": total_latency,
        "retrieval_time": retrieval_time,
        "generation_time": generation_time,
        "other_overhead": other_overhead,
        "model_load_time": (
            reranking["model_load_time"]
        ),
        "inference_time": (
            reranking["inference_time"]
        ),
        "target_recall": target_recall,
        "status": result["status"]
    })

    print(
        f'Response status: '
        f'{result["status"]}'
    )

    print(
        f"External request latency: "
        f"{external_latency:.3f} s"
    )

    print(
        f"Reported total latency: "
        f"{total_latency:.3f} s"
    )

    print(
        f"Retrieval time: "
        f"{retrieval_time:.3f} s"
    )

    print(
        f"Generation time: "
        f"{generation_time:.3f} s"
    )

    print(
        f"Other overhead (approx.): "
        f"{other_overhead:.3f} s"
    )

    print(
        f'Model load time: '
        f'{reranking["model_load_time"]} s'
    )

    print(
        f'Neural inference time: '
        f'{reranking["inference_time"]} s'
    )

    print(
        f'Input tokens: '
        f'{result["input_tokens"]}'
    )

    print(
        f'Output tokens: '
        f'{result["output_tokens"]}'
    )

    print(
        f'Valid citation IDs: '
        f'{citations["valid_citations"]}'
    )

    print(
        f'Invalid citation IDs: '
        f'{citations["invalid_citations"]}'
    )

    print(
        f'Citation check passed: '
        f'{citations["citation_check_passed"]}'
    )

    print(
        f"Target Recall@5: "
        f"{target_recall:.3f}"
    )


# ==================================================
# BENCHMARK SUMMARY
# ==================================================

print("\n" + "=" * 65)
print("LATENCY PROFILING SUMMARY")
print("=" * 65)


cold_run = results[0]

warm_runs = results[1:]


cold_latency = cold_run["latency"]

warm_latency = mean(
    result["latency"]
    for result in warm_runs
)

warm_retrieval = mean(
    result["retrieval_time"]
    for result in warm_runs
)

warm_generation = mean(
    result["generation_time"]
    for result in warm_runs
)

warm_overhead = mean(
    result["other_overhead"]
    for result in warm_runs
)

warm_model_load = mean(
    result["model_load_time"]
    for result in warm_runs
)

latency_reduction = (
    (cold_latency - warm_latency)
    / cold_latency
    * 100
)


print(
    f"RAG module import: "
    f"{rag_import_time:.3f} s"
)

print(
    f"Neural dependency import: "
    f"{neural_import_time:.3f} s"
)

print(
    f"Cold model request latency: "
    f"{cold_latency:.3f} s"
)

print(
    f"Mean warm request latency: "
    f"{warm_latency:.3f} s"
)

print(
    f"Mean warm retrieval time: "
    f"{warm_retrieval:.3f} s"
)

print(
    f"Mean warm generation time: "
    f"{warm_generation:.3f} s"
)

print(
    f"Mean warm model load time: "
    f"{warm_model_load:.3f} s"
)

print(
    f"Mean warm other overhead: "
    f"{warm_overhead:.3f} s"
)

print(
    f"Observed latency reduction: "
    f"{latency_reduction:.2f}%"
)

print(
    "Response statuses:",
    [
        result["status"]
        for result in results
    ]
)

print(
    "Target recall across runs:",
    [
        result["target_recall"]
        for result in results
    ]
)

print("\nLatency profiling completed.")
