from statistics import mean

from src.reranker import retrieve_and_rerank


QUESTION = (
    "What does Annex VIII Rule 11 of the "
    "EU MDR state about software used "
    "for diagnostic decisions?"
)

TARGET_ID = "71f1b6b6d69def53_p144_c1"

NUMBER_OF_RUNS = 3

results = []


print("\n" + "=" * 65)
print("MEDREG AI - RERANKER CACHING BENCHMARK")
print("=" * 65)


for run in range(1, NUMBER_OF_RUNS + 1):

    print(f"\nRUN {run}")
    print("-" * 65)

    result = retrieve_and_rerank(
        question=QUESTION,
        regulation="EU MDR",
        top_k=5,
        candidate_k=20
    )

    results.append(result)

    target_rank = next(
        (
            document["rank"]
            for document in result["documents"]
            if document["id"] == TARGET_ID
        ),
        None
    )

    print(
        f'Total retrieval time: '
        f'{result["retrieval_time"]} s'
    )

    print(
        f'Hybrid retrieval time: '
        f'{result["hybrid_retrieval_time"]} s'
    )

    print(
        f'Model load time: '
        f'{result["model_load_time"]} s'
    )

    print(
        f'Inference time: '
        f'{result["inference_time"]} s'
    )

    print(
        f'Reranking time: '
        f'{result["reranking_time"]} s'
    )

    print(
        f'Rule 11 rank: {target_rank}'
    )

    print(
        f'Hit@1: {int(target_rank == 1)}'
    )

    reciprocal_rank = (
        1 / target_rank
        if target_rank is not None
        else 0
    )

    print(
        f'Reciprocal rank: '
        f'{reciprocal_rank:.3f}'
    )


print("\n" + "=" * 65)
print("BENCHMARK SUMMARY")
print("=" * 65)


cold_run = results[0]

warm_runs = results[1:]


cold_latency = cold_run["retrieval_time"]

warm_latency = mean(
    result["retrieval_time"]
    for result in warm_runs
)

warm_model_load = mean(
    result["model_load_time"]
    for result in warm_runs
)

warm_inference = mean(
    result["inference_time"]
    for result in warm_runs
)

latency_reduction = (
    (cold_latency - warm_latency)
    / cold_latency
    * 100
)


print(
    f"Cold retrieval latency: "
    f"{cold_latency:.3f} s"
)

print(
    f"Mean warm retrieval latency: "
    f"{warm_latency:.3f} s"
)

print(
    f"Mean warm model load time: "
    f"{warm_model_load:.3f} s"
)

print(
    f"Mean warm inference time: "
    f"{warm_inference:.3f} s"
)

print(
    f"Observed latency reduction: "
    f"{latency_reduction:.2f}%"
)

print("\nBenchmark completed.")
