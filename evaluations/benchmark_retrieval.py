from pathlib import Path
from datetime import datetime, timezone

import json
import statistics

from src.retrieval import retrieve_documents
from src.hybrid_retrieval import hybrid_retrieve


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_FILE = (
    BASE_DIR
    / "evaluations"
    / "retrieval_benchmark_results.json"
)

TOP_K = 5


# ==================================================
# REGULATORY EVALUATION DATASET
# ==================================================

QUESTIONS = [
    {
        "id": "Q01",
        "question": (
            "What does Annex VIII Rule 11 of the "
            "EU MDR state about software used "
            "for diagnostic decisions?"
        ),
        "regulation": "EU MDR",
        "targets": [
            {
                "regulation": "EU MDR",
                "page": 144
            }
        ]
    },
    {
        "id": "Q02",
        "question": (
            "When does standalone software qualify "
            "as a medical device under the EU MDR?"
        ),
        "regulation": "EU MDR",
        "targets": [
            {
                "regulation": "EU MDR",
                "page": 4
            }
        ]
    },
    {
        "id": "Q03",
        "question": (
            "What are the regulatory requirements "
            "for AI-based MRI and CT diagnostic "
            "software that provides recommendations "
            "which a radiologist can accept or reject?"
        ),
        "regulation": "EU MDR",
        "targets": [
            {
                "regulation": "EU MDR",
                "page": 4
            },
            {
                "regulation": "EU MDR",
                "page": 144
            }
        ]
    },
    {
        "id": "Q04",
        "question": (
            "Under Article 6 of the EU AI Act, "
            "when is an AI system covered by "
            "Annex I product legislation classified "
            "as high-risk?"
        ),
        "regulation": "EU AI Act",
        "targets": [
            {
                "regulation": "EU AI Act",
                "page": 53
            }
        ]
    },
    {
        "id": "Q05",
        "question": (
            "What data governance requirements "
            "apply to training, validation and "
            "testing datasets for high-risk AI "
            "systems under the EU AI Act?"
        ),
        "regulation": "EU AI Act",
        "targets": [
            {
                "regulation": "EU AI Act",
                "page": 57
            }
        ]
    }
]


# ==================================================
# RETRIEVAL METHODS
# ==================================================

METHODS = {
    "Standard RAG": retrieve_documents,
    "Hybrid RAG": hybrid_retrieve
}


# ==================================================
# EVALUATE RETRIEVED DOCUMENTS
# ==================================================

def evaluate_retrieval(
    documents,
    targets,
    regulation
):

    target_keys = {
        (
            target["regulation"],
            target["page"]
        )
        for target in targets
    }

    retrieved_keys = [
        (
            document["regulation"],
            document["page"]
        )
        for document in documents
    ]

    matching_ranks = [
        rank
        for rank, key in enumerate(
            retrieved_keys,
            start=1
        )
        if key in target_keys
    ]

    first_relevant_rank = (
        min(matching_ranks)
        if matching_ranks
        else None
    )

    retrieved_targets = (
        set(retrieved_keys) & target_keys
    )

    framework_accuracy = (
        sum(
            document["regulation"] == regulation
            or regulation == "Both"
            for document in documents
        ) / len(documents)
        if documents
        else 0.0
    )

    return {
        "hit_at_1": int(
            any(rank <= 1 for rank in matching_ranks)
        ),
        "hit_at_3": int(
            any(rank <= 3 for rank in matching_ranks)
        ),
        "hit_at_5": int(
            any(rank <= 5 for rank in matching_ranks)
        ),
        "reciprocal_rank": (
            1 / first_relevant_rank
            if first_relevant_rank
            else 0.0
        ),
        "target_recall_at_5": (
            len(retrieved_targets) / len(target_keys)
        ),
        "first_relevant_rank": first_relevant_rank,
        "framework_accuracy": framework_accuracy,
        "retrieved_target_count": len(
            retrieved_targets
        ),
        "expected_target_count": len(target_keys)
    }


# ==================================================
# RUN BENCHMARK
# ==================================================

def run_benchmark():

    records = []

    print("=" * 70)
    print("MEDREG AI - REGULATORY RETRIEVAL BENCHMARK")
    print("=" * 70)

    print(f"Questions: {len(QUESTIONS)}")
    print(f"Retrieval methods: {len(METHODS)}")
    print(f"Top K: {TOP_K}")

    for case in QUESTIONS:

        print("\n" + "=" * 70)

        print(
            f'{case["id"]}: {case["question"]}'
        )

        print(
            f'Framework: {case["regulation"]}'
        )

        for method_name, retrieve in METHODS.items():

            print("\n" + "-" * 70)
            print(method_name)
            print("-" * 70)

            retrieval = retrieve(
                question=case["question"],
                regulation=case["regulation"],
                top_k=TOP_K
            )

            documents = retrieval["documents"]

            metrics = evaluate_retrieval(
                documents=documents,
                targets=case["targets"],
                regulation=case["regulation"]
            )

            record = {
                "question_id": case["id"],
                "question": case["question"],
                "regulation": case["regulation"],
                "method": method_name,
                "top_k": TOP_K,
                "targets": case["targets"],
                "retrieval_time": retrieval[
                    "retrieval_time"
                ],
                "embedding_tokens": retrieval[
                    "embedding_tokens"
                ],
                "metrics": metrics,
                "retrieved_sources": [
                    {
                        "rank": document["rank"],
                        "id": document["id"],
                        "regulation": document[
                            "regulation"
                        ],
                        "page": document["page"]
                    }
                    for document in documents
                ]
            }

            records.append(record)

            print(
                "Retrieved pages:",
                [
                    document["page"]
                    for document in documents
                ]
            )

            print(
                "First target rank:",
                metrics["first_relevant_rank"]
            )

            print(
                "Hit@5:",
                metrics["hit_at_5"]
            )

            print(
                "Target Recall@5:",
                f'{metrics["target_recall_at_5"]:.2f}'
            )

            print(
                "Reciprocal rank:",
                f'{metrics["reciprocal_rank"]:.3f}'
            )

            print(
                "Retrieval latency:",
                f'{record["retrieval_time"]:.3f} s'
            )

    return records


# ==================================================
# SUMMARIZE BENCHMARK
# ==================================================

def summarize_results(records):

    summary = {}

    for method_name in METHODS:

        method_records = [
            record
            for record in records
            if record["method"] == method_name
        ]

        summary[method_name] = {
            "questions": len(method_records),
            "hit_at_1": round(
                statistics.mean(
                    record["metrics"]["hit_at_1"]
                    for record in method_records
                ),
                4
            ),
            "hit_at_3": round(
                statistics.mean(
                    record["metrics"]["hit_at_3"]
                    for record in method_records
                ),
                4
            ),
            "hit_at_5": round(
                statistics.mean(
                    record["metrics"]["hit_at_5"]
                    for record in method_records
                ),
                4
            ),
            "mrr_at_5": round(
                statistics.mean(
                    record["metrics"][
                        "reciprocal_rank"
                    ]
                    for record in method_records
                ),
                4
            ),
            "mean_target_recall_at_5": round(
                statistics.mean(
                    record["metrics"][
                        "target_recall_at_5"
                    ]
                    for record in method_records
                ),
                4
            ),
            "mean_framework_accuracy": round(
                statistics.mean(
                    record["metrics"][
                        "framework_accuracy"
                    ]
                    for record in method_records
                ),
                4
            ),
            "mean_retrieval_time": round(
                statistics.mean(
                    record["retrieval_time"]
                    for record in method_records
                ),
                3
            ),
            "total_embedding_tokens": sum(
                record["embedding_tokens"]
                for record in method_records
            )
        }

    return summary


# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    records = run_benchmark()

    summary = summarize_results(records)

    output = {
        "benchmark": "MedReg AI Retrieval Evaluation",
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "top_k": TOP_K,
        "question_count": len(QUESTIONS),
        "method_count": len(METHODS),
        "evaluation_type": (
            "Exploratory page-level target retrieval"
        ),
        "limitations": [
            "Small development benchmark.",
            "Targets derived from prior experiments.",
            "Page-level matching does not establish "
            "passage-level relevance.",
            "Targets are not exhaustive relevance labels.",
            "Latency is based on single sequential runs.",
            "Does not evaluate generated answer accuracy."
        ],
        "summary": summary,
        "records": records
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_FILE.write_text(
        json.dumps(
            output,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("FINAL BENCHMARK SUMMARY")
    print("=" * 70)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nResults saved to:")
    print(OUTPUT_FILE)

    print("\nBenchmark completed.")
