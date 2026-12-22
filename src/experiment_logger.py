from pathlib import Path
from datetime import datetime, timezone

import uuid
import json
import csv


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "evaluations"
EXPERIMENT_DIR = EVALUATION_DIR / "experiments"

CSV_FILE = EVALUATION_DIR / "experiment_log_v100.csv"

APP_VERSION = "1.0.0"

RAG_MODES = [
    "RAG",
    "Standard RAG",
    "Hybrid RAG",
    "Cross-Encoder RAG",
    "Weighted Fusion RAG"
]


# ==================================================
# CREATE EXPERIMENT
# ==================================================

def create_experiment(
    question,
    regulation,
    mode,
    result,
    top_k=5
):

    return {
        "experiment_id": str(uuid.uuid4()),
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "app_version": APP_VERSION,
        "question": question,
        "regulation": regulation,
        "mode": mode,
        "top_k": (
            top_k if mode in RAG_MODES else None
        ),
        "result": result
    }


# ==================================================
# JSON EXPORT
# ==================================================

def export_json(experiment):

    return json.dumps(
        experiment,
        indent=4,
        ensure_ascii=False
    )


# ==================================================
# TEXT EXPORT
# ==================================================

def export_text(experiment):

    result = experiment["result"]

    lines = [
        "MEDREG AI - REGULATORY ANALYSIS",
        "=" * 65,
        "",
        f'Experiment ID: {experiment["experiment_id"]}',
        f'Timestamp: {experiment["timestamp"]}',
        f'Application version: {experiment["app_version"]}',
        f'Mode: {experiment["mode"]}',
        f'Regulation: {experiment["regulation"]}',
        f'Model: {result.get("model")}',
        f'Top K: {experiment.get("top_k")}',
        "",
        "QUESTION",
        "-" * 65,
        experiment["question"],
        "",
        "REGULATORY ANSWER",
        "-" * 65,
        result.get("answer", ""),
        "",
        "PERFORMANCE METRICS",
        "-" * 65
    ]

    performance_keys = [
        "status",
        "retrieval_method",
        "latency",
        "retrieval_time",
        "generation_time",
        "input_tokens",
        "output_tokens",
        "embedding_tokens"
    ]

    for key in performance_keys:

        if key in result:

            lines.append(
                f"{key}: {result[key]}"
            )

    metric_groups = [
        "hybrid_metrics",
        "reranking_metrics",
        "rank_fusion_metrics",
        "agent_metrics",
        "citation_validation"
    ]

    for group in metric_groups:

        if group in result:

            lines.extend([
                "",
                group.upper(),
                "-" * 65
            ])

            for key, value in result[group].items():

                lines.append(
                    f"{key}: {value}"
                )

    if result.get("tool_trace"):

        lines.extend([
            "",
            "AGENT TOOL EXECUTION TRACE",
            "-" * 65,
            json.dumps(
                result["tool_trace"],
                indent=4,
                ensure_ascii=False
            )
        ])

    sources = result.get("sources", [])

    if sources:

        lines.extend([
            "",
            "REGULATORY SOURCES",
            "=" * 65
        ])

        for document in sources:

            lines.append(
                f'\n[S{document["rank"]}]'
            )

            for key, value in document.items():

                if key not in ["rank", "text"]:

                    lines.append(
                        f"{key}: {value}"
                    )

            lines.extend([
                "",
                document["text"],
                "-" * 65
            ])

    lines.extend([
        "",
        "DISCLAIMER",
        "-" * 65,
        "This application is an experimental AI "
        "engineering portfolio project.",
        "Verify all findings against current official "
        "legislation and qualified regulatory professionals."
    ])

    return "\n".join(lines)


# ==================================================
# SAVE EXPERIMENT
# ==================================================

def save_experiment(experiment):

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    EXPERIMENT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result = experiment["result"]

    hybrid = result.get("hybrid_metrics", {})
    reranking = result.get("reranking_metrics", {})
    fusion = result.get("rank_fusion_metrics", {})
    agent = result.get("agent_metrics", {})
    citations = result.get("citation_validation", {})

    sources = result.get("sources", [])

    input_tokens = result.get("input_tokens")
    output_tokens = result.get("output_tokens")

    total_llm_tokens = (
        input_tokens + output_tokens
        if input_tokens is not None
        and output_tokens is not None
        else None
    )

    valid_count = (
        len(citations["valid_citations"])
        if citations else None
    )

    invalid_count = (
        len(citations["invalid_citations"])
        if citations else None
    )

    source_utilization = (
        round(valid_count / len(sources), 4)
        if sources and valid_count is not None
        else None
    )

    latency = result.get("latency")
    retrieval_time = result.get("retrieval_time")
    generation_time = result.get("generation_time")

    other_overhead = (
        round(
            latency - retrieval_time - generation_time,
            3
        )
        if latency is not None
        and retrieval_time is not None
        and generation_time is not None
        else None
    )

    # Complete JSON experiment record

    json_path = EXPERIMENT_DIR / (
        f'{experiment["experiment_id"]}.json'
    )

    json_path.write_text(
        export_json(experiment),
        encoding="utf-8"
    )

    # Structured CSV performance record

    row = {
        "experiment_id": experiment["experiment_id"],
        "timestamp": experiment["timestamp"],
        "app_version": experiment["app_version"],
        "mode": experiment["mode"],
        "regulation": experiment["regulation"],
        "model": result.get("model"),
        "retrieval_method": result.get(
            "retrieval_method", "none"
        ),
        "top_k": experiment.get("top_k"),
        "status": result.get("status"),
        "latency": latency,
        "retrieval_time": retrieval_time,
        "generation_time": generation_time,
        "other_overhead": other_overhead,

        # Hybrid retrieval

        "dense_time": hybrid.get("dense_time"),
        "keyword_time": hybrid.get("keyword_time"),
        "fusion_time": hybrid.get("fusion_time"),
        "dense_candidates": hybrid.get("dense_candidates"),
        "keyword_candidates": hybrid.get("keyword_candidates"),
        "unique_candidates": hybrid.get("unique_candidates"),

        # Neural reranking

        "reranker_model": reranking.get("reranker_model"),
        "reranker_device": reranking.get("reranker_device"),
        "reranking_candidates": reranking.get(
            "reranking_candidates"
        ),
        "hybrid_retrieval_time": reranking.get(
            "hybrid_retrieval_time"
        ),
        "model_load_time": reranking.get("model_load_time"),
        "inference_time": reranking.get("inference_time"),
        "reranking_time": reranking.get("reranking_time"),

        # Weighted rank fusion

        "hybrid_weight": fusion.get("hybrid_weight"),
        "neural_weight": fusion.get("neural_weight"),
        "fusion_constant": fusion.get("fusion_constant"),
        "rank_fusion_time": fusion.get("rank_fusion_time"),

        # Agent execution

        "llm_calls": agent.get("llm_calls"),
        "tool_calls": agent.get("tool_calls"),
        "successful_tool_calls": agent.get(
            "successful_tool_calls"
        ),
        "max_tool_calls": agent.get("max_tool_calls"),
        "unique_evidence_passages": agent.get(
            "unique_evidence_passages"
        ),
        "frameworks_searched": "; ".join(
            agent.get("frameworks_searched", [])
        ),

        # Token usage

        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_llm_tokens": total_llm_tokens,
        "embedding_tokens": result.get(
            "embedding_tokens", 0
        ),

        # Evidence and citation validation

        "retrieved_passages": len(sources),
        "valid_citations": valid_count,
        "invalid_citations": invalid_count,
        "citation_check_passed": citations.get(
            "citation_check_passed"
        ),
        "source_utilization": source_utilization
    }

    write_header = (
        not CSV_FILE.exists()
        or CSV_FILE.stat().st_size == 0
    )

    with CSV_FILE.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(row.keys())
        )

        if write_header:

            writer.writeheader()

        writer.writerow(row)

    return {
        "json_path": str(json_path),
        "csv_path": str(CSV_FILE)
    }
