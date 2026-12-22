import pytest

from src.rag import validate_citations
from src.agent import execute_search_tool
from src.experiment_logger import (
    create_experiment,
    export_json,
    export_text
)


# ==================================================
# TEST EVIDENCE
# ==================================================

DOCUMENTS = [
    {"rank": 1},
    {"rank": 2},
    {"rank": 3},
    {"rank": 10}
]


# ==================================================
# CITATION VALIDATION TESTS
# ==================================================

def test_single_valid_citation():

    result = validate_citations(
        "Regulatory requirement [S1].",
        DOCUMENTS
    )

    assert result["citation_check_passed"] is True
    assert result["valid_citations"] == ["S1"]
    assert result["invalid_citations"] == []


def test_multiple_valid_citations():

    result = validate_citations(
        "Requirement [S1]. Additional evidence [S2].",
        DOCUMENTS
    )

    assert result["citation_check_passed"] is True
    assert result["citation_count"] == 2


def test_grouped_citations():

    result = validate_citations(
        "Regulatory evidence [S1, S2, S10].",
        DOCUMENTS
    )

    assert result["citation_check_passed"] is True

    assert result["valid_citations"] == [
        "S1", "S2", "S10"
    ]


def test_invalid_citation():

    result = validate_citations(
        "Unsupported requirement [S99].",
        DOCUMENTS
    )

    assert result["citation_check_passed"] is False
    assert result["invalid_citations"] == ["S99"]


def test_mixed_valid_and_invalid_citations():

    result = validate_citations(
        "Evidence [S1, S99].",
        DOCUMENTS
    )

    assert result["citation_check_passed"] is False
    assert result["valid_citations"] == ["S1"]
    assert result["invalid_citations"] == ["S99"]


def test_duplicate_citations():

    result = validate_citations(
        "Evidence [S1]. Repeated evidence [S1].",
        DOCUMENTS
    )

    assert result["citation_count"] == 1
    assert result["citation_check_passed"] is True


def test_missing_citations():

    result = validate_citations(
        "An answer without evidence identifiers.",
        DOCUMENTS
    )

    assert result["citation_check_passed"] is False
    assert result["citation_count"] == 0


def test_numerical_citation_order():

    result = validate_citations(
        "Evidence [S10, S3, S1, S2].",
        DOCUMENTS
    )

    assert result["valid_citations"] == [
        "S1", "S2", "S3", "S10"
    ]


# ==================================================
# AGENT SAFEGUARD TESTS
# ==================================================

def test_unknown_agent_tool():

    with pytest.raises(ValueError):

        execute_search_tool(
            "unknown_tool",
            {"query": "Medical device software"},
            {},
            ["EU MDR", "EU AI Act"]
        )


def test_disallowed_regulatory_framework():

    with pytest.raises(ValueError):

        execute_search_tool(
            "search_eu_ai_act",
            {"query": "High-risk AI systems"},
            {},
            ["EU MDR"]
        )


def test_empty_agent_query():

    with pytest.raises(ValueError):

        execute_search_tool(
            "search_eu_mdr",
            {"query": ""},
            {},
            ["EU MDR"]
        )


def test_invalid_agent_query_type():

    with pytest.raises(ValueError):

        execute_search_tool(
            "search_eu_mdr",
            {"query": 123},
            {},
            ["EU MDR"]
        )


# ==================================================
# EXPERIMENT LOGGING AND EXPORT TESTS
# ==================================================

def test_agent_experiment_record():

    result = {
        "answer": "Test regulatory answer.",
        "model": "test-model",
        "status": "completed",
        "agent_metrics": {
            "llm_calls": 3,
            "tool_calls": 2,
            "successful_tool_calls": 2,
            "frameworks_searched": [
                "EU MDR",
                "EU AI Act"
            ]
        },
        "tool_trace": [],
        "sources": []
    }

    experiment = create_experiment(
        question="Test regulatory question",
        regulation="Both",
        mode="Agentic RAG",
        result=result
    )

    assert experiment["mode"] == "Agentic RAG"
    assert experiment["top_k"] is None
    assert experiment["app_version"] == "1.0.0"

    assert experiment["result"]["agent_metrics"][
        "tool_calls"
    ] == 2


def test_experiment_exports():

    experiment = create_experiment(
        question="Test question",
        regulation="EU MDR",
        mode="Hybrid RAG",
        result={
            "answer": "Test answer",
            "model": "test-model",
            "status": "completed",
            "sources": []
        },
        top_k=5
    )

    json_output = export_json(experiment)
    text_output = export_text(experiment)

    assert "Test question" in json_output
    assert "Test answer" in json_output
    assert "Test question" in text_output
    assert "Test answer" in text_output

    assert experiment["top_k"] == 5
