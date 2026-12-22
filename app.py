import streamlit as st

from openai import (
    AuthenticationError,
    RateLimitError,
    APIConnectionError
)

from src.llm import generate_answer
from src.rag import generate_rag_answer
from src.agent import generate_agent_answer

from src.experiment_logger import (
    APP_VERSION,
    create_experiment,
    save_experiment,
    export_json,
    export_text
)


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="MedReg AI",
    page_icon="⚕️",
    layout="wide"
)

st.title("⚕️ MedReg AI")

st.subheader(
    "Agentic Medical Device Regulatory Intelligence"
)

st.write(
    "An AI engineering portfolio project combining "
    "regulatory document retrieval, neural ranking, "
    "LLM tool calling and evidence-grounded analysis."
)


# ==================================================
# ANALYSIS MODES
# ==================================================

MODES = {
    "Baseline LLM": None,
    "Standard RAG": "dense",
    "Hybrid RAG": "hybrid",
    "Cross-Encoder RAG": "reranked",
    "Weighted Fusion RAG": "fused",
    "Agentic RAG": "agentic"
}

DESCRIPTIONS = {
    "Baseline LLM": (
        "Direct LLM response without retrieved evidence."
    ),
    "Standard RAG": (
        "Semantic retrieval using vector embeddings."
    ),
    "Hybrid RAG": (
        "Dense and BM25 retrieval combined using "
        "Reciprocal Rank Fusion. Recommended default."
    ),
    "Cross-Encoder RAG": (
        "Experimental neural reranking of hybrid "
        "retrieval candidates."
    ),
    "Weighted Fusion RAG": (
        "Experimental weighted combination of hybrid "
        "and neural rankings using 70/30 weighting."
    ),
    "Agentic RAG": (
        "Model-directed regulatory research using "
        "query decomposition, tool calling and "
        "iterative evidence collection."
    )
}


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("Analysis Settings")

    mode = st.radio(
        "Analysis mode",
        list(MODES.keys()),
        index=2
    )

    st.caption(DESCRIPTIONS[mode])

    regulation = st.selectbox(
        "Regulatory framework",
        ["Both", "EU MDR", "EU AI Act"]
    )

    top_k = 5

    if mode not in [
        "Baseline LLM",
        "Agentic RAG"
    ]:

        top_k = st.slider(
            "Evidence passages",
            min_value=3,
            max_value=15,
            value=5
        )

    if mode == "Agentic RAG":

        st.info(
            "The agent can perform up to four "
            "regulatory searches and five LLM requests."
        )

        st.caption(
            "Agentic analysis may take longer and "
            "consume more API tokens than standard RAG."
        )

    if mode in [
        "Cross-Encoder RAG",
        "Weighted Fusion RAG"
    ]:

        st.info(
            "The first neural request may be slower "
            "because model dependencies must initialize."
        )

    auto_log = st.checkbox(
        "Automatically save experiments",
        value=True
    )

    st.caption(
        "Experiment records are stored locally. "
        "Questions and retrieved evidence are sent "
        "to the configured OpenAI API. Do not enter "
        "patient data or confidential information."
    )

    st.divider()

    st.header("Knowledge Base")

    st.metric("Regulatory documents", 2)
    st.metric("Indexed PDF pages", 319)
    st.metric("Indexed passages", 1337)

    st.caption(
        "Counts from the initial knowledge-base build."
    )

    st.divider()

    st.caption(f"MedReg AI v{APP_VERSION}")


# ==================================================
# QUESTION INPUT
# ==================================================

question = st.text_area(
    "Enter your regulatory question",
    placeholder=(
        "How do the EU MDR and EU AI Act apply "
        "to AI-based MRI diagnostic software?"
    ),
    height=150,
    max_chars=4000
)

analyze = st.button(
    "Analyze regulatory question",
    type="primary",
    use_container_width=True
)


# ==================================================
# EXECUTE ANALYSIS
# ==================================================

if analyze:

    if not question.strip():

        st.warning(
            "Please enter a regulatory question."
        )

    else:

        st.session_state.pop("experiment", None)
        st.session_state.pop("log_status", None)

        try:

            with st.spinner(
                "Analyzing regulatory requirements..."
            ):

                if mode == "Baseline LLM":

                    result = generate_answer(
                        question=question,
                        regulation=regulation
                    )

                elif mode == "Agentic RAG":

                    result = generate_agent_answer(
                        question=question,
                        regulation=regulation
                    )

                else:

                    result = generate_rag_answer(
                        question=question,
                        regulation=regulation,
                        top_k=top_k,
                        retrieval_method=MODES[mode]
                    )

                experiment = create_experiment(
                    question=question,
                    regulation=regulation,
                    mode=mode,
                    result=result,
                    top_k=top_k
                )

                st.session_state["experiment"] = experiment

                if auto_log:

                    try:

                        save_experiment(experiment)

                        st.session_state["log_status"] = (
                            "Experiment saved locally."
                        )

                    except Exception as error:

                        st.session_state["log_status"] = (
                            "Logging failed: "
                            f"{type(error).__name__}"
                        )

                else:

                    st.session_state["log_status"] = (
                        "Automatic logging disabled."
                    )

        except AuthenticationError:

            st.error(
                "Authentication failed. "
                "Check your OpenAI API key."
            )

        except RateLimitError:

            st.error(
                "API rate limit or usage limit reached."
            )

        except APIConnectionError:

            st.error(
                "API connection failed. "
                "Check your internet connection and retry."
            )

        except Exception as error:

            st.error(
                f"Analysis failed: {type(error).__name__}"
            )


# ==================================================
# DISPLAY ANALYSIS RESULTS
# ==================================================

experiment = st.session_state.get("experiment")

if experiment:

    result = experiment["result"]

    sources = result.get("sources", [])
    citations = result.get("citation_validation", {})
    agent = result.get("agent_metrics", {})
    tool_trace = result.get("tool_trace", [])

    valid_citations = citations.get(
        "valid_citations", []
    )

    invalid_citations = citations.get(
        "invalid_citations", []
    )

    st.divider()

    st.caption(
        f'{experiment["mode"]} | '
        f'{experiment["regulation"]} | '
        f'Model: {result.get("model", "Unknown")}'
    )

    if result.get("status") != "completed":

        st.warning(
            "The model response may be incomplete."
        )

    (
        answer_tab,
        evidence_tab,
        agent_tab,
        metrics_tab,
        export_tab
    ) = st.tabs([
        "Regulatory Answer",
        "Evidence & Citations",
        "Agent Trace",
        "Performance",
        "Experiment Export"
    ])

    # ==============================================
    # TAB 1: REGULATORY ANSWER
    # ==============================================

    with answer_tab:

        st.subheader("Question")

        st.write(experiment["question"])

        st.subheader("Regulatory Assessment")

        st.markdown(result.get("answer", ""))

        if experiment["mode"] == "Baseline LLM":

            st.warning(
                "This response was generated without "
                "retrieved regulatory evidence."
            )

        if agent:

            st.caption(
                "Frameworks searched: "
                + ", ".join(
                    agent.get("frameworks_searched", [])
                )
            )

    # ==============================================
    # TAB 2: EVIDENCE AND CITATIONS
    # ==============================================

    with evidence_tab:

        if not sources:

            st.info(
                "No regulatory sources are available "
                "for this analysis mode."
            )

        else:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Retrieved passages",
                len(sources)
            )

            c2.metric(
                "Valid citation IDs",
                len(valid_citations)
            )

            c3.metric(
                "Invalid citation IDs",
                len(invalid_citations)
            )

            if citations.get("citation_check_passed"):

                st.success(
                    "Citation identifier check passed."
                )

            else:

                st.warning(
                    "Citation identifier check failed."
                )

            if invalid_citations:

                st.write(
                    "Invalid identifiers:",
                    ", ".join(invalid_citations)
                )

            st.caption(
                "Citation identifier validation does "
                "not establish factual or legal accuracy."
            )

            st.subheader("Retrieved Regulatory Evidence")

            for document in sources:

                source_id = f'S{document["rank"]}'

                cited = source_id in valid_citations

                label = (
                    f'[{source_id}] '
                    f'{document["source"]} | '
                    f'Page {document["page"]}'
                )

                if cited:

                    label += " | Cited"

                with st.expander(
                    label,
                    expanded=cited
                ):

                    st.write(document["text"])

                    metadata = {
                        key: value
                        for key, value in document.items()
                        if key not in ["text", "rank"]
                    }

                    st.json(metadata)

    # ==============================================
    # TAB 3: AGENT EXECUTION TRACE
    # ==============================================

    with agent_tab:

        if not agent:

            st.info(
                "Select Agentic RAG to inspect "
                "model-directed tool execution."
            )

        else:

            st.subheader("Agent Execution Summary")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "LLM requests",
                agent.get("llm_calls")
            )

            c2.metric(
                "Tool calls",
                agent.get("tool_calls")
            )

            c3.metric(
                "Successful calls",
                agent.get("successful_tool_calls")
            )

            c4.metric(
                "Unique passages",
                agent.get("unique_evidence_passages")
            )

            st.write(
                "Frameworks searched:",
                ", ".join(
                    agent.get("frameworks_searched", [])
                )
            )

            st.caption(
                "The trace records actual tool calls "
                "and search queries, not hidden model "
                "reasoning."
            )

            st.subheader("Tool Execution Timeline")

            for index, entry in enumerate(
                tool_trace, start=1
            ):

                label = (
                    f'Step {index} | '
                    f'{entry.get("tool")} | '
                    f'{entry.get("status")}'
                )

                with st.expander(
                    label,
                    expanded=True
                ):

                    st.write(
                        "Search query:",
                        entry.get("query")
                    )

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Execution time",
                        f'{entry.get("latency", 0):.3f} s'
                    )

                    c2.metric(
                        "Retrieved passages",
                        entry.get("retrieved_passages", 0)
                    )

                    st.write(
                        "Evidence IDs:",
                        ", ".join(
                            entry.get("citation_ids", [])
                        )
                    )

                    if entry.get("error"):

                        st.warning(entry["error"])

            with st.expander("Raw execution trace"):

                st.json(tool_trace)

    # ==============================================
    # TAB 4: PERFORMANCE
    # ==============================================

    with metrics_tab:

        st.subheader("Request Performance")

        latency = result.get("latency", 0)
        retrieval_time = result.get("retrieval_time", 0)

        generation_time = result.get(
            "generation_time"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total latency",
            f"{latency:.2f} s"
        )

        c2.metric(
            "Retrieval",
            f"{retrieval_time:.3f} s"
        )

        c3.metric(
            "Generation",
            (
                f"{generation_time:.3f} s"
                if generation_time is not None
                else "N/A"
            )
        )

        if generation_time is not None:

            other_overhead = (
                latency - retrieval_time - generation_time
            )

            st.caption(
                "Other overhead (approx.): "
                f"{other_overhead:.3f} s"
            )

        st.subheader("Token Consumption")

        input_tokens = result.get("input_tokens")
        output_tokens = result.get("output_tokens")

        total_tokens = (
            input_tokens + output_tokens
            if input_tokens is not None
            and output_tokens is not None
            else "N/A"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Input tokens", input_tokens)
        c2.metric("Output tokens", output_tokens)
        c3.metric("Total LLM tokens", total_tokens)

        c4.metric(
            "Embedding tokens",
            result.get("embedding_tokens", 0)
        )

        hybrid = result.get("hybrid_metrics")

        if hybrid:

            st.subheader("Hybrid Retrieval")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Dense search",
                f'{hybrid["dense_time"]:.3f} s'
            )

            c2.metric(
                "BM25 search",
                f'{hybrid["keyword_time"]:.3f} s'
            )

            c3.metric(
                "Unique candidates",
                hybrid["unique_candidates"]
            )

            with st.expander("Full hybrid metrics"):

                st.json(hybrid)

        reranking = result.get("reranking_metrics")

        if reranking:

            st.subheader("Neural Reranking")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Model loading",
                f'{reranking["model_load_time"]:.3f} s'
            )

            c2.metric(
                "Neural inference",
                f'{reranking["inference_time"]:.3f} s'
            )

            c3.metric(
                "Reranked candidates",
                reranking["reranking_candidates"]
            )

            st.caption(
                f'Model: {reranking["reranker_model"]}'
            )

            with st.expander("Full reranking metrics"):

                st.json(reranking)

        fusion = result.get("rank_fusion_metrics")

        if fusion:

            st.subheader("Weighted Rank Fusion")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Hybrid weight",
                f'{fusion["hybrid_weight"]:.0%}'
            )

            c2.metric(
                "Neural weight",
                f'{fusion["neural_weight"]:.0%}'
            )

            c3.metric(
                "Fusion computation",
                f'{fusion["rank_fusion_time"] * 1000:.3f} ms'
            )

            with st.expander("Full fusion metrics"):

                st.json(fusion)

        if agent:

            st.subheader("Agent Performance")

            st.json(agent)

            st.caption(
                "Agent token totals include all "
                "LLM requests in the execution loop."
            )

        if sources:

            st.metric(
                "Retrieved sources cited",
                f"{len(valid_citations) / len(sources):.0%}"
            )

    # ==============================================
    # TAB 5: EXPERIMENT EXPORT
    # ==============================================

    with export_tab:

        st.subheader("Experiment Record")

        st.write(
            "Experiment ID:",
            experiment["experiment_id"]
        )

        st.write(
            "Timestamp:",
            experiment["timestamp"]
        )

        st.write(
            "Application version:",
            experiment["app_version"]
        )

        st.info(
            st.session_state.get(
                "log_status",
                "Logging status unavailable."
            )
        )

        c1, c2 = st.columns(2)

        c1.download_button(
            "Download JSON",
            data=export_json(experiment),
            file_name=(
                f'medreg_{experiment["experiment_id"]}.json'
            ),
            mime="application/json",
            use_container_width=True
        )

        c2.download_button(
            "Download Text Report",
            data=export_text(experiment),
            file_name=(
                f'medreg_{experiment["experiment_id"]}.txt'
            ),
            mime="text/plain",
            use_container_width=True
        )

    if st.button("Clear analysis"):

        st.session_state.pop("experiment", None)
        st.session_state.pop("log_status", None)

        st.rerun()


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "MedReg AI is an experimental AI engineering "
    "portfolio project, not a certified regulatory "
    "compliance product. The knowledge base contains "
    "the originally published EU MDR and EU AI Act "
    "documents, not necessarily their latest consolidated "
    "versions. Verify all regulatory conclusions against "
    "current official legislation and qualified professionals."
)
