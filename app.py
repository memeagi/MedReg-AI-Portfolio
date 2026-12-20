import streamlit as st
from src.llm import generate_answer
from openai import AuthenticationError, RateLimitError

st.set_page_config(
    page_title="MedReg AI",
    page_icon="⚕️",
    layout="wide"
)

st.title("MedReg AI")

st.subheader(
    "Intelligent Medical Device Regulatory Assistant"
)

st.write(
    "An AI assistant for navigating European "
    "medical device regulations."
)

# Sidebar configuration
with st.sidebar:
    st.header("Configuration")

    regulation = st.selectbox(
        "Select regulatory framework",
        ["EU MDR", "EU AI Act", "Both"]
    )

    st.info("Development version 0.2.1")
    st.caption("Mode: Baseline LLM")

# Regulatory question input
question = st.text_area(
    "Enter your regulatory question:",
    placeholder="What are the requirements for Class IIa medical devices?",
    height=200,
    max_chars=4000
)

# Analyze regulatory question
if st.button("Analyze Question", type="primary"):

    if not question.strip():
        st.warning("Please enter a regulatory question.")

    else:
        try:
            with st.spinner("Analyzing your regulatory question..."):
                result = generate_answer(question, regulation)

            # Validate response status
            if result["status"] == "completed":
                st.success("Analysis completed.")
            else:
                st.warning(
                    "The AI response is incomplete. "
                    "Do not rely on this answer."
                )

            # Display regulatory analysis
            st.subheader("Regulatory Analysis")

            if result["answer"]:
                st.markdown(result["answer"])
            else:
                st.warning("No answer was generated.")

            # Display performance metrics
            st.divider()
            st.subheader("Performance Metrics")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Model",
                result["model"]
            )

            col2.metric(
                "Response Time",
                f'{result["latency"]} s'
            )

            col3.metric(
                "Input Tokens",
                result["input_tokens"]
            )

            col4.metric(
                "Output Tokens",
                result["output_tokens"]
            )

            st.caption(
                f'Response status: {result["status"]}'
            )

        except AuthenticationError:
            st.error(
                "API authentication failed. "
                "Check your API key."
            )

        except RateLimitError:
            st.error(
                "API quota or rate limit reached. "
                "Check your available credits and usage limits."
            )

        except Exception as error:
            st.error(
                f"Request failed: {type(error).__name__}"
            )

# Regulatory disclaimer
st.divider()

st.warning(
    "Baseline AI mode: Answers have not yet been "
    "verified against official regulatory documents."
)

st.caption(
    "MedReg AI | Research and educational prototype. "
    "Not a substitute for professional regulatory advice."
)
