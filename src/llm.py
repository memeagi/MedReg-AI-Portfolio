import os
import time
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")


def generate_answer(question, regulation="EU MDR"):
    """Generate a baseline regulatory answer."""

    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        timeout=120.0,
        max_retries=0
    )

    instructions = """
    You are MedReg AI, a medical device regulatory
    research assistant.

    Explain regulatory requirements clearly.
    Distinguish facts from assumptions.
    Do not invent regulatory citations.
    Acknowledge uncertainty.
    Provide a concise but complete answer.
    State that answers require verification against
    official regulatory documents.
    """

    start_time = time.perf_counter()

    response = client.responses.create(
        model=MODEL,
        instructions=instructions,
        input=f"Regulation: {regulation}\nQuestion: {question}",
        max_output_tokens=4000,
        store=False
    )

    elapsed_time = time.perf_counter() - start_time

    return {
        "answer": response.output_text,
        "model": MODEL,
        "latency": round(elapsed_time, 2),
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "status": response.status
    }
