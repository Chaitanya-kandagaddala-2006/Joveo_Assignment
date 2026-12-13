import os

from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def get_gemini():
    """Create and return the Gemini chat model."""

    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        max_retries=2,
    )


def _require_output(result):
    """Treat an unreadable model reply as an error, so it is retried."""
    if result is None:
        raise ValueError("Gemini returned no valid structured output.")
    return result


def get_structured_gemini(schema):
    """Return Gemini structured output, retried if the reply is malformed."""

    llm = get_gemini().with_structured_output(schema)
    return (llm | RunnableLambda(_require_output)).with_retry(
        stop_after_attempt=3
    )