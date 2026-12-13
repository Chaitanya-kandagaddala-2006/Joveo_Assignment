
import os
from dotenv import load_dotenv

load_dotenv()

# LLM configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Jobs API configuration
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
ADZUNA_COUNTRY = os.getenv("ADZUNA_COUNTRY", "in")

# Agent configuration
MIN_POSTINGS_TARGET = int(
    os.getenv("MIN_POSTINGS_TARGET", "50")
)

MAX_SEARCH_RETRIES = int(
    os.getenv("MAX_SEARCH_RETRIES", "2")
)

DEFAULT_CURRENCY = os.getenv("DEFAULT_CURRENCY", "INR")


def validate_llm_config():
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. "
            "Please configure your .env file."
        )


def validate_adzuna_config():
    if not ADZUNA_APP_ID or not ADZUNA_APP_KEY:
        raise ValueError(
            "Adzuna credentials are missing. "
            "Please configure your .env file."
        )
