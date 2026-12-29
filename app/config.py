import os
from pathlib import Path
from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH)


def get_database_url() -> str:
    """Return DATABASE_URL from environment without logging it."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    return url


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY from environment without logging it."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    return key


def get_gemini_model() -> str:
    """Return GEMINI_MODEL from environment, defaulting to gemini-3.1-flash-lite."""
    return os.environ.get("GEMINI_MODEL") or "gemini-3.1-flash-lite"


def get_internal_port() -> str:
    """Return the internal HTTP port the FastAPI server listens on."""
    return os.environ.get("PORT") or "8000"


def get_rate_limit_per_min() -> int:
    """Return per-IP requests-per-minute limit for POST /run."""
    return int(os.environ.get("RATE_LIMIT_PER_MIN") or "10")


def get_max_daily_llm_calls() -> int:
    """Return daily UTC cap on real LLM invocations for POST /run."""
    return int(os.environ.get("MAX_DAILY_LLM_CALLS") or "50")
