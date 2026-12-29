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
