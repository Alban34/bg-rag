"""Configuration and environment variable loading."""

import os

from dotenv import load_dotenv

load_dotenv()


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(
            f"Missing environment variable: {name}. "
            f"Copy .env.example to .env and fill it in."
        )
    return value


# Secrets (resolved at runtime, not at import time, to keep tests simple)
def get_mistral_api_key() -> str:
    return _require("MISTRAL_API_KEY")


def get_qdrant_url() -> str:
    return _require("QDRANT_URL")


def get_qdrant_api_key() -> str:
    return _require("QDRANT_API_KEY")


def get_app_password() -> str | None:
    """Optional UI password. If unset/empty, the app is open (no password gate)."""
    return os.getenv("APP_PASSWORD") or None


# Parameters with defaults
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "mistral-embed")
LLM_MODEL = os.getenv("LLM_MODEL", "mistral-small-latest")
VISION_MODEL = os.getenv("VISION_MODEL", "pixtral-12b-latest")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "boardgames")

# Pipeline constants
EMBEDDING_DIM = 1024  # Output dimensionality for mistral-embed
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5
