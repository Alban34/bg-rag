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
def get_gemini_api_key() -> str:
    return _require("GEMINI_API_KEY")


def get_qdrant_url() -> str:
    return _require("QDRANT_URL")


def get_qdrant_api_key() -> str:
    return _require("QDRANT_API_KEY")


# Parameters with defaults
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "boardgames")

# Pipeline constants
EMBEDDING_DIM = 768  # Matryoshka output dimensionality for gemini-embedding-001
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5
