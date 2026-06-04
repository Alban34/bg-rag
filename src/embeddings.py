"""Embedding wrapper around gemini-embedding-001 (google-genai SDK).

Task types matter for retrieval quality:
- ``RETRIEVAL_DOCUMENT`` when embedding chunks during ingestion;
- ``RETRIEVAL_QUERY`` when embedding a user question.

Both must use the same ``output_dimensionality``.
"""

from functools import lru_cache

from google import genai
from google.genai import types

from src.config import EMBEDDING_DIM, EMBEDDING_MODEL, get_gemini_api_key


@lru_cache(maxsize=1)
def _get_client() -> genai.Client:
    return genai.Client(api_key=get_gemini_api_key())


def _embed(texts: list[str], task_type: str) -> list[list[float]]:
    client = _get_client()
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return [embedding.values for embedding in response.embeddings]


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed chunks for indexing."""
    return _embed(texts, task_type="RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> list[float]:
    """Embed a single question for search."""
    return _embed([text], task_type="RETRIEVAL_QUERY")[0]
