"""Embedding wrapper around mistral-embed (mistralai SDK).

Mistral uses a single embedding model for both documents and queries, so there
is no task-type distinction (unlike Gemini). The two public helpers are kept
for API compatibility with the rest of the pipeline.
"""

from functools import lru_cache

from mistralai.client import Mistral

from src.config import EMBEDDING_MODEL, get_mistral_api_key
from src.retry import call_with_retry


@lru_cache(maxsize=1)
def _get_client() -> Mistral:
    return Mistral(api_key=get_mistral_api_key())


def _embed(texts: list[str]) -> list[list[float]]:
    client = _get_client()
    response = call_with_retry(
        lambda: client.embeddings.create(
            model=EMBEDDING_MODEL,
            inputs=texts,
        )
    )
    return [item.embedding for item in response.data]


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed chunks for indexing."""
    return _embed(texts)


def embed_query(text: str) -> list[float]:
    """Embed a single question for search."""
    return _embed([text])[0]
