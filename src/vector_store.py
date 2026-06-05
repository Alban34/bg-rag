"""Qdrant client: collection setup, indexing, game-filtered search, game listing."""

import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from src.config import (
    EMBEDDING_DIM,
    QDRANT_COLLECTION,
    get_qdrant_api_key,
    get_qdrant_url,
)
from src.embeddings import embed_documents, embed_query

if TYPE_CHECKING:
    from src.chunk import Chunk


@dataclass
class SearchHit:
    """A search result: chunk text, metadata and similarity score."""

    text: str
    game_id: str
    game_name: str
    source_file: str
    page: int
    chunk_index: int
    score: float


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    return QdrantClient(url=get_qdrant_url(), api_key=get_qdrant_api_key())


def ensure_collection() -> None:
    """Create the collection if it does not already exist."""
    client = get_client()
    if not client.collection_exists(QDRANT_COLLECTION):
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=EMBEDDING_DIM, distance=Distance.COSINE
            ),
        )
        client.create_payload_index(
            collection_name=QDRANT_COLLECTION,
            field_name="game_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )


def delete_game(game_id: str) -> int:
    """Remove all chunks of a game so it can be re-ingested cleanly.

    Returns the number of points deleted. Safe to call when the game (or the
    collection) does not exist yet.
    """
    client = get_client()
    if not client.collection_exists(QDRANT_COLLECTION):
        return 0
    before = client.count(collection_name=QDRANT_COLLECTION, exact=True).count
    client.delete(
        collection_name=QDRANT_COLLECTION,
        points_selector=Filter(
            must=[FieldCondition(key="game_id", match=MatchValue(value=game_id))]
        ),
    )
    after = client.count(collection_name=QDRANT_COLLECTION, exact=True).count
    return before - after


def game_point_ids(game_id: str) -> list[str]:
    """Return the ids of all points currently stored for a game."""
    client = get_client()
    if not client.collection_exists(QDRANT_COLLECTION):
        return []
    ids: list[str] = []
    next_page = None
    while True:
        records, next_page = client.scroll(
            collection_name=QDRANT_COLLECTION,
            scroll_filter=Filter(
                must=[FieldCondition(key="game_id", match=MatchValue(value=game_id))]
            ),
            with_payload=False,
            with_vectors=False,
            limit=256,
            offset=next_page,
        )
        ids.extend(record.id for record in records)
        if next_page is None:
            break
    return ids


def delete_points(ids: list[str]) -> int:
    """Delete points by id. Returns the number of ids requested."""
    if not ids:
        return 0
    client = get_client()
    client.delete(collection_name=QDRANT_COLLECTION, points_selector=ids)
    return len(ids)


def index_chunks(chunks: list["Chunk"]) -> int:
    """Index a list of chunks. Returns the number of points indexed.

    Point ids are random UUIDs, so re-ingesting a game never collides with the
    ids of other games. Call delete_game(game_id) first to replace a game.
    """
    ensure_collection()
    client = get_client()
    vectors = embed_documents([c.text for c in chunks])
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "text": chunk.text,
                "game_id": chunk.game_id,
                "game_name": chunk.game_name,
                "source_file": chunk.source_file,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    client.upsert(collection_name=QDRANT_COLLECTION, points=points)
    return len(points)


def search(question: str, game_id: str, k: int) -> list[SearchHit]:
    """Search the closest chunks, restricted to the selected game."""
    client = get_client()
    query_vector = embed_query(question)
    results = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        query_filter=Filter(
            must=[FieldCondition(key="game_id", match=MatchValue(value=game_id))]
        ),
        limit=k,
    ).points
    return [
        SearchHit(
            text=r.payload["text"],
            game_id=r.payload["game_id"],
            game_name=r.payload["game_name"],
            source_file=r.payload["source_file"],
            page=r.payload["page"],
            chunk_index=r.payload["chunk_index"],
            score=r.score,
        )
        for r in results
    ]


def list_games() -> list[dict]:
    """List the distinct games present in the collection."""
    client = get_client()
    if not client.collection_exists(QDRANT_COLLECTION):
        return []

    games: dict[str, str] = {}
    next_page = None
    while True:
        records, next_page = client.scroll(
            collection_name=QDRANT_COLLECTION,
            with_payload=["game_id", "game_name"],
            with_vectors=False,
            limit=256,
            offset=next_page,
        )
        for record in records:
            payload = record.payload or {}
            game_id = payload.get("game_id")
            if game_id and game_id not in games:
                games[game_id] = payload.get("game_name", game_id)
        if next_page is None:
            break

    return [{"id": gid, "name": name} for gid, name in sorted(games.items())]
