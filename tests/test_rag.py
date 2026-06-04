"""Tests for the RAG pipeline with mocked dependencies (no network calls)."""

from src import rag
from src.vector_store import SearchHit


def test_answer_without_hits_returns_message(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda q, g, k: [])
    result = rag.answer("Combien de cartes ?", "catan")
    assert result.sources == []
    assert "indexé" in result.text.lower()


def test_answer_builds_prompt_and_returns_sources(monkeypatch):
    hits = [
        SearchHit(
            text="Each player draws two cards.",
            game_id="catan",
            game_name="CATAN",
            source_file="catan.pdf",
            page=4,
            chunk_index=7,
            score=0.9,
        )
    ]
    captured = {}

    def fake_generate(prompt: str) -> str:
        captured["prompt"] = prompt
        return "Chaque joueur pioche deux cartes."

    monkeypatch.setattr(rag, "search", lambda q, g, k: hits)
    monkeypatch.setattr(rag, "generate", fake_generate)

    result = rag.answer("Combien de cartes pioche-t-on ?", "catan")

    assert result.text == "Chaque joueur pioche deux cartes."
    assert result.sources == hits
    assert "page 4" in captured["prompt"]
    assert "Each player draws two cards." in captured["prompt"]
