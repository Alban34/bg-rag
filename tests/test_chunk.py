"""Tests for the chunking module (no network dependency)."""

from src.chunk import chunk_pages
from src.extract import PageText


def test_chunk_attaches_metadata():
    pages = [PageText(page=3, text="Rule one. " * 300)]
    chunks = chunk_pages(
        pages, game_id="catan", game_name="CATAN", source_file="catan.pdf"
    )
    assert chunks
    first = chunks[0]
    assert first.game_id == "catan"
    assert first.game_name == "CATAN"
    assert first.source_file == "catan.pdf"
    assert first.page == 3


def test_chunk_indices_are_sequential():
    pages = [
        PageText(page=1, text="Some rule text. " * 200),
        PageText(page=2, text="More rule text. " * 200),
    ]
    chunks = chunk_pages(
        pages, game_id="g", game_name="G", source_file="g.pdf"
    )
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))
    assert {c.page for c in chunks} == {1, 2}


def test_blank_input_yields_no_chunks():
    pages = [PageText(page=1, text="   ")]
    chunks = chunk_pages(
        pages, game_id="g", game_name="G", source_file="g.pdf"
    )
    assert chunks == []
