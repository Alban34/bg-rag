"""Split extracted page texts into chunks carrying game and page metadata."""

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.extract import PageText


@dataclass
class Chunk:
    """A text fragment ready to be indexed, with its metadata."""

    text: str
    game_id: str
    game_name: str
    source_file: str
    page: int
    chunk_index: int


_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def chunk_pages(
    pages: list[PageText],
    game_id: str,
    game_name: str,
    source_file: str,
) -> list[Chunk]:
    """Split per-page texts into chunks and attach game and page metadata."""
    chunks: list[Chunk] = []
    for page in pages:
        text = page.text.strip()
        if not text:
            continue
        for piece in _splitter.split_text(text):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                Chunk(
                    text=piece,
                    game_id=game_id,
                    game_name=game_name,
                    source_file=source_file,
                    page=page.page,
                    chunk_index=len(chunks),
                )
            )
    return chunks
