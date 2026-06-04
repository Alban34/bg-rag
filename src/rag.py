"""RAG pipeline: game-filtered retrieval + French answer generation."""

from dataclasses import dataclass

from src.config import TOP_K
from src.llm import generate
from src.vector_store import SearchHit, search


@dataclass
class Answer:
    """A generated answer together with the source chunks used."""

    text: str
    sources: list[SearchHit]


def _build_user_prompt(question_fr: str, hits: list[SearchHit]) -> str:
    context = "\n\n---\n\n".join(
        f"[page {hit.page}] {hit.text}" for hit in hits
    )
    return (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question_fr}\n\n"
        f"ANSWER (in French):"
    )


def answer(question_fr: str, game_id: str, k: int = TOP_K) -> Answer:
    """Retrieve the relevant rules for the chosen game and generate a French answer."""
    hits = search(question_fr, game_id, k)
    if not hits:
        return Answer(
            text="Aucune règle trouvée pour ce jeu. "
            "Vérifie qu'il a bien été indexé.",
            sources=[],
        )
    response = generate(_build_user_prompt(question_fr, hits))
    return Answer(text=response, sources=hits)
