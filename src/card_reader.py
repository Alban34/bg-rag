"""Card reader: explain a photographed game card, grounded in the rulebook.

The user photographs a single card; we (1) transcribe it with the vision model to
get a retrieval query, (2) fetch the most relevant rule chunks from the game's
index, and (3) ask the vision model to explain the card IN FRENCH while looking at
the photo and relying on those official rules, citing the rulebook page(s).
"""

import base64
from dataclasses import dataclass

from src.config import TOP_K, VISION_MODEL, get_mistral_api_key
from src.retry import call_with_retry
from src.vector_store import SearchHit, search

_CARD_OCR_PROMPT = (
    "This is a photo of a single board game card. Transcribe its title and all of "
    "its printed text and icons into a short English description. Reply with the "
    "transcription only, no commentary."
)

_EXPLAIN_SYSTEM_PROMPT = """You are an expert assistant for board game rules.
You are shown a photo of a single game card and excerpts from the official
rulebook (in English). Each excerpt is prefixed with its page, e.g. "[page 4]".
Explain IN FRENCH, clearly and concisely, what the card does and how to use it,
relying on the rulebook excerpts. Decode the card's icons and values using the
rules.
You MUST cite the rulebook page(s) you rely on, for example: "(voir page 4)".
This page citation is mandatory so the user can verify the rule in the rulebook.
If the rules needed to explain the card are not in the excerpts, say so explicitly
and do not invent a rule."""


@dataclass
class CardExplanation:
    """An explanation of a photographed card together with the rule sources used."""

    text: str
    sources: list[SearchHit]
    card_text: str


def _data_url(image_bytes: bytes, mime: str) -> str:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _vision_call(client, image_url: str, system: str | None, text: str) -> str:
    user_content = [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": image_url},
    ]
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_content})
    response = call_with_retry(
        lambda: client.chat.complete(model=VISION_MODEL, messages=messages)
    )
    return response.choices[0].message.content.strip()


def explain_card(
    image_bytes: bytes,
    game_id: str,
    question_fr: str | None = None,
    mime: str = "image/jpeg",
    k: int = TOP_K,
) -> CardExplanation:
    """Explain a photographed card for the given game, grounded in the rulebook.

    Args:
        image_bytes: Raw bytes of the card photo.
        game_id: The selected game's id (used to filter retrieval).
        question_fr: Optional specific question in French about the card.
        mime: Image MIME type (e.g. "image/jpeg" or "image/png").
        k: Number of rule chunks to retrieve.
    """
    from mistralai.client import Mistral

    client = Mistral(api_key=get_mistral_api_key())
    image_url = _data_url(image_bytes, mime)

    # 1. Transcribe the card to build a good retrieval query.
    card_text = _vision_call(client, image_url, None, _CARD_OCR_PROMPT)

    # 2. Retrieve the most relevant rule chunks for this game.
    query = f"{card_text}\n\n{question_fr}" if question_fr else card_text
    hits = search(query, game_id, k)

    # 3. Explain the card in French, grounded in the retrieved rules.
    context = "\n\n---\n\n".join(f"[page {hit.page}] {hit.text}" for hit in hits)
    user_text = (
        f"RULEBOOK EXCERPTS:\n{context}\n\n"
        f"CARD (as read from the photo):\n{card_text}\n\n"
    )
    if question_fr:
        user_text += f"QUESTION (in French): {question_fr}\n\n"
    user_text += "EXPLAIN THE CARD (in French):"

    explanation = _vision_call(client, image_url, _EXPLAIN_SYSTEM_PROMPT, user_text)
    return CardExplanation(text=explanation, sources=hits, card_text=card_text)
