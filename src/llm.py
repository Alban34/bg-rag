"""Generation wrapper around Gemini (google-genai SDK).

The end-user answer is always produced in French, even though the source rules
are in English. This is enforced through the system instruction.
"""

from functools import lru_cache

from google import genai
from google.genai import types

from src.config import LLM_MODEL, get_gemini_api_key

SYSTEM_PROMPT = """You are an expert assistant for board game rules.
Always answer in French, clearly and concisely, relying ONLY on the provided
context (excerpts from the official rulebook, written in English).
Each context excerpt is prefixed with its rulebook page, e.g. "[page 4]".
You MUST cite the source page(s) in your answer, for example: "(voir page 4)".
This page citation is mandatory so the user can verify the rule in the rulebook.
If the answer is not in the context, say so explicitly and do not invent a rule.
Do not make assumptions beyond the context."""


@lru_cache(maxsize=1)
def _get_client() -> genai.Client:
    return genai.Client(api_key=get_gemini_api_key())


def generate(user_prompt: str) -> str:
    """Generate an answer from the user prompt (context + question)."""
    client = _get_client()
    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    return response.text
