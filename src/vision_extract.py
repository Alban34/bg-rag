"""Vision-based PDF extraction using Mistral's Pixtral model.

Plain OCR (Docling/RapidOCR) struggles with card-heavy rulebooks, where the text
is baked into artwork, split across many small cards, and stylized. Instead of
reading flat OCR output, we render each page to an image and ask a vision model
to transcribe it into clean, structured English. This dramatically improves the
indexed text quality for such games, and lets the model read the printed page
number directly from the page.

The public function mirrors :func:`src.extract.extract_pdf` (same ``PageText``
return type), so it is a drop-in alternative in the ingestion pipeline.
"""

import base64
import re

import fitz  # PyMuPDF

from src.extract import PageText
from src.retry import call_with_retry

# Render scale: 2.0 ~= 144 DPI, enough for small card text without huge payloads.
_RENDER_ZOOM = 2.0

_TRANSCRIBE_PROMPT = (
    "This is one page of a board game rulebook (often card-heavy: the text may be "
    "printed on many small cards, in boxes, or over artwork).\n"
    "Transcribe ALL readable text on the page into clean, well-structured English.\n"
    "Rules:\n"
    "- Keep the reading order and group related text (headings, card names, card "
    "effects, rules paragraphs).\n"
    "- For each distinct card or box, put its title then its text together.\n"
    "- Fix obvious OCR-style glitches; do not invent content that is not visible.\n"
    "- Ignore purely decorative artwork with no text.\n"
    "Answer in EXACTLY this format and nothing else:\n"
    "PAGE: <the printed page number, or NONE if no number is visible>\n"
    "---\n"
    "<the full transcription>"
)


def _render_page_png(page: "fitz.Page") -> bytes:
    """Render a PDF page to PNG bytes."""
    matrix = fitz.Matrix(_RENDER_ZOOM, _RENDER_ZOOM)
    pixmap = page.get_pixmap(matrix=matrix)
    return pixmap.tobytes("png")


def _parse_response(content: str) -> tuple[int | None, str]:
    """Parse the 'PAGE: <n>\\n---\\n<text>' answer, tolerating minor deviations."""
    content = content.strip()
    printed: int | None = None

    # Split on the first '---' delimiter line.
    parts = re.split(r"(?m)^-{3,}\s*$", content, maxsplit=1)
    if len(parts) == 2:
        header, text = parts[0].strip(), parts[1].strip()
    else:
        header, text = content, content

    match = re.search(r"PAGE:\s*(\d{1,3})", header)
    if match:
        printed = int(match.group(1))

    # If no delimiter was found, strip a leading PAGE line from the text.
    if len(parts) != 2:
        text = re.sub(r"(?m)^\s*PAGE:\s*\S+\s*$", "", text, count=1).strip()

    return printed, text


def _transcribe_page(client, model: str, png_bytes: bytes) -> tuple[int | None, str]:
    """Send a rendered page to the vision model and return (printed_page, text)."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    response = call_with_retry(
        lambda: client.chat.complete(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _TRANSCRIBE_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": f"data:image/png;base64,{b64}",
                        },
                    ],
                }
            ],
        )
    )
    return _parse_response(response.choices[0].message.content)


def extract_pdf_vision(pdf_path: str, max_pages: int | None = None) -> list[PageText]:
    """Extract a PDF as per-page texts using the Pixtral vision model.

    Each page is rendered to an image and transcribed by the vision model, which
    also reads the printed page number when visible. When the model cannot read a
    printed number, we fall back to the physical page index.

    Args:
        pdf_path: Path to the PDF file.
        max_pages: If set, stop after this many pages (useful for fast previews).
    """
    from mistralai.client import Mistral

    from src.config import VISION_MODEL, get_mistral_api_key

    client = Mistral(api_key=get_mistral_api_key())

    pages: list[PageText] = []
    with fitz.open(pdf_path) as doc:
        total = doc.page_count if max_pages is None else min(max_pages, doc.page_count)
        for physical in range(total):
            png = _render_page_png(doc[physical])
            printed, text = _transcribe_page(client, VISION_MODEL, png)
            if not text:
                continue
            page_no = printed if isinstance(printed, int) and 0 < printed < 1000 else physical + 1
            pages.append(PageText(page=page_no, text=text))
    return pages
