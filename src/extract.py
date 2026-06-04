"""PDF text extraction using Docling (native text + built-in OCR fallback).

Docling auto-detects scanned pages and applies OCR, so no manual native-vs-scanned
heuristic is needed. Every text item carries provenance information, including the
page number, which we keep so that answers can always cite the rulebook page.
"""

from dataclasses import dataclass

from docling.document_converter import DocumentConverter

_converter: DocumentConverter | None = None


@dataclass
class PageText:
    """Text extracted for a single page (1-indexed)."""

    page: int
    text: str


def _get_converter() -> DocumentConverter:
    """Lazily build a single converter (model loading is expensive)."""
    global _converter
    if _converter is None:
        _converter = DocumentConverter()
    return _converter


def extract_pdf(pdf_path: str) -> list[PageText]:
    """Extract a PDF as a list of per-page texts.

    Text items are grouped by their provenance page number so that every chunk
    can later be tied back to an exact rulebook page.
    """
    converter = _get_converter()
    document = converter.convert(pdf_path).document

    pages: dict[int, list[str]] = {}
    for item in document.texts:
        text = (getattr(item, "text", "") or "").strip()
        prov = getattr(item, "prov", None)
        if not text or not prov:
            continue
        page_no = prov[0].page_no
        pages.setdefault(page_no, []).append(text)

    return [
        PageText(page=page_no, text="\n\n".join(blocks))
        for page_no, blocks in sorted(pages.items())
    ]
