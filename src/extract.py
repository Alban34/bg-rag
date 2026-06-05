"""PDF text extraction using Docling (native text + built-in OCR fallback).

Docling auto-detects scanned pages and applies OCR, so no manual native-vs-scanned
heuristic is needed. Every text item carries provenance information, including the
page number, which we keep so that answers can always cite the rulebook page.
"""

from dataclasses import dataclass

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

_converter: DocumentConverter | None = None


@dataclass
class PageText:
    """Text extracted for a single page (1-indexed)."""

    page: int
    text: str


def _get_converter() -> DocumentConverter:
    """Lazily build a single converter (model loading is expensive).

    Force the CPU device: the layout model relies on float64, which the Apple
    Silicon MPS backend does not support, so MPS would crash the conversion.
    """
    global _converter
    if _converter is None:
        pipeline_options = PdfPipelineOptions()
        pipeline_options.accelerator_options = AcceleratorOptions(
            device=AcceleratorDevice.CPU
        )
        _converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
    return _converter


def _detect_printed_page(blocks: list[str], fallback: int) -> int:
    """Return the page number printed on the page, if any.

    Rulebooks often have an unnumbered cover, so the PDF's physical page sequence
    (what Docling reports) is shifted from the page numbers printed in the booklet
    and read by the user. The printed number usually appears as its own short,
    digits-only text block near the bottom of the page. We use the last such block;
    if none is found (e.g. cover or back page), we fall back to the physical number.
    """
    for block in reversed(blocks):
        stripped = block.strip()
        if stripped.isdigit() and len(stripped) <= 3:
            return int(stripped)
    return fallback


def extract_pdf(pdf_path: str, max_pages: int | None = None) -> list[PageText]:
    """Extract a PDF as a list of per-page texts.

    Text items are grouped by their provenance page number, then remapped to the
    page number printed in the rulebook so that every chunk can be tied back to
    the exact page a reader sees.

    Args:
        pdf_path: Path to the PDF file.
        max_pages: If set, stop after extracting this many pages (useful for
            fast title detection without processing the whole document).
    """
    converter = _get_converter()
    if max_pages is not None:
        try:
            document = converter.convert(
                pdf_path, page_range=(1, max_pages)
            ).document
        except TypeError:
            # Older Docling versions may not support page_range
            document = converter.convert(pdf_path).document
    else:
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
        PageText(
            page=_detect_printed_page(blocks, fallback=page_no),
            text="\n\n".join(blocks),
        )
        for page_no, blocks in sorted(pages.items())
    ]
