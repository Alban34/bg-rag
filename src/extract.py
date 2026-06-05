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


def _bottom_number(blocks: list[str]) -> int | None:
    """Return the last short digits-only text block on a page, if any.

    The page number printed in a booklet usually appears as its own short,
    digits-only block near the bottom of the page, so we scan from the end.
    """
    for block in reversed(blocks):
        stripped = block.strip()
        if stripped.isdigit() and len(stripped) <= 3:
            return int(stripped)
    return None


def _resolve_printed_pages(pages: list[tuple[int, list[str]]]) -> list[int]:
    """Map physical page numbers to the page numbers printed in the rulebook.

    Rulebooks often have an unnumbered cover, so the PDF's physical page sequence
    (what Docling reports) is shifted from the page numbers printed in the booklet.
    Printed numbers increase by 1 per physical page with a *constant* offset, so we
    read a candidate number from the bottom of each page and keep the offset shared
    by the most pages. Spurious numbers (card costs, stats on card-heavy games) do
    not form a consistent offset, so they are ignored. If no offset wins clearly,
    we fall back to the physical page numbers.
    """
    offsets: dict[int, int] = {}
    for page_no, blocks in pages:
        candidate = _bottom_number(blocks)
        if candidate is None:
            continue
        offset = candidate - page_no
        # Printed numbering starts at 1 on some physical page, so the printed
        # number never exceeds the physical one: only small, non-positive offsets
        # are plausible (a real cover adds just a few unnumbered pages).
        if -9 <= offset <= 0:
            offsets[offset] = offsets.get(offset, 0) + 1

    if offsets:
        best_offset, support = max(offsets.items(), key=lambda kv: kv[1])
        if support >= 2:
            return [page_no + best_offset for page_no, _ in pages]
    return [page_no for page_no, _ in pages]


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

    sorted_pages = sorted(pages.items())
    printed = _resolve_printed_pages(sorted_pages)
    return [
        PageText(page=printed[i], text="\n\n".join(blocks))
        for i, (_, blocks) in enumerate(sorted_pages)
    ]
