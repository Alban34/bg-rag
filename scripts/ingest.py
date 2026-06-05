"""Ingestion CLI: PDF(s) -> extract -> chunk -> index into Qdrant.

Examples:
    # Single PDF with explicit names (classic):
    python scripts/ingest.py \\
        --pdf data/pdfs/catan_rules_en.pdf \\
        --game-id catan \\
        --game-name "CATAN"

    # Single PDF, auto-detect game name from first page via Mistral:
    python scripts/ingest.py --pdf data/pdfs/catan_rules_en.pdf

    # Whole directory, auto-detect each game:
    python scripts/ingest.py --dir data/pdfs/
"""

import argparse
import os
import re
import sys

# Allow running this script from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chunk import chunk_pages  # noqa: E402
from src.extract import extract_pdf  # noqa: E402
from src.vector_store import (  # noqa: E402
    delete_points,
    ensure_collection,
    game_point_ids,
    index_chunks,
)
from src.vision_extract import extract_pdf_vision  # noqa: E402


def _slugify(name: str) -> str:
    """Convert a display name to a short slug suitable for game_id."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _detect_game_name(first_page_text: str) -> str:
    """Ask Mistral to extract the board game title from the first page text."""
    from mistralai.client import Mistral

    from src.config import LLM_MODEL, get_mistral_api_key

    client = Mistral(api_key=get_mistral_api_key())
    resp = client.chat.complete(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "This is the first page of a board game rulebook.\n"
                    "What is the exact name of the board game?\n"
                    "Reply with ONLY the game name, nothing else.\n\n"
                    + first_page_text[:2000]
                ),
            }
        ],
    )
    return resp.choices[0].message.content.strip()


def _confirm_game_name(detected: str) -> str:
    """Show the auto-detected name and let the user accept or correct it.

    Auto-detection is best-effort: the title may be stylized, part of an image,
    or belong to a game line (only the chapter name is printed). So we always ask
    the user to confirm. Pressing Enter accepts the suggestion; typing a value
    overrides it.
    """
    prompt = f"      Press Enter to accept '{detected}', or type the correct name: "
    try:
        answer = input(prompt).strip()
    except EOFError:
        answer = ""
    return answer or detected


def _ingest_one(
    pdf_path: str,
    game_id: str | None,
    game_name: str | None,
    confirm: bool = False,
    use_vision: bool = False,
) -> None:
    source_file = os.path.basename(pdf_path)
    extract = extract_pdf_vision if use_vision else extract_pdf
    engine = "Pixtral vision" if use_vision else "Docling"

    print(f"\n{'=' * 60}")
    print(f"PDF: {source_file}")

    if not game_name:
        print(f"[0/3] Auto-detecting game name (first 2 pages, {engine} + Mistral)...")
        preview_pages = extract(pdf_path, max_pages=2)
        first_text = preview_pages[0].text if preview_pages else ""
        detected = _detect_game_name(first_text)
        print(f"      Detected: '{detected}'")
        game_name = _confirm_game_name(detected) if confirm else detected
        if game_name != detected:
            print(f"      Using:    '{game_name}'")

    if not game_id:
        game_id = _slugify(game_name)
        print(f"      Game ID:  '{game_id}'")

    print(f"[1/3] Extracting text ({engine})...")
    pages = extract(pdf_path)
    print(f"      {len(pages)} pages extracted.")

    print("[2/3] Splitting into chunks...")
    chunks = chunk_pages(
        pages,
        game_id=game_id,
        game_name=game_name,
        source_file=source_file,
    )
    print(f"      {len(chunks)} chunks generated.")

    print("[3/3] Indexing into Qdrant...")
    ensure_collection()
    # Index the new chunks first, then drop the old ones. This keeps the game's
    # previous data intact if indexing fails (e.g. a transient API error), so a
    # re-ingestion never leaves a game empty.
    old_ids = game_point_ids(game_id)
    indexed = index_chunks(chunks)
    removed = delete_points(old_ids)
    if removed:
        print(f"      Replaced existing '{game_id}': {removed} old chunk(s) removed.")
    print(f"      Done. {indexed} chunks indexed.")
    print(f"Game '{game_name}' ({game_id}) is ready to be queried.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest board game rulebook(s) into the RAG index."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pdf", help="Path to a single rulebook PDF.")
    source.add_argument(
        "--dir", help="Directory containing PDF rulebooks (all *.pdf files are ingested)."
    )
    parser.add_argument(
        "--game-id",
        help="Short slug (e.g. catan). Auto-derived from name if omitted.",
    )
    parser.add_argument(
        "--game-name",
        help="Display name (e.g. CATAN). Auto-detected from PDF first page if omitted.",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Accept auto-detected names without asking (unattended batch).",
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        help=(
            "Transcribe pages with the Pixtral vision model instead of Docling OCR. "
            "Much better for card-heavy games (slower, uses Mistral vision quota)."
        ),
    )
    args = parser.parse_args()

    # Confirm auto-detected names interactively, unless --yes is given.
    confirm = not args.yes

    if args.dir:
        if args.game_id or args.game_name:
            parser.error(
                "--game-id / --game-name cannot be used with --dir "
                "(use --pdf for a single file with explicit names)."
            )
        if not os.path.isdir(args.dir):
            parser.error(f"Directory not found: {args.dir}")
        pdfs = sorted(
            os.path.join(args.dir, f)
            for f in os.listdir(args.dir)
            if f.lower().endswith(".pdf")
        )
        if not pdfs:
            parser.error(f"No PDF files found in: {args.dir}")
        print(f"Found {len(pdfs)} PDF(s) in {args.dir}:")
        for p in pdfs:
            print(f"  - {os.path.basename(p)}")
        for pdf_path in pdfs:
            _ingest_one(
                pdf_path,
                game_id=None,
                game_name=None,
                confirm=confirm,
                use_vision=args.vision,
            )
    else:
        if not os.path.isfile(args.pdf):
            parser.error(f"File not found: {args.pdf}")
        _ingest_one(
            args.pdf,
            game_id=args.game_id,
            game_name=args.game_name,
            confirm=confirm,
            use_vision=args.vision,
        )


if __name__ == "__main__":
    main()
