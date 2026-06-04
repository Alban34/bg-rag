"""Ingestion CLI for one game: PDF -> extract -> chunk -> index into Qdrant.

Example:
    python scripts/ingest.py \\
        --pdf data/pdfs/catan_rules_en.pdf \\
        --game-id catan \\
        --game-name "CATAN"
"""

import argparse
import os
import sys

# Allow running this script from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chunk import chunk_pages  # noqa: E402
from src.extract import extract_pdf  # noqa: E402
from src.vector_store import ensure_collection, index_chunks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest one game into the RAG index.")
    parser.add_argument("--pdf", required=True, help="Path to the rulebook PDF.")
    parser.add_argument("--game-id", required=True, help="Short id (e.g. catan).")
    parser.add_argument("--game-name", required=True, help="Display name (e.g. CATAN).")
    args = parser.parse_args()

    if not os.path.isfile(args.pdf):
        parser.error(f"File not found: {args.pdf}")

    source_file = os.path.basename(args.pdf)

    print(f"[1/3] Extracting text from {source_file} (Docling)...")
    pages = extract_pdf(args.pdf)
    print(f"      {len(pages)} pages extracted.")

    print("[2/3] Splitting into chunks...")
    chunks = chunk_pages(
        pages,
        game_id=args.game_id,
        game_name=args.game_name,
        source_file=source_file,
    )
    print(f"      {len(chunks)} chunks generated.")

    print("[3/3] Indexing into Qdrant...")
    ensure_collection()
    next_id = index_chunks(chunks)
    print(f"      Done. {len(chunks)} chunks indexed (next id: {next_id}).")
    print(f"\nGame '{args.game_name}' is ready to be queried.")


if __name__ == "__main__":
    main()
