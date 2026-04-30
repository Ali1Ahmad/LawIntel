"""
Build corpus script — indexes all PDFs in global_corpus/ into ChromaDB + MongoDB.

Usage:
    python scripts/build_corpus.py
"""

import sys
import os

# Add project root to sys.path so all imports resolve correctly
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from services.global_corpus_service import sync_global_corpus


def main():
    print("=" * 60)
    print("  RAG Corpus Builder")
    print("=" * 60)
    print()

    summary = sync_global_corpus()

    print()
    print("=" * 60)
    print("  SYNC SUMMARY")
    print("=" * 60)
    print(f"  PDFs on disk       : {summary['pdfs_on_disk']}")
    print(f"  Indexed (new/updated): {summary['indexed']}")
    print(f"  Skipped (unchanged): {summary['skipped_unchanged']}")
    print(f"  Removed chunks     : {summary['removed_chunks']}")
    print(f"  Empty / invalid    : {summary['empty_or_invalid']}")
    print("=" * 60)
    print()
    print("Done! Start the server with:")
    print("  uvicorn server:app --host 0.0.0.0 --port 8000 --reload")
    print()


if __name__ == "__main__":
    main()
