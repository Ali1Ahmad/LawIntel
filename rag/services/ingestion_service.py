import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
from typing import List, Optional, Tuple

import pdfplumber


def extract_text_from_pdf(filepath: str) -> Tuple[str, int]:
    """
    Extract full text from a PDF, prefixing each page with [Page N].
    Returns (full_text, page_count).
    """
    pages_text = []
    page_count = 0

    with pdfplumber.open(filepath) as pdf:
        page_count = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages_text.append(f"[Page {i + 1}]\n{text}")

    full_text = "\n\n".join(pages_text)
    return full_text, page_count


def split_text_into_chunks(
    text: str, chunk_size: int = 1000, overlap: int = 200
) -> List[str]:
    """
    Split text into overlapping character-level chunks with word-boundary breaks.
    """
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            # Last chunk — take the rest
            chunks.append(text[start:].strip())
            break

        # Try to break at a word boundary
        boundary = text.rfind(" ", start, end)
        if boundary == -1 or boundary <= start:
            boundary = end  # No space found, hard cut

        chunk = text[start:boundary].strip()
        if chunk:
            chunks.append(chunk)

        # Move forward, stepping back by overlap
        start = boundary - overlap
        if start < 0:
            start = 0

        # Safety: ensure we always advance
        if start >= boundary:
            start = boundary + 1

    return [c for c in chunks if c]


def assign_chunk_pages(chunks: List[str]) -> List[Optional[int]]:
    """
    Scan each chunk for [Page N] markers.
    Inherit page number from the previous chunk if not found.
    Returns a list of page numbers (same length as chunks).
    """
    page_pattern = re.compile(r"\[Page\s+(\d+)\]")
    pages: List[Optional[int]] = []
    last_page: Optional[int] = None

    for chunk in chunks:
        match = page_pattern.search(chunk)
        if match:
            last_page = int(match.group(1))
            pages.append(last_page)
        else:
            pages.append(last_page)  # Inherit last known page

    return pages
