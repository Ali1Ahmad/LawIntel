from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


class Citation(BaseModel):
    source: str          # human-readable filename
    page: Optional[int] = None  # page number if found
    quote: str           # short excerpt from the chunk


class GroundedAnswer(BaseModel):
    answer: str
    citations: List[Citation]
    confidence: str      # "high" | "low"
    retrieval_source: str
