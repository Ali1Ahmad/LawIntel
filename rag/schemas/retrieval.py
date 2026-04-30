from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class QueryScopePlan(BaseModel):
    mode: str  # "global_only"
    use_global: bool
    reason: str = ""


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    metadata: Dict[str, Any]
    source_name: str  # filename
    source_scope: str = "global"
    vector_score: float = 0.0
    rerank_score: Optional[float] = None
    rank: Optional[int] = None


class RetrievalResult(BaseModel):
    query: str
    candidates: List[RetrievedChunk]
    final_chunks: List[RetrievedChunk]
    used_reranker: bool = False
    retrieval_source_summary: str = ""
