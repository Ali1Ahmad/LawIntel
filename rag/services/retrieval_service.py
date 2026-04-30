import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database import db_manager
from schemas.retrieval import RetrievedChunk, RetrievalResult
from services.embedding_service import embedding_service
from services.reranker_service import reranker_service


def query_chunks(
    question: str, n_results: int = 12, top_k: int = 4
) -> RetrievalResult:
    """
    Perform semantic search against ChromaDB global collection,
    then rerank results with CrossEncoder.

    Returns a RetrievalResult with candidates and final_chunks.
    """
    # 1. Embed the query
    embedding = embedding_service.embed_query(question)

    # 2. Query ChromaDB
    collection = db_manager.get_global_collection()

    # Guard: don't request more results than exist
    total_items = collection.count()
    actual_n = min(n_results, total_items) if total_items > 0 else 0

    if actual_n == 0:
        return RetrievalResult(
            query=question,
            candidates=[],
            final_chunks=[],
            used_reranker=False,
            retrieval_source_summary="No documents indexed.",
        )

    results = collection.query(
        query_embeddings=[embedding],
        n_results=actual_n,
        include=["metadatas", "distances", "documents"],
    )

    # 3. Convert to RetrievedChunk objects
    candidates = []
    ids_list = results.get("ids", [[]])[0]
    docs_list = results.get("documents", [[]])[0]
    dists_list = results.get("distances", [[]])[0]
    metas_list = results.get("metadatas", [[]])[0]

    for chunk_id, text, distance, meta in zip(
        ids_list, docs_list, dists_list, metas_list
    ):
        # ChromaDB cosine distance: 0 = identical, 2 = opposite
        vector_score = 1.0 - distance
        source_name = meta.get("filename", "Unknown") if meta else "Unknown"

        candidates.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                text=text,
                metadata=meta or {},
                source_name=source_name,
                source_scope="global",
                vector_score=vector_score,
            )
        )

    # 4. Rerank
    final_chunks = reranker_service.rerank(question, candidates, top_k=top_k)

    return RetrievalResult(
        query=question,
        candidates=candidates,
        final_chunks=final_chunks,
        used_reranker=True,
        retrieval_source_summary=f"Global corpus — {len(candidates)} candidates → {len(final_chunks)} after reranking",
    )
