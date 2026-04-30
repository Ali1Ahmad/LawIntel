import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threading
from typing import List

from schemas.retrieval import RetrievedChunk


class RerankerService:
    """Lazy-loaded, thread-safe CrossEncoder reranker service."""

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    def _load_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers.cross_encoder import CrossEncoder

                    print("[INFO] Loading reranker model cross-encoder/ms-marco-MiniLM-L-6-v2 ...")
                    self._model = CrossEncoder(
                        "cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu"
                    )
                    print("[OK] Reranker model loaded.")

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: int = 4,
    ) -> List[RetrievedChunk]:
        """
        Score all [query, chunk.text] pairs via CrossEncoder.
        Attach rerank_score and rank to each chunk.
        Return top_k sorted descending by rerank score.
        """
        if not candidates:
            return []

        self._load_model()

        pairs = [[query, chunk.text] for chunk in candidates]
        scores = self._model.predict(pairs, show_progress_bar=False)

        # Attach scores and rank
        scored = sorted(
            zip(scores, candidates), key=lambda x: x[0], reverse=True
        )

        result = []
        for rank_idx, (score, chunk) in enumerate(scored[:top_k], start=1):
            chunk.rerank_score = float(score)
            chunk.rank = rank_idx
            result.append(chunk)

        return result


# Module-level singleton
reranker_service = RerankerService()
