import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import threading
from typing import List


class EmbeddingService:
    """Lazy-loaded, thread-safe sentence-transformer embedding service."""

    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    def _load_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    print("[INFO] Loading embedding model all-MiniLM-L6-v2 ...")
                    self._model = SentenceTransformer(
                        "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
                    )
                    print("[OK] Embedding model loaded.")

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string and return a float list."""
        self._load_model()
        embedding = self._model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        return embedding.tolist()

    def embed_documents(
        self, texts: List[str], batch_size: int = 64
    ) -> List[List[float]]:
        """Embed a list of documents in batches and return list of float lists."""
        self._load_model()
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 50,
        )
        return [emb.tolist() for emb in embeddings]


# Module-level singleton
embedding_service = EmbeddingService()
