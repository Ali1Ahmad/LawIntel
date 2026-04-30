import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
import chromadb
from chromadb.config import Settings


class DatabaseManager:
    def __init__(self):
        self.use_mongodb = False
        self.db = None
        self.chunks_meta_collection = None
        self._mongo_client = None
        self._chroma_client = None
        self._global_collection = None

        self._connect_mongodb()

    def _connect_mongodb(self):
        try:
            from pymongo import MongoClient
            from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError

            self._mongo_client = MongoClient(
                config.MONGO_URI, serverSelectionTimeoutMS=5000
            )
            # Force a connection to verify it works
            self._mongo_client.admin.command("ping")
            self.db = self._mongo_client["rag_db"]
            self.chunks_meta_collection = self.db["global_corpus_meta"]
            self.use_mongodb = True
            print("[OK] Connected to MongoDB.")
        except Exception as e:
            print(f"[ERROR] MongoDB connection failed: {e}")
            print("[WARN] Running in degraded mode — no hash deduplication.")
            self.use_mongodb = False

    def get_global_collection(self):
        if self._global_collection is not None:
            return self._global_collection

        os.makedirs(config.CHROMA_DB_DIR, exist_ok=True)
        self._chroma_client = chromadb.PersistentClient(
            path=config.CHROMA_DB_DIR,
        )
        self._global_collection = self._chroma_client.get_or_create_collection(
            name="global_collection",
            metadata={"hnsw:space": "cosine"},
        )
        return self._global_collection

    def delete_chunks_by_filename(self, collection, filename: str) -> int:
        try:
            results = collection.get(
                where={"filename": filename},
                include=["metadatas"],
            )
            ids = results.get("ids", [])
            if ids:
                collection.delete(ids=ids)
            return len(ids)
        except Exception as e:
            print(f"[WARN] Could not delete chunks for {filename}: {e}")
            return 0

    def get_global_indexed_filenames(self) -> set:
        try:
            collection = self.get_global_collection()
            results = collection.get(include=["metadatas"])
            filenames = set()
            for meta in results.get("metadatas", []):
                if meta and "filename" in meta:
                    filenames.add(meta["filename"])
            return filenames
        except Exception as e:
            print(f"[WARN] Could not get indexed filenames: {e}")
            return set()

    def load_hash_map(self) -> dict:
        if not self.use_mongodb:
            return {}
        try:
            docs = list(self.chunks_meta_collection.find({}, {"_id": 0}))
            return {d["filename"]: d["sha256"] for d in docs if "filename" in d}
        except Exception as e:
            print(f"[WARN] Could not load hash map: {e}")
            return {}

    def upsert_hash(self, filename: str, sha256: str, chunk_count: int):
        if not self.use_mongodb:
            return
        try:
            self.chunks_meta_collection.update_one(
                {"filename": filename},
                {
                    "$set": {
                        "filename": filename,
                        "sha256": sha256,
                        "chunk_count": chunk_count,
                    }
                },
                upsert=True,
            )
        except Exception as e:
            print(f"[WARN] Could not upsert hash for {filename}: {e}")

    def delete_hash(self, filename: str):
        if not self.use_mongodb:
            return
        try:
            self.chunks_meta_collection.delete_one({"filename": filename})
        except Exception as e:
            print(f"[WARN] Could not delete hash for {filename}: {e}")


db_manager = DatabaseManager()
