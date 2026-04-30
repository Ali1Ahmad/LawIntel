import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hashlib
from typing import Dict

from config import config
from database import db_manager
from services.ingestion_service import (
    assign_chunk_pages,
    extract_text_from_pdf,
    split_text_into_chunks,
)
from services.embedding_service import embedding_service


def _compute_sha256(filepath: str) -> str:
    """Compute SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()


def sync_global_corpus() -> Dict:
    """
    Synchronize the global_corpus/ directory with ChromaDB and MongoDB.

    Steps:
    1. Ensure the corpus directory exists.
    2. List PDFs on disk and get indexed filenames from ChromaDB.
    3. Remove chunks for deleted files.
    4. Index new/changed files.

    Returns a summary dict.
    """
    # 1. Ensure directory exists
    os.makedirs(config.GLOBAL_CORPUS_DIR, exist_ok=True)

    # 2. Get ChromaDB collection
    collection = db_manager.get_global_collection()

    # 3. List PDFs on disk
    pdf_files = [
        f
        for f in os.listdir(config.GLOBAL_CORPUS_DIR)
        if f.lower().endswith(".pdf")
    ]
    disk_names = {os.path.basename(f) for f in pdf_files}

    # 4. Get currently indexed filenames
    indexed_names = db_manager.get_global_indexed_filenames()

    # 5. Load stored SHA-256 hashes from MongoDB
    stored_hashes = db_manager.load_hash_map()

    # Counters
    removed_chunks = 0
    indexed = 0
    skipped_unchanged = 0
    empty_or_invalid = 0

    # 6. REMOVAL STEP — remove chunks for files no longer on disk
    for name in indexed_names - disk_names:
        count = db_manager.delete_chunks_by_filename(collection, name)
        db_manager.delete_hash(name)
        removed_chunks += count
        print(f"[REMOVE] {name} — {count} chunks deleted.")

    # 7. INDEXING STEP
    for filename in pdf_files:
        filepath = os.path.join(config.GLOBAL_CORPUS_DIR, filename)

        # Check file size
        file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
        if file_size_mb > config.MAX_FILE_SIZE_MB:
            print(f"[SKIP] {filename} exceeds {config.MAX_FILE_SIZE_MB}MB limit.")
            empty_or_invalid += 1
            continue

        # Compute SHA-256
        sha256 = _compute_sha256(filepath)

        # Check if unchanged
        if filename in stored_hashes and stored_hashes[filename] == sha256:
            print(f"[SKIP] {filename} unchanged.")
            skipped_unchanged += 1
            continue

        # Extract text
        print(f"[INDEX] Processing {filename} ...")
        try:
            full_text, page_count = extract_text_from_pdf(filepath)
        except Exception as e:
            print(f"[ERROR] Failed to extract {filename}: {e}")
            empty_or_invalid += 1
            continue

        if not full_text.strip():
            print(f"[SKIP] {filename} has no extractable text.")
            db_manager.delete_chunks_by_filename(collection, filename)
            db_manager.delete_hash(filename)
            empty_or_invalid += 1
            continue

        # Chunk
        chunks = split_text_into_chunks(full_text)
        if not chunks:
            print(f"[SKIP] {filename} produced no chunks.")
            empty_or_invalid += 1
            continue

        # Assign page numbers
        chunk_pages = assign_chunk_pages(chunks)

        # Embed
        print(f"[EMBED] Embedding {len(chunks)} chunks for {filename} ...")
        embeddings = embedding_service.embed_documents(chunks)

        # Remove stale chunks first (idempotent)
        db_manager.delete_chunks_by_filename(collection, filename)

        # Build ChromaDB inputs
        ids = [f"global_{filename}_chunk_{i}" for i in range(len(chunks))]
        metadatas = []
        for i, page in enumerate(chunk_pages):
            meta = {
                "filename": filename,
                "source_scope": "global",
                "page_count": page_count,
                "chunk_index": i,
            }
            if page is not None:
                meta["start_page"] = page
            metadatas.append(meta)

        # Add to ChromaDB
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas,
        )

        # Store hash
        db_manager.upsert_hash(filename, sha256, len(chunks))
        indexed += 1
        print(f"[OK] {filename} — {len(chunks)} chunks indexed.")

    summary = {
        "pdfs_on_disk": len(pdf_files),
        "indexed": indexed,
        "skipped_unchanged": skipped_unchanged,
        "removed_chunks": removed_chunks,
        "empty_or_invalid": empty_or_invalid,
    }
    print(f"\n[SYNC COMPLETE] {summary}")
    return summary
