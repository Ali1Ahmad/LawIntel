# LawIntel RAG Assistant

A simple, production-ready **Retrieval-Augmented Generation (RAG)** system for legal documents. Drop PDF court orders or judgments into a folder, index them, and ask questions via a chat UI — answers are grounded in your documents with page-level citations.

---

## System Architecture

```
PDF files → global_corpus/
     ↓
scripts/build_corpus.py
     ↓
ingestion_service (extract + chunk)
     ↓
embedding_service (all-MiniLM-L6-v2)
     ↓
ChromaDB (vectors) + MongoDB (file hashes)
     ↓
[User opens browser → http://127.0.0.1:8000]
     ↓
frontend/index.html (served by FastAPI)
     ↓
[User types a question → POST /ask]
     ↓
retrieval_service → ChromaDB similarity search → top 12 candidates
     ↓
reranker_service → CrossEncoder → top 4 chunks
     ↓
generation_service → Groq LLM (llama-3.3-70b) → answer + citations
     ↓
JSON: { answer, citations: [{source, page, quote}], confidence }
     ↓
frontend renders answer + citation cards with page numbers
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| PDF extraction | pdfplumber |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Reranking | CrossEncoder (ms-marco-MiniLM-L-6-v2) |
| Vector store | ChromaDB (local persistent) |
| Metadata / dedup | MongoDB Atlas |
| LLM | Groq API (llama-3.3-70b-versatile) |
| API server | FastAPI + uvicorn |
| Frontend | Vanilla HTML / CSS / JS (single file) |

---

## Prerequisites

Before starting, make sure you have:

- **Python 3.11+** installed → https://www.python.org/downloads/
- **Git** installed → https://git-scm.com/
- A **Groq API key** → https://console.groq.com (free account)
- A **MongoDB Atlas URI** → https://cloud.mongodb.com (free M0 cluster)

---

## Full Setup Guide (Step by Step)

### Step 1 — Clone the repository

```bash
git clone https://github.com/Ali1Ahmad/LawIntel.git
cd LawIntel/rag
```

### Step 2 — Create a Python virtual environment

```bash
python -m venv venv
```

Activate it:

- **Windows (Git Bash / MINGW):**
  ```bash
  source venv/Scripts/activate
  ```

- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```

- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

You should see `(venv)` appear at the start of your terminal prompt.

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> This will download ~2 GB of ML model weights on first run (sentence-transformers + CrossEncoder). Be patient.

### Step 4 — Set up environment variables

Copy the example file and fill in your credentials:

```bash
cp .env.example .env
```

Open `.env` in a text editor and fill in:

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
MONGO_URI=mongodb+srv://youruser:yourpassword@cluster0.xxxxx.mongodb.net/?appName=Cluster0
CHROMA_DB_DIR=./chroma_db
GLOBAL_CORPUS_DIR=./global_corpus
```

**How to get these:**

| Key | Where to get it |
|---|---|
| `GROQ_API_KEY` | https://console.groq.com → API Keys → Create Key |
| `MONGO_URI` | MongoDB Atlas → Your Cluster → Connect → Drivers → Copy connection string |

> ⚠️ **Never commit `.env` to Git.** It is already listed in `.gitignore`.

### Step 5 — Add your PDF documents

Create the corpus folder and drop your PDF files in:

```bash
mkdir -p global_corpus
```

Then copy your PDFs into `rag/global_corpus/`. Example:

```
rag/global_corpus/
    case_697_2025.pdf
    case_730_2025.pdf
    any_other_document.pdf
```

### Step 6 — Index the PDFs

This extracts text, creates embeddings, and stores them in ChromaDB:

```bash
python scripts/build_corpus.py
```

Expected output:
```
[OK] Connected to MongoDB.
============================================================
  RAG Corpus Builder
============================================================
[INDEX] Processing case_697_2025.pdf ...
[EMBED] Embedding 7 chunks ...
[OK] Embedding model loaded.
[OK] case_697_2025.pdf — 7 chunks indexed.
...
============================================================
  SYNC SUMMARY
============================================================
  PDFs on disk       : 2
  Indexed (new/updated): 2
  Skipped (unchanged): 0
  Removed chunks     : 0
  Empty / invalid    : 0
============================================================
```

> **Note:** On first run, the embedding model (~90MB) downloads automatically. Subsequent runs skip unchanged files.

### Step 7 — Start the server

```bash
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

Expected output:
```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Started reloader process ...
[OK] Connected to MongoDB.
INFO:     Application startup complete.
```

### Step 8 — Open the chat UI

Open your browser and go to:

```
http://127.0.0.1:8000
```

You will see the **RAG Assistant** chat interface. Type a question and press Enter.

---

## Daily Usage (After Setup)

Once set up, each time you want to use the system:

```bash
# 1. Activate virtual environment
source venv/Scripts/activate      # Windows Git Bash
# or
.\venv\Scripts\Activate.ps1       # Windows PowerShell

# 2. (Only if you added new PDFs)
python scripts/build_corpus.py

# 3. Start the server
uvicorn server:app --host 127.0.0.1 --port 8000 --reload

# 4. Open browser → http://127.0.0.1:8000
```

---

## Adding New PDFs

1. Drop new PDF files into `rag/global_corpus/`
2. Run `python scripts/build_corpus.py` — only new/changed files are re-indexed
3. The server does **not** need to restart — or use the **🔄 Sync Corpus** button in the UI sidebar

---

## API Reference

### `GET /health`
Check if the server is running.
```bash
curl http://127.0.0.1:8000/health
# Response: {"status": "ok"}
```

### `POST /ask`
Ask a question grounded in your documents.
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is this case about?\"}"
```

Response:
```json
{
  "answer": "The case concerns...",
  "citations": [
    {
      "source": "case_697_2025.pdf",
      "page": 3,
      "quote": "The petitioner seeks post-arrest bail..."
    }
  ],
  "confidence": "high",
  "retrieval_source": "Global corpus"
}
```

### `POST /sync`
Re-index the `global_corpus/` folder (same as running `build_corpus.py`).
```bash
curl -X POST http://127.0.0.1:8000/sync
```

Response:
```json
{
  "pdfs_on_disk": 2,
  "indexed": 0,
  "skipped_unchanged": 2,
  "removed_chunks": 0,
  "empty_or_invalid": 0
}
```

---

## Troubleshooting

### `ModuleNotFoundError` on any import
Make sure the virtual environment is **activated** (`(venv)` in your prompt) before running any command.

### `GROQ_API_KEY is required` error
Your `.env` file is missing or not in the `rag/` directory. Re-check Step 4.

### MongoDB SSL / connection error
The system runs in **degraded mode** automatically — vector search and Q&A still work. Only SHA-256 deduplication (skipping unchanged files) is disabled. To fix, ensure your MongoDB Atlas cluster allows connections from your IP: Atlas → Network Access → Add IP Address → Allow from anywhere (`0.0.0.0/0`).

### `uvicorn: command not found`
Use `python -m uvicorn` instead:
```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

### Browser shows "This site can't be reached"
Use `127.0.0.1` instead of `localhost`:
```
http://127.0.0.1:8000
```

### Slow first response
The ML models (embedding + reranker) load lazily on the first question. This takes ~10–20 seconds on first use. Subsequent questions are fast.

---

## Project Structure

```
rag/
├── global_corpus/          ← Drop PDF files here (gitignored)
├── chroma_db/              ← ChromaDB auto-creates this (gitignored)
├── frontend/
│   └── index.html          ← Single-file dark chat UI
├── schemas/
│   ├── retrieval.py        ← Pydantic models (RetrievedChunk, RetrievalResult)
│   └── answer.py           ← Pydantic models (Citation, GroundedAnswer)
├── services/
│   ├── ingestion_service.py     ← PDF text extraction + chunking
│   ├── global_corpus_service.py ← Sync global_corpus/ → ChromaDB + MongoDB
│   ├── embedding_service.py     ← Sentence-transformer (lazy-loaded)
│   ├── reranker_service.py      ← CrossEncoder reranker (lazy-loaded)
│   ├── retrieval_service.py     ← ChromaDB semantic search
│   └── generation_service.py   ← RAG pipeline: retrieve → LLM → citations
├── scripts/
│   └── build_corpus.py     ← One-shot indexer
├── config.py               ← Reads .env
├── database.py             ← ChromaDB + MongoDB manager
├── server.py               ← FastAPI app
├── .env                    ← Your secrets (DO NOT COMMIT)
├── .env.example            ← Template for teammates
├── requirements.txt
└── README.md
```
