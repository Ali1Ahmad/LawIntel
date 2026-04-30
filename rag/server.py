import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from services.generation_service import generate_answer
from services.global_corpus_service import sync_global_corpus

app = FastAPI(
    title="RAG Assistant API",
    description="Simple RAG system with ChromaDB + MongoDB + Groq LLM",
    version="1.0.0",
)

# Allow all origins so frontend can call API even from filesystem
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
_frontend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")
app.mount("/static", StaticFiles(directory=_frontend_dir), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(os.path.join(_frontend_dir, "index.html"))


# ── Request / Response Models ──────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: AskRequest):
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")
    try:
        result = generate_answer(body.question.strip())
        return result.model_dump()
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)})


@app.post("/sync")
def sync():
    try:
        summary = sync_global_corpus()
        return summary
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)})
