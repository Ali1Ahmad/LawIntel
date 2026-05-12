import sys
import os

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
from typing import List, Optional, Set, Tuple

import requests

from config import config
from schemas.answer import Citation, GroundedAnswer
from services.retrieval_service import query_chunks


_PAGE_MARKER_RE = re.compile(r"\[Page\s+\d+\]")
_NOISE_LINE_RE = re.compile(r"^[\W\d\s]{0,10}$")  # Lines that are purely symbols/numbers


def _clean_quote(text: str) -> str:
    """
    Strip [Page N] markers, remove noisy lines, return first ~150 readable chars.
    """
    # Remove [Page N] markers
    cleaned = _PAGE_MARKER_RE.sub("", text)

    # Split into lines, filter noise
    lines = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if stripped and not _NOISE_LINE_RE.match(stripped):
            lines.append(stripped)

    readable = " ".join(lines).strip()
    return readable[:150].strip()


def _extract_page(chunk_meta: dict, chunk_text: str) -> Optional[int]:
    """
    Try to get a page number from:
    1. metadata["start_page"]
    2. Regex scan of chunk text for [Page N]
    """
    if "start_page" in chunk_meta:
        try:
            return int(chunk_meta["start_page"])
        except (ValueError, TypeError):
            pass

    match = _PAGE_MARKER_RE.search(chunk_text)
    if match:
        num_match = re.search(r"\d+", match.group())
        if num_match:
            return int(num_match.group())

    return None


def generate_answer(question: str) -> GroundedAnswer:
    """
    Full RAG pipeline:
    1. Retrieve + rerank chunks
    2. Build context and citations
    3. Call OpenRouter LLM
    4. Return GroundedAnswer
    """
    # 1. Retrieve
    retrieval = query_chunks(question)

    if not retrieval.final_chunks:
        return GroundedAnswer(
            answer="No relevant information found.",
            citations=[],
            confidence="low",
            retrieval_source="Global corpus",
        )

    # 2. Build context (top 3 chunks)
    top_chunks = retrieval.final_chunks[:3]
    context_parts = [chunk.text for chunk in top_chunks]
    context = "\n\n---\n\n".join(context_parts)

    # 3. Build citations (deduplicate by source+page)
    citations: List[Citation] = []
    seen: Set[Tuple[str, Optional[int]]] = set()

    for chunk in top_chunks:
        page = _extract_page(chunk.metadata, chunk.text)
        quote = _clean_quote(chunk.text)

        key = (chunk.source_name, page)
        if key in seen or not quote:
            continue
        seen.add(key)

        citations.append(
            Citation(
                source=chunk.source_name,
                page=page,
                quote=quote,
            )
        )

    # 4. Build system prompt
    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY the "
        "following content retrieved from documents:\n\n"
        f"{context}\n\n"
        "Rules:\n"
        "- Answer only from the provided content.\n"
        "- Be factual and concise.\n"
        "- If the content does not contain the answer, say "
        '"I could not find this in the documents."\n'
        "- Do not make up information."
    )

    # 5. Call OpenRouter API
    headers = {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://lawintel.local",
        "X-Title": "LawIntel RAG",
    }
    payload = {
        "model": "x-ai/grok-4.1-fast",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        "temperature": 0.2,
        "max_tokens": 1024,
    }

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        answer_text = data["choices"][0]["message"]["content"].strip()
    except requests.exceptions.Timeout:
        answer_text = "The request timed out. Please try again."
    except requests.exceptions.RequestException as e:
        answer_text = f"Error communicating with the LLM: {e}"

    # 6. Return GroundedAnswer
    confidence = "high" if len(retrieval.final_chunks) >= 2 else "low"

    return GroundedAnswer(
        answer=answer_text,
        citations=citations,
        confidence=confidence,
        retrieval_source="Global corpus",
    )
