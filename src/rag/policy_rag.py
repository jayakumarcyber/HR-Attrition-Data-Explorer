"""Page-cited TF-IDF retrieval over uploaded HR Policy PDF/Markdown/Text documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.schemas import PolicyChunk, PolicyIndexStatus


@dataclass
class PolicyIndex:
    """In-memory page-cited index for uploaded HR policy documents."""

    chunks: list[dict[str, Any]] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    vectorizer: TfidfVectorizer | None = None
    matrix: Any = None
    indexed_at: str | None = None

    def status(self) -> PolicyIndexStatus:
        return PolicyIndexStatus(
            documents=list(self.documents),
            total_chunks=len(self.chunks),
            indexed_at=self.indexed_at,
        )


def _split_text(text: str, chunk_size: int = 550, overlap: int = 100) -> list[str]:
    clean = " ".join(text.split())
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        chunks.append(clean[start:end])
        if end == len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _extract_pages(filename: str, content: bytes) -> list[tuple[int, str]]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(content))
        return [(idx + 1, page.extract_text() or "") for idx, page in enumerate(reader.pages)]
    if suffix in {".txt", ".md"}:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1")
        return [(1, text)]
    raise ValueError(f"Unsupported policy document format '{suffix}'. Use .pdf, .md, or .txt.")


def index_policy_documents(
    files: list[tuple[str, bytes]],
    existing_index: PolicyIndex | None = None,
) -> PolicyIndex:
    """Parse uploaded policy documents into page-cited chunks and build TF-IDF index."""
    chunks = list(existing_index.chunks) if existing_index else []
    documents = list(existing_index.documents) if existing_index else []

    for filename, content in files:
        if not content:
            continue
        pages = _extract_pages(filename, content)
        doc_added = False
        for page_num, page_text in pages:
            for piece in _split_text(page_text):
                chunks.append(
                    {
                        "chunk_id": f"POL-{len(chunks) + 1:03d}",
                        "source_file": filename,
                        "page_number": page_num,
                        "excerpt": piece,
                    }
                )
                doc_added = True
        if doc_added and filename not in documents:
            documents.append(filename)

    if not chunks:
        return PolicyIndex(chunks=[], documents=[], indexed_at=None)

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c["excerpt"] for c in chunks])
    return PolicyIndex(
        chunks=chunks,
        documents=documents,
        vectorizer=vectorizer,
        matrix=matrix,
        indexed_at=datetime.now(timezone.utc).isoformat(),
    )


def query_policy_index(
    index: PolicyIndex | None,
    query: str,
    *,
    top_k: int = 3,
    min_score: float = 0.05,
) -> list[PolicyChunk]:
    """Retrieve the most relevant HR policy excerpts with exact file and page citations."""
    if index is None or not index.chunks or index.vectorizer is None or index.matrix is None:
        return []
    q_vec = index.vectorizer.transform([query])
    sims = linear_kernel(q_vec, index.matrix).flatten()
    top_indices = np.argsort(sims)[::-1][:top_k]

    results: list[PolicyChunk] = []
    for idx in top_indices:
        score = float(sims[idx])
        if score < min_score:
            continue
        ch = index.chunks[int(idx)]
        results.append(
            PolicyChunk(
                chunk_id=ch["chunk_id"],
                source_file=ch["source_file"],
                page_number=int(ch["page_number"]),
                score=round(score, 4),
                excerpt=ch["excerpt"],
            )
        )
    return results
