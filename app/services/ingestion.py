from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import TYPE_CHECKING

import httpx

from app.config import get_settings
from app.ledger.audit import canonical_json
from app.ledger.schemas import EvidenceChunkOut
from app.services.memory_store import MemoryStore

if TYPE_CHECKING:  # pragma: no cover
    from sqlalchemy.orm import Session


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _chunk_text(text: str, *, max_chars: int = 1000, overlap: int = 150) -> list[str]:
    text = " ".join((text or "").split())
    if not text:
        return []

    chunks: list[str] = []
    i = 0
    while i < len(text):
        j = min(len(text), i + max_chars)
        chunk = text[i:j].strip()
        if chunk:
            chunks.append(chunk)
        if j >= len(text):
            break
        i = max(0, j - overlap)
    return chunks


@dataclass(frozen=True)
class IngestResult:
    doc_id: int
    chunks_added: int
    chunks_total: int


def download_if_missing(*, pdf_url: str, pdf_path: str) -> Path:
    dest = Path(pdf_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        r = client.get(pdf_url)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def _extract_pages(pdf_file: Path) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_file))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        pages.append((idx, page.extract_text() or ""))
    return pages


class Embedder:
    def __init__(self, model_name: str, *, dim: int = 384):
        self.model_name = model_name
        self.dim = dim
        self._backend: Any | None = None

    def _lazy_init(self) -> None:
        if self._backend is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._backend = SentenceTransformer(self.model_name)
        except Exception:
            self._backend = "hash"

    def encode(self, texts: list[str]) -> list[list[float]]:
        self._lazy_init()
        if self._backend == "hash":
            return [_hash_embed(t, dim=self.dim) for t in texts]
        # sentence-transformers path
        emb = self._backend.encode(texts, normalize_embeddings=True)
        return emb.tolist()  # type: ignore[no-any-return]


def _hash_embed(text: str, *, dim: int) -> list[float]:
    # Deterministic hashing embedder fallback (no downloads).
    vec = [0.0] * dim
    for tok in (text or "").lower().split():
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        vec[idx] += 1.0
    # L2 normalize
    norm = sum(v * v for v in vec) ** 0.5
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def ingest_cpic_pdf(db: "Session") -> IngestResult:
    from sqlalchemy import select

    from app.db.models import EvidenceChunk, EvidenceDoc

    settings = get_settings()
    pdf_path = settings.cpic_pdf_path
    pdf_url = settings.cpic_pdf_url

    pdf_file = download_if_missing(pdf_url=pdf_url, pdf_path=pdf_path)

    existing = db.execute(select(EvidenceDoc).where(EvidenceDoc.uri == pdf_url)).scalar_one_or_none()
    if existing:
        doc = existing
    else:
        doc = EvidenceDoc(
            source="CPIC",
            title="CPIC Guideline for CYP2C19 Genotype and Clopidogrel Therapy (2022 update)",
            uri=pdf_url,
        )
        db.add(doc)
        db.flush()

    pages = _extract_pages(pdf_file)
    embedder = Embedder(settings.embed_model)

    chunks_total = 0
    chunks_added = 0

    for page_num, page_text in pages:
        chunk_texts = _chunk_text(page_text)
        if not chunk_texts:
            continue
        chunks_total += len(chunk_texts)

        embeddings = embedder.encode(chunk_texts)
        for text, emb in zip(chunk_texts, embeddings, strict=True):
            chunk_hash = _sha256_hex(
                canonical_json(
                    {
                        "source": doc.source,
                        "uri": doc.uri,
                        "page": page_num,
                        "text": text,
                    }
                )
            )
            exists = db.execute(select(EvidenceChunk.id).where(EvidenceChunk.chunk_hash == chunk_hash)).first()
            if exists:
                continue
            row = EvidenceChunk(doc_id=doc.id, page=page_num, text=text, embedding=emb, chunk_hash=chunk_hash)
            db.add(row)
            chunks_added += 1

    db.commit()
    return IngestResult(doc_id=doc.id, chunks_added=chunks_added, chunks_total=chunks_total)


def retrieve_evidence(
    db: "Session",
    *,
    run_id: str | None,
    query: str,
    top_k: int = 6,
) -> list[EvidenceChunkOut]:
    from sqlalchemy import select

    from app.db.models import EvidenceChunk, EvidenceDoc, RunEvidence

    settings = get_settings()
    embedder = Embedder(settings.embed_model)
    q_emb = embedder.encode([query])[0]

    distance = EvidenceChunk.embedding.cosine_distance(q_emb)
    stmt = (
        select(EvidenceChunk, EvidenceDoc, distance.label("distance"))
        .join(EvidenceDoc, EvidenceDoc.id == EvidenceChunk.doc_id)
        .order_by(distance.asc())
        .limit(top_k)
    )
    rows = db.execute(stmt).all()

    outs: list[EvidenceChunkOut] = []
    for chunk, doc, dist in rows:
        score = float(1.0 - float(dist))
        outs.append(EvidenceChunkOut(source=doc.source, page=chunk.page, chunk_id=chunk.id, text=chunk.text))
        if run_id:
            db.add(RunEvidence(run_id=uuid.UUID(str(run_id)), chunk_id=chunk.id, retrieval_score=score))
    db.commit()
    return outs


def ingest_cpic_pdf_memory(store: MemoryStore) -> dict[str, Any]:
    settings = get_settings()
    pdf_file = download_if_missing(pdf_url=settings.cpic_pdf_url, pdf_path=settings.cpic_pdf_path)
    doc_id = store.add_evidence_doc(
        source="CPIC",
        title="CPIC Guideline for CYP2C19 Genotype and Clopidogrel Therapy (2022 update)",
        uri=settings.cpic_pdf_url,
    )
    pages = _extract_pages(pdf_file)
    embedder = Embedder(settings.embed_model)

    chunks_added = 0
    chunks_total = 0
    for page_num, page_text in pages:
        chunk_texts = _chunk_text(page_text)
        if not chunk_texts:
            continue
        chunks_total += len(chunk_texts)
        embeddings = embedder.encode(chunk_texts)
        for text, emb in zip(chunk_texts, embeddings, strict=True):
            store.add_evidence_chunk(source="CPIC", uri=settings.cpic_pdf_url, page=page_num, text=text, embedding=emb)
            chunks_added += 1
    return {"ok": True, "doc_id": doc_id, "chunks_added": chunks_added, "chunks_total": chunks_total}


def retrieve_evidence_memory(
    store: MemoryStore,
    *,
    run_id: str | None,
    query: str,
    top_k: int = 6,
) -> list[EvidenceChunkOut]:
    settings = get_settings()
    embedder = Embedder(settings.embed_model)
    q_emb = embedder.encode([query])[0]

    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    scored: list[tuple[float, int]] = []
    for cid, ch in store.evidence_chunks.items():
        scored.append((cosine(q_emb, ch.embedding), cid))
    scored.sort(reverse=True)
    top = scored[:top_k]

    outs: list[EvidenceChunkOut] = []
    for score, cid in top:
        ch = store.evidence_chunks[cid]
        outs.append(EvidenceChunkOut(source=ch.source, page=ch.page, chunk_id=ch.chunk_id, text=ch.text))
    # In memory mode, retrieval trace is stored via audit, not a table.
    return outs

