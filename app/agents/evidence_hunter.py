from __future__ import annotations

from collections.abc import Callable, Iterable

from app.ledger.schemas import EvidenceChunkOut
from app.ledger.state import CaseLedger


DEFAULT_QUERIES = [
    "CPIC clopidogrel CYP2C19 poor metabolizer recommendation alternative P2Y12 inhibitor",
    "CYP2C19 clopidogrel activation reduced function active metabolite clinical outcomes",
    "omeprazole clopidogrel CYP2C19 interaction proton pump inhibitor",
]


def _dedupe(chunks: Iterable[EvidenceChunkOut]) -> list[EvidenceChunkOut]:
    seen: set[int] = set()
    out: list[EvidenceChunkOut] = []
    for c in chunks:
        if c.chunk_id in seen:
            continue
        seen.add(c.chunk_id)
        out.append(c)
    return out


def EvidenceHunterAgent(
    ledger: CaseLedger,
    *,
    retriever: Callable[[str, int], list[EvidenceChunkOut]],
    top_k: int = 5,
) -> CaseLedger:
    queries = list(DEFAULT_QUERIES)
    if ledger.phenotype == "poor_metabolizer":
        queries.insert(0, "CYP2C19 poor metabolizer clopidogrel avoid recommendation CPIC Table")

    retrieved: list[EvidenceChunkOut] = []
    for q in queries:
        ledger.retrieval_queries.append(q)
        retrieved.extend(retriever(q, top_k))

    ledger.evidence = _dedupe(retrieved)
    ledger.index_evidence()
    return ledger

