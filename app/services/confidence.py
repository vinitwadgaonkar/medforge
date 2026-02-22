from __future__ import annotations

from typing import Any

from app.ledger.schemas import ConfidenceJSON
from app.ledger.state import CaseLedger


def compute_confidence(*, ledger: CaseLedger, report_json: dict[str, Any]) -> dict[str, Any]:
    claims = report_json.get("claims", []) or []
    citation_coverage = 0.0
    if claims:
        with_citations = sum(1 for c in claims if c.get("citations"))
        citation_coverage = with_citations / max(1, len(claims))

    evidence_count = len(ledger.evidence)
    ddi_meta = (ledger.ddi_scores or {}).get("model_meta", {})
    used_fallback = bool(ddi_meta.get("used_fallback", False))

    signals = {
        "citation_coverage": float(citation_coverage),
        "evidence_count": float(min(1.0, evidence_count / 10.0)),
        "model_penalty": 0.2 if used_fallback else 0.0,
    }
    overall = max(0.0, min(1.0, 0.55 * signals["citation_coverage"] + 0.45 * signals["evidence_count"] - signals["model_penalty"]))

    notes: list[str] = []
    if used_fallback:
        notes.append("DDI model unavailable; fallback scorer used (audited).")
    if citation_coverage < 1.0:
        notes.append("Some claims may be omitted to enforce no-citation-no-claim policy.")

    return ConfidenceJSON(overall=overall, signals=signals, notes=notes).model_dump()

