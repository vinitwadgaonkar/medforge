from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.ledger.schemas import (
    CounterfactualResult,
    EvidenceChunkOut,
    MechanismChain,
    PatientInput,
    RiskVector,
)


class CaseLedger(BaseModel):
    """
    Shared state object used by all LangGraph agents.

    This is the single source of truth for computed signals and provenance.
    """

    run_id: str | None = None
    patient_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.utcnow())

    patient_input: PatientInput | None = None

    # Derived PGx mechanism
    genotype: str | None = None
    phenotype: str | None = None
    mechanism: list[MechanismChain] = Field(default_factory=list)

    # Evidence retrieval
    retrieval_queries: list[str] = Field(default_factory=list)
    evidence: list[EvidenceChunkOut] = Field(default_factory=list)
    evidence_by_id: dict[int, EvidenceChunkOut] = Field(default_factory=dict)

    # Model scoring
    ddi_scores: dict[str, Any] = Field(default_factory=dict)
    risk: RiskVector | None = None

    # Counterfactual “digital twin”
    counterfactuals: list[CounterfactualResult] = Field(default_factory=list)
    best_counterfactual: str | None = None

    # Policy + confidence
    policy_events: list[dict[str, Any]] = Field(default_factory=list)
    confidence: dict[str, Any] = Field(default_factory=dict)

    def index_evidence(self) -> None:
        self.evidence_by_id = {e.chunk_id: e for e in self.evidence}

