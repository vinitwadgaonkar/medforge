from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.ledger.schemas import Claim, ReportJSON
from app.ledger.state import CaseLedger


def _cite_first(ledger: CaseLedger, n: int = 2) -> list[int]:
    return [e.chunk_id for e in ledger.evidence[:n]]


def _no_citation_no_claim(claims: list[Claim]) -> list[Claim]:
    return [c for c in claims if c.citations]


def build_report(*, ledger: CaseLedger) -> dict[str, Any]:
    citations = _cite_first(ledger, 3)

    claims: list[Claim] = []
    if ledger.phenotype in {"poor_metabolizer", "intermediate_metabolizer"}:
        claims.append(
            Claim(
                statement=(
                    f"CYP2C19 phenotype '{ledger.phenotype}' predicts reduced clopidogrel activation, "
                    "which can reduce antiplatelet effectiveness in relevant indications."
                ),
                citations=citations[:2],
            )
        )
        claims.append(
            Claim(
                statement="Guideline-supported alternatives (e.g., ticagrelor or prasugrel) may be preferred over clopidogrel for reduced CYP2C19 function phenotypes when clinically appropriate.",
                citations=citations[:2],
            )
        )

    if ledger.patient_input:
        meds = [m.name.lower() for m in ledger.patient_input.medications]
        if "clopidogrel" in meds and "omeprazole" in meds:
            claims.append(
                Claim(
                    statement="Concomitant omeprazole with clopidogrel is a medication-safety concern due to potential CYP2C19-related reduction in clopidogrel activation; consider alternative acid suppression strategies when appropriate.",
                    citations=citations[:3],
                )
            )

    claims = _no_citation_no_claim(claims)

    report = ReportJSON(
        run_id=str(ledger.run_id or ""),
        generated_at=datetime.now(timezone.utc),
        patient_summary={
            "demographics": (ledger.patient_input.demographics if ledger.patient_input else {}),
            "medications": ([m.model_dump() for m in ledger.patient_input.medications] if ledger.patient_input else []),
            "labs": ([l.model_dump() for l in ledger.patient_input.labs] if ledger.patient_input else []),
            "genotype": ledger.genotype,
            "phenotype": ledger.phenotype,
        },
        top_risks=[
            {
                "overall_risk": (ledger.risk.overall_risk if ledger.risk else None),
                "warnings": (ledger.risk.warnings if ledger.risk else []),
                "components": (ledger.risk.components if ledger.risk else {}),
            }
        ],
        mechanism=ledger.mechanism,
        claims=claims,
        counterfactuals=ledger.counterfactuals,
        evidence=ledger.evidence,
    )
    return report.model_dump()

