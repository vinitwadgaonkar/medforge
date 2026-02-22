from __future__ import annotations

from typing import Any

from collections.abc import Callable

from app.agents.risk_oracle import score_risk_for_med_list
from app.ledger.schemas import CounterfactualResult
from app.ledger.state import CaseLedger


def _apply_change(meds: list[str], *, remove: str | None = None, add: str | None = None) -> list[str]:
    out = [m for m in meds if m and (remove is None or m.lower() != remove.lower())]
    if add:
        out.append(add)
    # normalize
    seen: set[str] = set()
    uniq: list[str] = []
    for m in out:
        key = m.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        uniq.append(m.strip())
    return uniq


def CounterfactualTwinAgent(
    ledger: CaseLedger,
    *,
    retriever: Callable[[str, int], list[Any]],
) -> CaseLedger:
    patient = ledger.patient_input
    meds = [m.name for m in patient.medications] if patient else []

    risk_before = ledger.risk
    if risk_before is None:
        risk_before, _ = score_risk_for_med_list(patient=patient, phenotype=ledger.phenotype, medications=meds)

    scenarios: list[dict[str, Any]] = [
        {
            "scenario_name": "switch_clopidogrel_to_ticagrelor",
            "remove": "clopidogrel",
            "add": "ticagrelor",
            "evidence_query": "ticagrelor alternative to clopidogrel CYP2C19 poor metabolizer CPIC recommendation",
        },
        {
            "scenario_name": "switch_clopidogrel_to_prasugrel",
            "remove": "clopidogrel",
            "add": "prasugrel",
            "evidence_query": "prasugrel alternative to clopidogrel CYP2C19 poor metabolizer CPIC recommendation",
        },
        {
            "scenario_name": "switch_omeprazole_to_pantoprazole",
            "remove": "omeprazole",
            "add": "pantoprazole",
            "evidence_query": "proton pump inhibitor clopidogrel CYP2C19 omeprazole interaction",
        },
    ]

    results: list[CounterfactualResult] = []
    for sc in scenarios:
        new_meds = _apply_change(meds, remove=sc["remove"], add=sc["add"])
        risk_after, detail = score_risk_for_med_list(
            patient=patient,
            phenotype=ledger.phenotype,
            medications=new_meds,
        )

        ev = retriever(sc["evidence_query"], 2)
        evidence_chunk_ids = [c.chunk_id for c in ev]

        delta = {
            "overall_risk_delta": float(risk_after.overall_risk - risk_before.overall_risk),
            "components_delta": {
                k: float(risk_after.components.get(k, 0.0) - risk_before.components.get(k, 0.0))
                for k in set(risk_before.components) | set(risk_after.components)
            },
        }
        rationale = {
            "meds_before": meds,
            "meds_after": new_meds,
            "evidence_chunk_ids": evidence_chunk_ids,
            "model_detail": detail.get("model_meta", {}),
        }

        results.append(
            CounterfactualResult(
                scenario_name=sc["scenario_name"],
                change={"remove": sc["remove"], "add": sc["add"]},
                risk_before=risk_before,
                risk_after=risk_after,
                delta=delta,
                rationale=rationale,
            )
        )

    ledger.counterfactuals = results
    if results:
        best = min(results, key=lambda r: r.risk_after.overall_risk)
        ledger.best_counterfactual = best.scenario_name
    return ledger

