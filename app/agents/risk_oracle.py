from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

from app.config import get_settings
from app.ledger.schemas import PatientInput, RiskVector
from app.ledger.state import CaseLedger


@dataclass(frozen=True)
class DDIPairScore:
    drug_a: str
    drug_b: str
    label: str
    probabilities: dict[str, float]
    p_interaction: float
    used_fallback: bool


_MODEL_CACHE: dict[str, Any] = {}


def _load_ddi_model(model_id: str):
    import torch  # lazy import
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # lazy import

    if model_id in _MODEL_CACHE:
        return _MODEL_CACHE[model_id]
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_id)
    mdl.eval()
    _MODEL_CACHE[model_id] = (tok, mdl)
    return tok, mdl


def _infer_negative_label_id(tok, mdl) -> int:
    import torch  # lazy import

    # Heuristic: infer which label corresponds to "no interaction" by scoring
    # a few clearly non-interacting synthetic pairs and picking the most common argmax.
    neg_pairs = [
        ("water", "saline"),
        ("vitamin c", "normal diet"),
        ("acetaminophen", "saline"),
        ("aspirin", "water"),
    ]
    counts: dict[int, int] = {}
    with torch.no_grad():
        for a, b in neg_pairs:
            enc = tok(a, b, return_tensors="pt", truncation=True)
            out = mdl(**enc)
            probs = _softmax(out.logits)[0]
            pred = int(torch.argmax(probs).item())
            counts[pred] = counts.get(pred, 0) + 1
    # Default to 0 if something odd happens
    return max(counts.items(), key=lambda kv: kv[1])[0] if counts else 0


def _score_pair_with_model(tok, mdl, drug_a: str, drug_b: str, negative_label_id: int) -> DDIPairScore:
    import torch  # lazy import

    def _softmax(logits):
        return torch.nn.functional.softmax(logits, dim=-1)

    with torch.no_grad():
        enc = tok(drug_a, drug_b, return_tensors="pt", truncation=True)
        out = mdl(**enc)
        probs_t = _softmax(out.logits)[0]
        probs = {mdl.config.id2label[str(i)]: float(probs_t[i].item()) for i in range(probs_t.shape[-1])}
        # Interaction probability = 1 - p(negative_label)
        p_neg = float(probs_t[negative_label_id].item())
        p_interaction = float(max(0.0, min(1.0, 1.0 - p_neg)))
        label = mdl.config.id2label[str(int(torch.argmax(probs_t).item()))]
        return DDIPairScore(
            drug_a=drug_a,
            drug_b=drug_b,
            label=label,
            probabilities=probs,
            p_interaction=p_interaction,
            used_fallback=False,
        )


def _score_pair_fallback(drug_a: str, drug_b: str) -> DDIPairScore:
    a = drug_a.lower()
    b = drug_b.lower()
    pair = tuple(sorted([a, b]))

    rules: dict[tuple[str, str], tuple[str, float]] = {
        ("clopidogrel", "omeprazole"): ("CYP2C19_inhibition_possible", 0.75),
    }
    label, p = rules.get(pair, ("unknown", 0.10))
    return DDIPairScore(
        drug_a=drug_a,
        drug_b=drug_b,
        label=label,
        probabilities={label: p},
        p_interaction=p,
        used_fallback=True,
    )


def _extract_egfr(patient: PatientInput | None) -> float | None:
    if not patient:
        return None
    for lab in patient.labs:
        if lab.name.lower() in {"egfr", "egfr_ml_min_1_73m2", "eGFR".lower()}:
            return float(lab.value)
    return None


def score_risk_for_med_list(
    *,
    patient: PatientInput | None,
    phenotype: str | None,
    medications: list[str],
) -> tuple[RiskVector, dict[str, Any]]:
    settings = get_settings()
    meds = [m.strip() for m in medications if m and m.strip()]
    meds_lower = [m.lower() for m in meds]

    # DDI scoring
    ddi_scores: list[DDIPairScore] = []
    used_fallback = False
    model_meta: dict[str, Any] = {
        "model_name": settings.ddi_model,
        "model_version": "unknown",
        "used_fallback": False,
        "negative_label_id": None,
    }
    try:
        tok, mdl = _load_ddi_model(settings.ddi_model)
        model_meta["model_version"] = getattr(mdl.config, "transformers_version", "unknown")
        neg_id = _infer_negative_label_id(tok, mdl)
        model_meta["negative_label_id"] = neg_id
        for a, b in itertools.combinations(meds, 2):
            ddi_scores.append(_score_pair_with_model(tok, mdl, a, b, neg_id))
    except Exception as e:  # noqa: BLE001 (intentional graceful degradation)
        used_fallback = True
        model_meta["used_fallback"] = True
        model_meta["fallback_reason"] = f"{type(e).__name__}: {e}"
        for a, b in itertools.combinations(meds, 2):
            ddi_scores.append(_score_pair_fallback(a, b))

    used_fallback = used_fallback or any(s.used_fallback for s in ddi_scores)
    if used_fallback:
        model_meta["used_fallback"] = True

    ddi_component = max((s.p_interaction for s in ddi_scores), default=0.0)

    # PGx component (demo: only clopidogrel + CYP2C19)
    pgx_component = 0.0
    if "clopidogrel" in meds_lower:
        if phenotype == "poor_metabolizer":
            pgx_component = 0.85
        elif phenotype == "intermediate_metabolizer":
            pgx_component = 0.60
        elif phenotype == "normal_metabolizer":
            pgx_component = 0.20

    # Lab context (renal) component
    egfr = _extract_egfr(patient)
    renal_component = 0.0
    if egfr is not None and egfr < 30:
        renal_component = 0.35
    elif egfr is not None and egfr < 60:
        renal_component = 0.15

    # Combine components
    components = {
        "ddi": float(ddi_component),
        "pgx_clopidogrel": float(pgx_component),
        "renal_context": float(renal_component),
    }

    overall = 1.0
    for v in components.values():
        overall *= (1.0 - float(v))
    overall_risk = float(max(0.0, min(1.0, 1.0 - overall)))

    warnings: list[str] = []
    if pgx_component >= 0.6:
        warnings.append("Reduced clopidogrel activation predicted due to CYP2C19 reduced function phenotype.")
    if tuple(sorted(["clopidogrel", "omeprazole"])) == tuple(sorted([m.lower() for m in meds if m])):
        # edge case if only two meds; otherwise handled below
        pass
    if "clopidogrel" in meds_lower and "omeprazole" in meds_lower:
        warnings.append("Potential interaction concern: omeprazole may reduce clopidogrel activation (CYP2C19).")
    if renal_component > 0:
        warnings.append("Renal function may affect medication safety/dosing; review eGFR context.")

    risk = RiskVector(overall_risk=overall_risk, components=components, warnings=warnings)

    ddi_detail = [
        {
            "drug_a": s.drug_a,
            "drug_b": s.drug_b,
            "label": s.label,
            "p_interaction": s.p_interaction,
            "probabilities": s.probabilities,
            "used_fallback": s.used_fallback,
        }
        for s in ddi_scores
    ]
    detail = {"ddi_pairs": ddi_detail, "model_meta": model_meta}
    return risk, detail


def RiskOracleAgent(ledger: CaseLedger) -> CaseLedger:
    patient = ledger.patient_input
    meds = [m.name for m in patient.medications] if patient else []

    risk, detail = score_risk_for_med_list(patient=patient, phenotype=ledger.phenotype, medications=meds)
    ledger.risk = risk
    ledger.ddi_scores = detail
    return ledger

