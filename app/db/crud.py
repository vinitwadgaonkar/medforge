from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Counterfactual, ModelScore, Output, Patient, Run


def _json_safe(x: Any) -> Any:
    if isinstance(x, datetime):
        return x.isoformat()
    if isinstance(x, date):
        return x.isoformat()
    if isinstance(x, uuid.UUID):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def get_run(db: Session, *, run_id: uuid.UUID) -> Run | None:
    return db.execute(select(Run).where(Run.id == run_id)).scalar_one_or_none()


def create_patient(db: Session, *, demographics_json: dict[str, Any]) -> Patient:
    p = Patient(demographics_json=demographics_json)
    db.add(p)
    db.flush()
    return p


def create_run(db: Session, *, patient_id: uuid.UUID, input_json: dict[str, Any]) -> Run:
    r = Run(patient_id=patient_id, input_json=input_json, status="running")
    db.add(r)
    db.flush()
    return r


def complete_run(db: Session, *, run_id: uuid.UUID, status: str) -> None:
    r = db.execute(select(Run).where(Run.id == run_id)).scalar_one()
    r.status = status
    r.completed_at = datetime.now(timezone.utc)
    db.add(r)


def upsert_output(
    db: Session,
    *,
    run_id: uuid.UUID,
    report_json: dict[str, Any],
    fhir_bundle_json: dict[str, Any],
    confidence_json: dict[str, Any],
) -> Output:
    report_json = _json_safe(report_json)
    fhir_bundle_json = _json_safe(fhir_bundle_json)
    confidence_json = _json_safe(confidence_json)

    existing = db.execute(select(Output).where(Output.run_id == run_id)).scalar_one_or_none()
    if existing:
        existing.report_json = report_json
        existing.fhir_bundle_json = fhir_bundle_json
        existing.confidence_json = confidence_json
        db.add(existing)
        db.flush()
        return existing
    row = Output(
        run_id=run_id,
        report_json=report_json,
        fhir_bundle_json=fhir_bundle_json,
        confidence_json=confidence_json,
    )
    db.add(row)
    db.flush()
    return row


def add_model_score(
    db: Session,
    *,
    run_id: uuid.UUID,
    model_name: str,
    model_version: str,
    scores_json: dict[str, Any],
) -> ModelScore:
    row = ModelScore(
        run_id=run_id,
        model_name=model_name,
        model_version=model_version,
        scores_json=_json_safe(scores_json),
    )
    db.add(row)
    db.flush()
    return row


def replace_counterfactuals(db: Session, *, run_id: uuid.UUID, rows: list[dict[str, Any]]) -> None:
    # compact demo approach: delete+insert is acceptable for a run-scoped table
    db.query(Counterfactual).filter(Counterfactual.run_id == run_id).delete()  # type: ignore[attr-defined]
    for r in rows:
        db.add(
            Counterfactual(
                run_id=run_id,
                scenario_name=r["scenario_name"],
                change_json=_json_safe(r["change"]),
                risk_before_json=_json_safe(r["risk_before"]),
                risk_after_json=_json_safe(r["risk_after"]),
                delta_json=_json_safe(r["delta"]),
                rationale_json=_json_safe(r["rationale"]),
            )
        )

