from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from app.ledger.schemas import (
    FHIRBundle,
    FHIRCodeableConcept,
    FHIRDetectedIssue,
    FHIREntry,
    FHIRMedicationRequest,
    FHIRMedicationStatement,
    FHIRObservation,
    FHIRPatient,
    FHIRQuantity,
    FHIRReference,
    FHIRRiskAssessment,
)
from app.ledger.state import CaseLedger


def build_fhir_bundle(*, ledger: CaseLedger) -> dict[str, Any]:
    run_id = ledger.run_id or str(uuid.uuid4())
    patient_id = ledger.patient_id or str(uuid.uuid4())

    sex = None
    age = None
    if ledger.patient_input:
        sex = ledger.patient_input.demographics.get("sex") or ledger.patient_input.demographics.get("gender")
        age = ledger.patient_input.demographics.get("age")

    patient = FHIRPatient(
        id=patient_id,
        gender=str(sex).lower() if sex else None,
        extension={"age": age, "genotype": ledger.genotype, "phenotype": ledger.phenotype},
    )

    entries: list[FHIREntry] = [FHIREntry(resource=patient.model_dump())]

    # Observations (labs)
    if ledger.patient_input:
        for idx, lab in enumerate(ledger.patient_input.labs, start=1):
            obs = FHIRObservation(
                id=f"lab-{idx}",
                code=FHIRCodeableConcept(text=lab.name),
                subject=FHIRReference(reference=f"Patient/{patient_id}"),
                valueQuantity=FHIRQuantity(value=float(lab.value), unit=lab.unit),
            )
            entries.append(FHIREntry(resource=obs.model_dump()))

    # Current meds
    if ledger.patient_input:
        for idx, med in enumerate(ledger.patient_input.medications, start=1):
            dosage = " ".join([x for x in [med.dose, med.route, med.frequency] if x])
            ms = FHIRMedicationStatement(
                id=f"medstmt-{idx}",
                medicationCodeableConcept=FHIRCodeableConcept(text=med.name),
                subject=FHIRReference(reference=f"Patient/{patient_id}"),
                dosageText=dosage or None,
            )
            entries.append(FHIREntry(resource=ms.model_dump()))

    # Detected issues (PGx + DDI)
    issues: list[FHIRDetectedIssue] = []
    if ledger.phenotype in {"poor_metabolizer", "intermediate_metabolizer"}:
        issues.append(
            FHIRDetectedIssue(
                id="issue-pgx-1",
                severity="high" if ledger.phenotype == "poor_metabolizer" else "moderate",
                code=FHIRCodeableConcept(text="PGx: CYP2C19 reduced function may reduce clopidogrel effectiveness"),
                patient=FHIRReference(reference=f"Patient/{patient_id}"),
                extension={"citations": [e.chunk_id for e in ledger.evidence[:3]]},
            )
        )
    if ledger.patient_input:
        meds = [m.name.lower() for m in ledger.patient_input.medications]
        if "clopidogrel" in meds and "omeprazole" in meds:
            issues.append(
                FHIRDetectedIssue(
                    id="issue-ddi-1",
                    severity="moderate",
                    code=FHIRCodeableConcept(text="DDI: clopidogrel + omeprazole interaction concern"),
                    patient=FHIRReference(reference=f"Patient/{patient_id}"),
                    extension={"citations": [e.chunk_id for e in ledger.evidence[:3]]},
                )
            )
    for iss in issues:
        entries.append(FHIREntry(resource=iss.model_dump()))

    # RiskAssessment
    risk_value = float(ledger.risk.overall_risk) if ledger.risk else 0.0
    ra = FHIRRiskAssessment(
        id="risk-1",
        subject=FHIRReference(reference=f"Patient/{patient_id}"),
        prediction={"probabilityDecimal": risk_value, "components": (ledger.risk.components if ledger.risk else {})},
        basis=[FHIRReference(reference=f"DetectedIssue/{iss.id}") for iss in issues],
        extension={"run_id": run_id, "warnings": (ledger.risk.warnings if ledger.risk else [])},
    )
    entries.append(FHIREntry(resource=ra.model_dump()))

    # MedicationRequest (proposal from best counterfactual)
    if ledger.best_counterfactual:
        if ledger.best_counterfactual == "switch_clopidogrel_to_ticagrelor":
            rec_med = "ticagrelor"
            reason = "Avoid CYP2C19-dependent activation limitations"
        elif ledger.best_counterfactual == "switch_clopidogrel_to_prasugrel":
            rec_med = "prasugrel"
            reason = "Alternative P2Y12 inhibitor for reduced CYP2C19 activation"
        elif ledger.best_counterfactual == "switch_omeprazole_to_pantoprazole":
            rec_med = "pantoprazole"
            reason = "Reduce potential CYP2C19-related interaction concern"
        else:
            rec_med = ledger.best_counterfactual
            reason = "Counterfactual strategy selected"

        mr = FHIRMedicationRequest(
            id="medreq-1",
            medicationCodeableConcept=FHIRCodeableConcept(text=rec_med),
            subject=FHIRReference(reference=f"Patient/{patient_id}"),
            reasonCode=[FHIRCodeableConcept(text=reason)],
            note="Generated by MedForge demo. Review clinician context before acting.",
            extension={"citations": [e.chunk_id for e in ledger.evidence[:3]]},
        )
        entries.append(FHIREntry(resource=mr.model_dump()))

    bundle = FHIRBundle(timestamp=datetime.now(timezone.utc), entry=entries)
    # Validate via pydantic model, but persist dict
    return bundle.model_dump()

