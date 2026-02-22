from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class LabInput(BaseModel):
    name: str
    value: float
    unit: str | None = None


class MedicationInput(BaseModel):
    name: str
    dose: str | None = None
    route: str | None = None
    frequency: str | None = None


class GeneticsInput(BaseModel):
    gene: str | None = None
    genotype: str | None = None
    vcf: str | None = None


class PatientInput(BaseModel):
    demographics: dict[str, Any]
    symptoms: list[str] = Field(default_factory=list)
    labs: list[LabInput] = Field(default_factory=list)
    medications: list[MedicationInput] = Field(default_factory=list)
    genetics: GeneticsInput | None = None


class MechanismChain(BaseModel):
    gene: str
    enzyme: str
    drug: str
    effect: str
    outcome: str


class EvidenceChunkOut(BaseModel):
    source: str
    page: int
    chunk_id: int
    text: str


class RiskVector(BaseModel):
    overall_risk: float = Field(ge=0.0, le=1.0)
    components: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class CounterfactualResult(BaseModel):
    scenario_name: str
    change: dict[str, Any]
    risk_before: RiskVector
    risk_after: RiskVector
    delta: dict[str, Any]
    rationale: dict[str, Any]


class Claim(BaseModel):
    statement: str
    citations: list[int] = Field(default_factory=list)


class ReportJSON(BaseModel):
    run_id: str
    generated_at: datetime
    patient_summary: dict[str, Any]
    top_risks: list[dict[str, Any]]
    mechanism: list[MechanismChain]
    claims: list[Claim]
    counterfactuals: list[CounterfactualResult]
    evidence: list[EvidenceChunkOut]


class ConfidenceJSON(BaseModel):
    overall: float = Field(ge=0.0, le=1.0)
    signals: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class FHIRIdentifier(BaseModel):
    system: str | None = None
    value: str | None = None


class FHIRCodeableConcept(BaseModel):
    text: str


class FHIRQuantity(BaseModel):
    value: float
    unit: str | None = None


class FHIRReference(BaseModel):
    reference: str


class FHIRPatient(BaseModel):
    resourceType: Literal["Patient"] = "Patient"
    id: str
    gender: str | None = None
    identifier: list[FHIRIdentifier] = Field(default_factory=list)
    extension: dict[str, Any] = Field(default_factory=dict)


class FHIRObservation(BaseModel):
    resourceType: Literal["Observation"] = "Observation"
    id: str
    status: Literal["final"] = "final"
    code: FHIRCodeableConcept
    subject: FHIRReference
    valueQuantity: FHIRQuantity


class FHIRMedicationStatement(BaseModel):
    resourceType: Literal["MedicationStatement"] = "MedicationStatement"
    id: str
    status: Literal["active"] = "active"
    medicationCodeableConcept: FHIRCodeableConcept
    subject: FHIRReference
    dosageText: str | None = None


class FHIRDetectedIssue(BaseModel):
    resourceType: Literal["DetectedIssue"] = "DetectedIssue"
    id: str
    status: Literal["final"] = "final"
    severity: Literal["high", "moderate", "low"] = "moderate"
    code: FHIRCodeableConcept
    patient: FHIRReference
    detail: str | None = None
    extension: dict[str, Any] = Field(default_factory=dict)


class FHIRRiskAssessment(BaseModel):
    resourceType: Literal["RiskAssessment"] = "RiskAssessment"
    id: str
    status: Literal["final"] = "final"
    subject: FHIRReference
    prediction: dict[str, Any]
    basis: list[FHIRReference] = Field(default_factory=list)
    extension: dict[str, Any] = Field(default_factory=dict)


class FHIRMedicationRequest(BaseModel):
    resourceType: Literal["MedicationRequest"] = "MedicationRequest"
    id: str
    status: Literal["active"] = "active"
    intent: Literal["proposal"] = "proposal"
    medicationCodeableConcept: FHIRCodeableConcept
    subject: FHIRReference
    reasonCode: list[FHIRCodeableConcept] = Field(default_factory=list)
    note: str | None = None
    extension: dict[str, Any] = Field(default_factory=dict)


class FHIREntry(BaseModel):
    resource: dict[str, Any]


class FHIRBundle(BaseModel):
    resourceType: Literal["Bundle"] = "Bundle"
    type: Literal["collection"] = "collection"
    timestamp: datetime
    entry: list[FHIREntry]

