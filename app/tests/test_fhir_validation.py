from __future__ import annotations

from app.ledger.schemas import FHIRBundle, GeneticsInput, MedicationInput, PatientInput
from app.ledger.state import CaseLedger
from app.services.fhir import build_fhir_bundle


def test_fhir_bundle_validates() -> None:
    ledger = CaseLedger(
        run_id="00000000-0000-0000-0000-000000000000",
        patient_id="11111111-1111-1111-1111-111111111111",
        patient_input=PatientInput(
            demographics={"age": 58, "sex": "M"},
            symptoms=["post-PCI with stent"],
            labs=[],
            medications=[MedicationInput(name="clopidogrel", dose="75 mg", route="PO", frequency="daily")],
            genetics=GeneticsInput(gene="CYP2C19", genotype="*2/*2"),
        ),
        phenotype="poor_metabolizer",
        genotype="*2/*2",
    )
    bundle_dict = build_fhir_bundle(ledger=ledger)
    bundle = FHIRBundle.model_validate(bundle_dict)
    assert bundle.resourceType == "Bundle"
    assert len(bundle.entry) >= 2

