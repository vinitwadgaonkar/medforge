from __future__ import annotations

from app.agents.variant_mechanism import VariantMechanismAgent
from app.ledger.schemas import GeneticsInput, PatientInput
from app.ledger.state import CaseLedger


def test_vcf_parsing_cyp2c19_star2_star2_poor_metabolizer() -> None:
    vcf = (
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tsample\n"
        "10\t94781859\trs4244285\tG\tA\t.\tPASS\tGENE=CYP2C19;ALLELE=*2\tGT\t1/1\n"
    )
    ledger = CaseLedger(
        patient_input=PatientInput(
            demographics={"age": 58, "sex": "M"},
            symptoms=[],
            labs=[],
            medications=[],
            genetics=GeneticsInput(gene="CYP2C19", genotype=None, vcf=vcf),
        )
    )
    out = VariantMechanismAgent(ledger)
    assert out.genotype == "*2/*2"
    assert out.phenotype == "poor_metabolizer"
