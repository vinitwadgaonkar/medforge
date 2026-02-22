from __future__ import annotations

import re
from typing import Any

from app.ledger.schemas import MechanismChain, PatientInput
from app.ledger.state import CaseLedger


def _parse_genotype_from_text(genotype: str | None) -> str | None:
    if not genotype:
        return None
    g = genotype.strip().upper().replace(" ", "")
    return g


def _infer_cyp2c19_from_vcf(vcf: str | None) -> str | None:
    if not vcf:
        return None
    # Extremely simplified mock parsing:
    # - If we see ALLELE=*2 and GT 1/1 → assume *2/*2
    for line in vcf.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if "GENE=CYP2C19" in line and "ALLELE=*2" in line:
            cols = line.split("\t")
            if len(cols) >= 10:
                sample = cols[-1].strip()
                if sample in {"1/1", "1|1"}:
                    return "*2/*2"
                if sample in {"0/1", "1/0", "0|1", "1|0"}:
                    return "*1/*2"
    return None


def _phenotype_from_genotype(genotype: str | None) -> str:
    """
    Documented demo rules:
    - *2/*2 => poor_metabolizer
    - *1/*2 => intermediate_metabolizer
    - *1/*1 => normal_metabolizer
    - otherwise => unknown
    """
    if not genotype:
        return "unknown"
    g = genotype.replace("|", "/").upper()
    if g == "*2/*2":
        return "poor_metabolizer"
    if g in {"*1/*2", "*2/*1"}:
        return "intermediate_metabolizer"
    if g == "*1/*1":
        return "normal_metabolizer"
    return "unknown"


def VariantMechanismAgent(ledger: CaseLedger) -> CaseLedger:
    patient: PatientInput | None = ledger.patient_input
    genetics = patient.genetics if patient else None

    genotype = _parse_genotype_from_text(genetics.genotype if genetics else None)
    if not genotype:
        genotype = _infer_cyp2c19_from_vcf(genetics.vcf if genetics else None)

    phenotype = _phenotype_from_genotype(genotype)

    mechanism: list[MechanismChain] = []
    if phenotype in {"poor_metabolizer", "intermediate_metabolizer"}:
        mechanism.append(
            MechanismChain(
                gene="CYP2C19",
                enzyme="CYP2C19",
                drug="clopidogrel",
                effect="Reduced bioactivation to active metabolite",
                outcome="Higher risk of reduced antiplatelet effect and adverse cardiovascular events (e.g., stent thrombosis)",
            )
        )

    ledger.genotype = genotype
    ledger.phenotype = phenotype
    ledger.mechanism = mechanism
    return ledger

