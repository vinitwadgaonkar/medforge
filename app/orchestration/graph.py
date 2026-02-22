from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.agents.counterfactual_twin import CounterfactualTwinAgent
from app.agents.evidence_hunter import EvidenceHunterAgent
from app.agents.risk_oracle import RiskOracleAgent
from app.agents.variant_mechanism import VariantMechanismAgent
from app.ledger.schemas import EvidenceChunkOut
from app.ledger.state import CaseLedger


class GraphState(TypedDict):
    ledger: CaseLedger


def build_graph(
    *,
    retriever: Callable[[str, int, str | None], list[EvidenceChunkOut]],
    audit_append: Callable[..., None],
):
    """
    Builds the LangGraph with exactly these 4 stable nodes:
      - VariantMechanismAgent
      - EvidenceHunterAgent
      - RiskOracleAgent
      - CounterfactualTwinAgent
    """

    g: StateGraph = StateGraph(GraphState)

    def _variant(state: GraphState) -> GraphState:
        ledger = state["ledger"]
        t0 = time.perf_counter()
        before = {
            "genetics": (
                ledger.patient_input.genetics.model_dump()
                if ledger.patient_input and ledger.patient_input.genetics
                else None
            )
        }
        out = VariantMechanismAgent(ledger)
        dur_ms = int((time.perf_counter() - t0) * 1000)
        after = {"genotype": out.genotype, "phenotype": out.phenotype, "mechanism": [m.model_dump() for m in out.mechanism]}
        if out.run_id:
            audit_append(
                run_id=out.run_id,
                agent_name="VariantMechanismAgent",
                action="derive_phenotype_and_mechanism",
                inputs=before,
                outputs={**after, "duration_ms": dur_ms},
                evidence_chunk_ids=[],
                model_meta={},
            )
        return {"ledger": out}

    def _evidence(state: GraphState) -> GraphState:
        ledger = state["ledger"]
        t0 = time.perf_counter()
        before = {"queries": list(ledger.retrieval_queries)}
        out = EvidenceHunterAgent(
            ledger,
            retriever=lambda q, k: retriever(q, k, ledger.run_id),
        )
        dur_ms = int((time.perf_counter() - t0) * 1000)
        after = {"retrieval_queries": list(out.retrieval_queries), "retrieved_chunk_ids": [c.chunk_id for c in out.evidence]}
        if out.run_id:
            audit_append(
                run_id=out.run_id,
                agent_name="EvidenceHunterAgent",
                action="retrieve_guideline_evidence",
                inputs=before,
                outputs={**after, "duration_ms": dur_ms, "evidence_count": len(out.evidence)},
                evidence_chunk_ids=[c.chunk_id for c in out.evidence],
                model_meta={"embed_model": "sentence-transformers"},
            )
        return {"ledger": out}

    def _risk(state: GraphState) -> GraphState:
        ledger = state["ledger"]
        t0 = time.perf_counter()
        before = {"medications": [m.name for m in ledger.patient_input.medications] if ledger.patient_input else []}
        out = RiskOracleAgent(ledger)
        dur_ms = int((time.perf_counter() - t0) * 1000)
        after = {
            "risk": (out.risk.model_dump() if out.risk else None),
            "ddi_pairs": out.ddi_scores.get("ddi_pairs", []),
            "duration_ms": dur_ms,
        }
        model_meta = out.ddi_scores.get("model_meta", {})
        if out.run_id:
            audit_append(
                run_id=out.run_id,
                agent_name="RiskOracleAgent",
                action="score_ddi_and_risk",
                inputs=before,
                outputs=after,
                evidence_chunk_ids=[],
                model_meta=model_meta,
            )
        return {"ledger": out}

    def _cf(state: GraphState) -> GraphState:
        ledger = state["ledger"]
        t0 = time.perf_counter()
        before = {"best_counterfactual": ledger.best_counterfactual}
        out = CounterfactualTwinAgent(
            ledger,
            retriever=lambda q, k: retriever(q, k, ledger.run_id),
        )
        dur_ms = int((time.perf_counter() - t0) * 1000)
        after = {
            "best_counterfactual": out.best_counterfactual,
            "scenarios": [c.scenario_name for c in out.counterfactuals],
            "duration_ms": dur_ms,
        }
        ev_ids: list[int] = []
        for c in out.counterfactuals:
            ev_ids.extend([int(x) for x in c.rationale.get("evidence_chunk_ids", []) if isinstance(x, (int, float, str))])
        ev_ids = sorted(set(ev_ids))
        if out.run_id:
            audit_append(
                run_id=out.run_id,
                agent_name="CounterfactualTwinAgent",
                action="simulate_counterfactuals",
                inputs=before,
                outputs={"results": [c.model_dump() for c in out.counterfactuals], **after},
                evidence_chunk_ids=ev_ids,
                model_meta={},
            )
        return {"ledger": out}

    g.add_node("VariantMechanismAgent", _variant)
    g.add_node("EvidenceHunterAgent", _evidence)
    g.add_node("RiskOracleAgent", _risk)
    g.add_node("CounterfactualTwinAgent", _cf)

    g.set_entry_point("VariantMechanismAgent")
    g.add_edge("VariantMechanismAgent", "EvidenceHunterAgent")
    g.add_edge("EvidenceHunterAgent", "RiskOracleAgent")
    g.add_edge("RiskOracleAgent", "CounterfactualTwinAgent")
    g.add_edge("CounterfactualTwinAgent", END)

    return g.compile()

