from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.ledger.audit import compute_event_hash


@dataclass
class MemoryAuditEvent:
    seq: int
    agent_name: str
    action: str
    inputs_json: dict[str, Any]
    outputs_json: dict[str, Any]
    evidence_chunk_ids_json: list[int]
    model_meta_json: dict[str, Any]
    timestamp: str
    prev_hash: str
    event_hash: str


@dataclass
class MemoryRun:
    run_id: str
    patient_id: str
    input_json: dict[str, Any]
    status: str = "running"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: str | None = None
    output: dict[str, Any] | None = None
    counterfactuals: list[dict[str, Any]] = field(default_factory=list)
    audit: list[MemoryAuditEvent] = field(default_factory=list)


@dataclass
class MemoryEvidenceChunk:
    chunk_id: int
    source: str
    uri: str
    page: int
    text: str
    embedding: list[float]


@dataclass
class MemoryStore:
    runs: dict[str, MemoryRun] = field(default_factory=dict)
    patients: dict[str, dict[str, Any]] = field(default_factory=dict)
    evidence_docs: dict[int, dict[str, Any]] = field(default_factory=dict)
    evidence_chunks: dict[int, MemoryEvidenceChunk] = field(default_factory=dict)
    _next_doc_id: int = 1
    _next_chunk_id: int = 1

    def create_patient(self, demographics_json: dict[str, Any]) -> str:
        pid = str(uuid.uuid4())
        self.patients[pid] = {"id": pid, "demographics_json": demographics_json, "created_at": datetime.now(timezone.utc).isoformat()}
        return pid

    def create_run(self, patient_id: str, input_json: dict[str, Any]) -> str:
        rid = str(uuid.uuid4())
        self.runs[rid] = MemoryRun(run_id=rid, patient_id=patient_id, input_json=input_json)
        return rid

    def complete_run(self, run_id: str, status: str) -> None:
        r = self.runs[run_id]
        r.status = status
        r.completed_at = datetime.now(timezone.utc).isoformat()

    def set_output(self, run_id: str, *, report_json: dict[str, Any], fhir_bundle_json: dict[str, Any], confidence_json: dict[str, Any]) -> None:
        r = self.runs[run_id]
        r.output = {
            "report_json": report_json,
            "fhir_bundle_json": fhir_bundle_json,
            "confidence_json": confidence_json,
        }

    def set_counterfactuals(self, run_id: str, counterfactuals: list[dict[str, Any]]) -> None:
        self.runs[run_id].counterfactuals = counterfactuals

    def append_audit(
        self,
        *,
        run_id: str,
        agent_name: str,
        action: str,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        evidence_chunk_ids: list[int] | None = None,
        model_meta: dict[str, Any] | None = None,
    ) -> None:
        r = self.runs[run_id]
        evidence_chunk_ids = evidence_chunk_ids or []
        model_meta = model_meta or {}
        prev_hash = r.audit[-1].event_hash if r.audit else "0" * 64
        seq = (r.audit[-1].seq + 1) if r.audit else 1
        ts = datetime.now(timezone.utc).isoformat()
        payload = {
            "run_id": run_id,
            "seq": seq,
            "agent_name": agent_name,
            "action": action,
            "inputs": inputs,
            "outputs": outputs,
            "evidence_chunk_ids": evidence_chunk_ids,
            "model_meta": model_meta,
            "timestamp": ts,
        }
        event_hash = compute_event_hash(prev_hash, payload)
        r.audit.append(
            MemoryAuditEvent(
                seq=seq,
                agent_name=agent_name,
                action=action,
                inputs_json=inputs,
                outputs_json=outputs,
                evidence_chunk_ids_json=evidence_chunk_ids,
                model_meta_json=model_meta,
                timestamp=ts,
                prev_hash=prev_hash,
                event_hash=event_hash,
            )
        )

    def verify_audit(self, run_id: str) -> dict[str, Any]:
        r = self.runs.get(run_id)
        if not r:
            return {"ok": False, "error": "run_not_found"}
        prev_hash = "0" * 64
        for ev in r.audit:
            payload = {
                "run_id": run_id,
                "seq": ev.seq,
                "agent_name": ev.agent_name,
                "action": ev.action,
                "inputs": ev.inputs_json,
                "outputs": ev.outputs_json,
                "evidence_chunk_ids": ev.evidence_chunk_ids_json,
                "model_meta": ev.model_meta_json,
                "timestamp": ev.timestamp,
            }
            expected = compute_event_hash(prev_hash, payload)
            if ev.prev_hash != prev_hash or ev.event_hash != expected:
                return {"ok": False, "failed_seq": ev.seq}
            prev_hash = ev.event_hash
        return {"ok": True, "events": len(r.audit), "tail_hash": prev_hash}

    def add_evidence_doc(self, *, source: str, title: str, uri: str) -> int:
        doc_id = self._next_doc_id
        self._next_doc_id += 1
        self.evidence_docs[doc_id] = {
            "id": doc_id,
            "source": source,
            "title": title,
            "uri": uri,
            "ingested_at": datetime.now(timezone.utc).isoformat(),
        }
        return doc_id

    def add_evidence_chunk(self, *, source: str, uri: str, page: int, text: str, embedding: list[float]) -> int:
        cid = self._next_chunk_id
        self._next_chunk_id += 1
        self.evidence_chunks[cid] = MemoryEvidenceChunk(
            chunk_id=cid, source=source, uri=uri, page=page, text=text, embedding=embedding
        )
        return cid

