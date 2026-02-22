from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def compute_event_hash(prev_hash: str, event_payload: dict[str, Any]) -> str:
    return sha256_hex(prev_hash + canonical_json(event_payload))


def append_audit_event(
    db: Session,
    *,
    run_id: str | uuid.UUID,
    agent_name: str,
    action: str,
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    evidence_chunk_ids: list[int] | None = None,
    model_meta: dict[str, Any] | None = None,
    timestamp: datetime | None = None,
) -> AuditEvent:
    from app.db.models import AuditEvent

    evidence_chunk_ids = evidence_chunk_ids or []
    model_meta = model_meta or {}
    ts = timestamp or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    ts = ts.astimezone(timezone.utc)

    run_uuid = uuid.UUID(str(run_id))

    last = db.execute(
        select(AuditEvent).where(AuditEvent.run_id == run_uuid).order_by(AuditEvent.seq.desc()).limit(1)
    ).scalar_one_or_none()

    prev_hash = last.event_hash if last else "0" * 64
    seq = (last.seq + 1) if last else 1

    payload = {
        "run_id": str(run_uuid),
        "seq": seq,
        "agent_name": agent_name,
        "action": action,
        "inputs": inputs,
        "outputs": outputs,
        "evidence_chunk_ids": evidence_chunk_ids,
        "model_meta": model_meta,
        "timestamp": ts.isoformat(),
    }
    event_hash = compute_event_hash(prev_hash, payload)

    row = AuditEvent(
        run_id=run_uuid,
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
    db.add(row)
    db.flush()
    return row


def verify_audit_chain(db: Session, *, run_id: str | uuid.UUID) -> dict[str, Any]:
    from app.db.models import AuditEvent

    run_uuid = uuid.UUID(str(run_id))
    events = (
        db.execute(select(AuditEvent).where(AuditEvent.run_id == run_uuid).order_by(AuditEvent.seq.asc()))
        .scalars()
        .all()
    )
    prev_hash = "0" * 64
    for ev in events:
        ts = getattr(ev, "timestamp", None)
        if ts is None:
            ts_str = None
        else:
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            ts_str = ts.astimezone(timezone.utc).isoformat()

        payload = {
            "run_id": str(ev.run_id),
            "seq": ev.seq,
            "agent_name": ev.agent_name,
            "action": ev.action,
            "inputs": ev.inputs_json,
            "outputs": ev.outputs_json,
            "evidence_chunk_ids": ev.evidence_chunk_ids_json,
            "model_meta": ev.model_meta_json,
            "timestamp": ts_str,
        }
        expected = compute_event_hash(prev_hash, payload)
        if ev.prev_hash != prev_hash or ev.event_hash != expected:
            return {
                "ok": False,
                "failed_seq": ev.seq,
                "expected_prev_hash": prev_hash,
                "actual_prev_hash": ev.prev_hash,
                "expected_event_hash": expected,
                "actual_event_hash": ev.event_hash,
            }
        prev_hash = ev.event_hash
    return {"ok": True, "events": len(events), "tail_hash": prev_hash}

