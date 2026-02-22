from __future__ import annotations

from app.ledger.audit import compute_event_hash


def test_audit_hash_chain_detects_tamper() -> None:
    prev = "0" * 64

    ev1 = {
        "run_id": "00000000-0000-0000-0000-000000000000",
        "seq": 1,
        "agent_name": "A",
        "action": "step",
        "inputs": {"x": 1},
        "outputs": {"y": 2},
        "evidence_chunk_ids": [1, 2],
        "model_meta": {"m": "v"},
        "timestamp": "2026-02-22T00:00:00+00:00",
    }
    h1 = compute_event_hash(prev, ev1)

    ev2 = {
        "run_id": "00000000-0000-0000-0000-000000000000",
        "seq": 2,
        "agent_name": "B",
        "action": "step",
        "inputs": {"a": 1},
        "outputs": {"b": 2},
        "evidence_chunk_ids": [],
        "model_meta": {},
        "timestamp": "2026-02-22T00:00:01+00:00",
    }
    h2 = compute_event_hash(h1, ev2)

    # Tamper: change a field in ev2 should change chain hash
    ev2_tampered = dict(ev2)
    ev2_tampered["outputs"] = {"b": 999}
    h2_tampered = compute_event_hash(h1, ev2_tampered)

    assert h2 != h2_tampered
