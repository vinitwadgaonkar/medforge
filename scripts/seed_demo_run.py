from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx


def main() -> int:
    base_url = "http://localhost:8000"

    patient_path = Path(__file__).resolve().parents[1] / "data" / "sample_patient.json"
    payload = json.loads(patient_path.read_text(encoding="utf-8"))

    with httpx.Client(timeout=120.0) as client:
        r = client.post(f"{base_url}/v1/ingest/cpic")
        r.raise_for_status()

        r = client.post(f"{base_url}/v1/analyze", json=payload)
        r.raise_for_status()
        out = r.json()

    print(json.dumps(out, indent=2))
    run_id = out.get("run_id")
    if run_id:
        print(f"\nUI: {base_url}/ui?run_id={run_id}")
        print(f"Verify: {base_url}/v1/verify/{run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

