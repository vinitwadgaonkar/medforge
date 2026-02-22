from __future__ import annotations

import uuid
from pathlib import Path
import asyncio
import json
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.ledger.schemas import PatientInput
from app.ledger.state import CaseLedger
from app.orchestration.graph import build_graph
from app.services.confidence import compute_confidence
from app.services.fhir import build_fhir_bundle
from app.services.ingestion import ingest_cpic_pdf_memory, retrieve_evidence_memory
from app.services.memory_store import MemoryStore
from app.services.reporting import build_report
from app.services.chat import answer_case_question


def create_app() -> FastAPI:
    settings = get_settings()
    if settings.storage_mode == "db" and not settings.database_url:
        # Auto-fallback when Docker/Postgres isn't available.
        settings.storage_mode = "memory"
    app = FastAPI(title=settings.app_title)

    @app.get("/healthz")
    def healthz() -> dict:
        return {
            "ok": True,
            "service": "medforge",
            "mode": settings.storage_mode,
            "llm_enabled": bool(settings.openai_api_key),
            "llm_model_default": settings.openai_model,
        }

    if settings.storage_mode == "memory":
        store = MemoryStore()

        def retriever(query: str, top_k: int, run_id: str | None):
            return retrieve_evidence_memory(store, run_id=run_id, query=query, top_k=top_k)

        def audit_append(**kwargs):
            store.append_audit(**kwargs)

        def _run_analysis_for_existing(*, payload: PatientInput, patient_id: str, run_id: str) -> None:
            ledger = CaseLedger(run_id=run_id, patient_id=patient_id, patient_input=payload)
            graph = build_graph(retriever=retriever, audit_append=audit_append)
            try:
                result = graph.invoke({"ledger": ledger})
                ledger = result["ledger"]
            except Exception as e:  # noqa: BLE001
                store.append_audit(
                    run_id=run_id,
                    agent_name="System",
                    action="analysis_failed",
                    inputs={},
                    outputs={"error": f"{type(e).__name__}: {e}"},
                    evidence_chunk_ids=[],
                    model_meta={"storage_mode": "memory"},
                )
                store.complete_run(run_id, status="failed")
                return

            report_json = build_report(ledger=ledger)
            fhir_bundle_json = build_fhir_bundle(ledger=ledger)
            confidence_json = compute_confidence(ledger=ledger, report_json=report_json)

            store.set_counterfactuals(
                run_id,
                counterfactuals=[
                    {
                        "scenario_name": cf.scenario_name,
                        "change_json": cf.change,
                        "risk_before_json": cf.risk_before.model_dump(),
                        "risk_after_json": cf.risk_after.model_dump(),
                        "delta_json": cf.delta,
                        "rationale_json": cf.rationale,
                    }
                    for cf in ledger.counterfactuals
                ],
            )
            store.set_output(run_id, report_json=report_json, fhir_bundle_json=fhir_bundle_json, confidence_json=confidence_json)

            store.append_audit(
                run_id=run_id,
                agent_name="Composer",
                action="compose_artifacts",
                inputs={"evidence_chunk_ids": [e.chunk_id for e in ledger.evidence], "best_counterfactual": ledger.best_counterfactual},
                outputs={
                    "report_keys": list(report_json.keys()),
                    "fhir_entry_count": len(fhir_bundle_json.get("entry", [])),
                    "confidence": confidence_json,
                },
                evidence_chunk_ids=[e.chunk_id for e in ledger.evidence],
                model_meta={"openai_used": bool(settings.openai_api_key), "storage_mode": "memory"},
            )

            store.complete_run(run_id, status="completed")

        def _start_analysis_thread(*, payload: PatientInput, patient_id: str, run_id: str) -> None:
            def _worker():
                _run_analysis_for_existing(payload=payload, patient_id=patient_id, run_id=run_id)

            t = threading.Thread(target=_worker, daemon=True)
            t.start()

        @app.post("/v1/ingest/cpic")
        def ingest_cpic() -> dict:
            return ingest_cpic_pdf_memory(store)

        @app.post("/v1/demo")
        def demo() -> dict:
            # Run a full demo without the user needing to craft payloads.
            # In memory mode this is safe and fast.
            sample_path = Path(__file__).resolve().parents[1] / "data" / "sample_patient.json"
            if not sample_path.exists():
                raise HTTPException(status_code=500, detail="missing_sample_patient_json")
            payload = PatientInput.model_validate_json(sample_path.read_text(encoding="utf-8"))
            # Ensure evidence exists (idempotent)
            ingest_cpic_pdf_memory(store)
            res = analyze(payload)  # type: ignore[misc]
            return {"ok": True, **res}

        @app.post("/v1/demo_async")
        def demo_async() -> dict:
            sample_path = Path(__file__).resolve().parents[1] / "data" / "sample_patient.json"
            if not sample_path.exists():
                raise HTTPException(status_code=500, detail="missing_sample_patient_json")
            payload = PatientInput.model_validate_json(sample_path.read_text(encoding="utf-8"))
            ingest_cpic_pdf_memory(store)

            patient_id = store.create_patient(demographics_json=payload.demographics)
            run_id = store.create_run(patient_id=patient_id, input_json=payload.model_dump())
            _start_analysis_thread(payload=payload, patient_id=patient_id, run_id=run_id)
            return {
                "ok": True,
                "run_id": run_id,
                "links": {
                    "status": f"/v1/runs/{run_id}/status",
                    "audit": f"/v1/runs/{run_id}/audit",
                    "events": f"/v1/runs/{run_id}/events-sse",
                    "ui": f"/ui?run_id={run_id}",
                    "ui_pharm": f"/ui-pharm?run_id={run_id}",
                    "ui_clinician": f"/ui-clinician?run_id={run_id}",
                },
            }

        @app.post("/v1/analyze")
        def analyze(payload: PatientInput) -> dict:
            patient_id = store.create_patient(demographics_json=payload.demographics)
            run_id = store.create_run(patient_id=patient_id, input_json=payload.model_dump())
            _run_analysis_for_existing(payload=payload, patient_id=patient_id, run_id=run_id)
            if store.runs[run_id].status != "completed" or not store.runs[run_id].output:
                raise HTTPException(status_code=500, detail="analysis_failed")

            return {
                "run_id": run_id,
                "summary": {
                    "phenotype": store.runs[run_id].output["report_json"]["patient_summary"].get("phenotype"),
                    "overall_risk": (
                        (store.runs[run_id].output["report_json"].get("top_risks") or [{}])[0].get("overall_risk")
                        if store.runs[run_id].output
                        else None
                    ),
                    "best_counterfactual": store.runs[run_id].output["report_json"].get("best_counterfactual"),
                },
                "links": {
                    "run": f"/v1/runs/{run_id}",
                    "audit": f"/v1/runs/{run_id}/audit",
                    "verify": f"/v1/verify/{run_id}",
                    "ui": f"/ui?run_id={run_id}",
                    "ui_pharm": f"/ui-pharm?run_id={run_id}",
                    "ui_clinician": f"/ui-clinician?run_id={run_id}",
                },
            }

        @app.post("/v1/analyze_async")
        def analyze_async(payload: PatientInput) -> dict:
            patient_id = store.create_patient(demographics_json=payload.demographics)
            run_id = store.create_run(patient_id=patient_id, input_json=payload.model_dump())
            _start_analysis_thread(payload=payload, patient_id=patient_id, run_id=run_id)
            return {
                "ok": True,
                "run_id": run_id,
                "links": {
                    "status": f"/v1/runs/{run_id}/status",
                    "ui": f"/ui?run_id={run_id}",
                    "ui_pharm": f"/ui-pharm?run_id={run_id}",
                    "ui_clinician": f"/ui-clinician?run_id={run_id}",
                },
            }

        @app.get("/v1/runs/{run_id}")
        def get_run(run_id: str) -> dict:
            r = store.runs.get(run_id)
            if not r or not r.output:
                raise HTTPException(status_code=404, detail="run_not_found")
            return {
                "run_id": run_id,
                **r.output,
                "counterfactuals": r.counterfactuals,
            }

        @app.get("/v1/runs/{run_id}/status")
        def get_status(run_id: str) -> dict:
            r = store.runs.get(run_id)
            if not r:
                raise HTTPException(status_code=404, detail="run_not_found")
            return {
                "run_id": run_id,
                "status": r.status,
                "created_at": r.created_at,
                "completed_at": r.completed_at,
                "audit_events": len(r.audit),
                "has_output": bool(r.output),
            }

        @app.get("/v1/runs/{run_id}/audit")
        def get_audit(run_id: str) -> dict:
            r = store.runs.get(run_id)
            if not r:
                raise HTTPException(status_code=404, detail="run_not_found")
            return {
                "run_id": run_id,
                "events": [
                    {
                        "seq": e.seq,
                        "agent_name": e.agent_name,
                        "action": e.action,
                        "inputs_json": e.inputs_json,
                        "outputs_json": e.outputs_json,
                        "evidence_chunk_ids_json": e.evidence_chunk_ids_json,
                        "model_meta_json": e.model_meta_json,
                        "timestamp": e.timestamp,
                        "prev_hash": e.prev_hash,
                        "event_hash": e.event_hash,
                    }
                    for e in r.audit
                ],
            }

        @app.get("/v1/runs/{run_id}/trust-bundle")
        def trust_bundle(run_id: str) -> dict:
            r = store.runs.get(run_id)
            if not r or not r.output:
                raise HTTPException(status_code=404, detail="run_not_found")
            return {
                "run_id": run_id,
                "status": r.status,
                "input_json": r.input_json,
                "artifacts": r.output,
                "counterfactuals": r.counterfactuals,
                "audit": {"events": [e.__dict__ for e in r.audit]},
                "verify": store.verify_audit(run_id),
                "evidence_manifest": {
                    "docs": list(store.evidence_docs.values()),
                    "chunks_used": sorted(
                        set(
                            cid
                            for e in r.audit
                            for cid in (e.evidence_chunk_ids_json or [])
                        )
                    ),
                },
            }

        @app.post("/v1/runs/{run_id}/chat")
        def chat(run_id: str, payload: dict) -> dict:
            r = store.runs.get(run_id)
            if not r or not r.output:
                raise HTTPException(status_code=404, detail="run_not_found")
            msg = str(payload.get("message", "")).strip()
            # Allow per-request OpenAI key/model override (UI can send it; we do not persist it).
            req_key = str(payload.get("openai_api_key") or "").strip() or None
            req_model = str(payload.get("openai_model") or "").strip() or None
            req_base = str(payload.get("openai_base_url") or "").strip() or None
            api_key = req_key or settings.openai_api_key
            model = req_model or settings.openai_model
            base_url = req_base or settings.openai_base_url
            merged = {
                "run_id": run_id,
                **r.output,
                "counterfactuals": r.counterfactuals,
                "_openai": {
                    "enabled": bool(api_key),
                    "api_key": api_key,
                    "model": model,
                    "base_url": base_url,
                },
            }
            ans = answer_case_question(run_payload=merged, message=msg)
            return {
                "ok": True,
                "answer": ans.answer,
                "citations": ans.citations,
                "suggested_prompts": ans.suggested_prompts,
                "meta": ans.meta or {},
            }

        @app.get("/v1/runs/{run_id}/events-sse")
        async def events_sse(run_id: str):
            r = store.runs.get(run_id)
            if not r:
                raise HTTPException(status_code=404, detail="run_not_found")

            async def gen():
                last = 0
                last_status: str | None = None
                # Stream for up to ~2 minutes (UI can reconnect).
                for _ in range(240):
                    r2 = store.runs.get(run_id)
                    if not r2:
                        break
                    if last_status != r2.status:
                        last_status = r2.status
                        yield f"event:status\ndata:{json.dumps({'run_id': run_id, 'status': r2.status}, ensure_ascii=False)}\n\n"
                    events = [e for e in r2.audit if e.seq > last]
                    for e in events:
                        last = max(last, e.seq)
                        yield f"event:audit\ndata:{json.dumps(e.__dict__, ensure_ascii=False)}\n\n"
                    if not events:
                        yield "event:ping\ndata:{}\n\n"
                    await asyncio.sleep(0.5)
                yield "event:done\ndata:{}\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        @app.get("/v1/verify/{run_id}")
        def verify(run_id: str) -> dict:
            return store.verify_audit(run_id)

    else:
        # DB mode (Postgres+pgvector). Imports are inside this branch so local runs can work without docker.
        from fastapi import Depends
        from sqlalchemy import select
        from sqlalchemy.orm import Session

        from app.db import crud
        from app.db.models import AuditEvent, Counterfactual, Output
        from app.db.session import get_db
        from app.ledger.audit import append_audit_event, verify_audit_chain
        from app.services.ingestion import ingest_cpic_pdf, retrieve_evidence

        @app.post("/v1/ingest/cpic")
        def ingest_cpic(db: Session = Depends(get_db)) -> dict:
            res = ingest_cpic_pdf(db)
            return {"ok": True, "doc_id": res.doc_id, "chunks_added": res.chunks_added, "chunks_total": res.chunks_total}

        @app.post("/v1/analyze")
        def analyze(payload: PatientInput, db: Session = Depends(get_db)) -> dict:
            patient = crud.create_patient(db, demographics_json=payload.demographics)
            run = crud.create_run(db, patient_id=patient.id, input_json=payload.model_dump())
            db.commit()

            def _retriever(q: str, k: int, rid: str | None):
                return retrieve_evidence(db, run_id=rid, query=q, top_k=k)

            def _audit_append(**kwargs):
                append_audit_event(db, **kwargs)
                db.commit()

            ledger = CaseLedger(run_id=str(run.id), patient_id=str(patient.id), patient_input=payload)
            graph = build_graph(retriever=_retriever, audit_append=_audit_append)
            try:
                result = graph.invoke({"ledger": ledger})
                ledger = result["ledger"]
            except Exception as e:  # noqa: BLE001
                crud.complete_run(db, run_id=run.id, status="failed")
                db.commit()
                raise HTTPException(status_code=500, detail=f"analysis_failed: {type(e).__name__}: {e}")

            report_json = build_report(ledger=ledger)
            fhir_bundle_json = build_fhir_bundle(ledger=ledger)
            confidence_json = compute_confidence(ledger=ledger, report_json=report_json)

            ddi_meta = (ledger.ddi_scores or {}).get("model_meta", {})
            crud.add_model_score(
                db,
                run_id=run.id,
                model_name=str(ddi_meta.get("model_name", settings.ddi_model)),
                model_version=str(ddi_meta.get("model_version", "unknown")),
                scores_json=ledger.ddi_scores,
            )

            crud.replace_counterfactuals(
                db,
                run_id=run.id,
                rows=[
                    {
                        "scenario_name": cf.scenario_name,
                        "change": cf.change,
                        "risk_before": cf.risk_before.model_dump(),
                        "risk_after": cf.risk_after.model_dump(),
                        "delta": cf.delta,
                        "rationale": cf.rationale,
                    }
                    for cf in ledger.counterfactuals
                ],
            )

            crud.upsert_output(
                db,
                run_id=run.id,
                report_json=report_json,
                fhir_bundle_json=fhir_bundle_json,
                confidence_json=confidence_json,
            )

            append_audit_event(
                db,
                run_id=run.id,
                agent_name="Composer",
                action="compose_artifacts",
                inputs={"evidence_chunk_ids": [e.chunk_id for e in ledger.evidence], "best_counterfactual": ledger.best_counterfactual},
                outputs={
                    "report_keys": list(report_json.keys()),
                    "fhir_entry_count": len(fhir_bundle_json.get("entry", [])),
                    "confidence": confidence_json,
                },
                evidence_chunk_ids=[e.chunk_id for e in ledger.evidence],
                model_meta={"openai_used": bool(settings.openai_api_key)},
            )

            crud.complete_run(db, run_id=run.id, status="completed")
            db.commit()

            return {
                "run_id": str(run.id),
                "summary": {
                    "phenotype": ledger.phenotype,
                    "overall_risk": (ledger.risk.overall_risk if ledger.risk else None),
                    "best_counterfactual": ledger.best_counterfactual,
                },
                "links": {
                    "run": f"/v1/runs/{run.id}",
                    "audit": f"/v1/runs/{run.id}/audit",
                    "verify": f"/v1/verify/{run.id}",
                    "ui": f"/ui?run_id={run.id}",
                    "ui_pharm": f"/ui-pharm?run_id={run.id}",
                    "ui_clinician": f"/ui-clinician?run_id={run.id}",
                },
            }

        @app.get("/v1/runs/{run_id}")
        def get_run(run_id: str, db: Session = Depends(get_db)) -> dict:
            try:
                run_uuid = uuid.UUID(run_id)
            except ValueError:
                raise HTTPException(status_code=400, detail="invalid_run_id")

            out = db.execute(select(Output).where(Output.run_id == run_uuid)).scalar_one_or_none()
            if not out:
                raise HTTPException(status_code=404, detail="run_not_found")

            cfs = (
                db.execute(select(Counterfactual).where(Counterfactual.run_id == run_uuid).order_by(Counterfactual.id.asc()))
                .scalars()
                .all()
            )
            return {
                "run_id": run_id,
                "report_json": out.report_json,
                "fhir_bundle_json": out.fhir_bundle_json,
                "confidence_json": out.confidence_json,
                "counterfactuals": [
                    {
                        "scenario_name": c.scenario_name,
                        "change_json": c.change_json,
                        "risk_before_json": c.risk_before_json,
                        "risk_after_json": c.risk_after_json,
                        "delta_json": c.delta_json,
                        "rationale_json": c.rationale_json,
                    }
                    for c in cfs
                ],
            }

        @app.get("/v1/runs/{run_id}/audit")
        def get_audit(run_id: str, db: Session = Depends(get_db)) -> dict:
            try:
                run_uuid = uuid.UUID(run_id)
            except ValueError:
                raise HTTPException(status_code=400, detail="invalid_run_id")

            events = (
                db.execute(select(AuditEvent).where(AuditEvent.run_id == run_uuid).order_by(AuditEvent.seq.asc()))
                .scalars()
                .all()
            )
            return {
                "run_id": run_id,
                "events": [
                    {
                        "seq": e.seq,
                        "agent_name": e.agent_name,
                        "action": e.action,
                        "inputs_json": e.inputs_json,
                        "outputs_json": e.outputs_json,
                        "evidence_chunk_ids_json": e.evidence_chunk_ids_json,
                        "model_meta_json": e.model_meta_json,
                        "timestamp": e.timestamp.isoformat() if e.timestamp else None,
                        "prev_hash": e.prev_hash,
                        "event_hash": e.event_hash,
                    }
                    for e in events
                ],
            }

        @app.get("/v1/verify/{run_id}")
        def verify(run_id: str, db: Session = Depends(get_db)) -> dict:
            try:
                run_uuid = uuid.UUID(run_id)
            except ValueError:
                raise HTTPException(status_code=400, detail="invalid_run_id")
            return verify_audit_chain(db, run_id=run_uuid)

        @app.get("/v1/runs/{run_id}/trust-bundle")
        def trust_bundle(run_id: str, db: Session = Depends(get_db)) -> dict:
            try:
                run_uuid = uuid.UUID(run_id)
            except ValueError:
                raise HTTPException(status_code=400, detail="invalid_run_id")

            out = db.execute(select(Output).where(Output.run_id == run_uuid)).scalar_one_or_none()
            if not out:
                raise HTTPException(status_code=404, detail="run_not_found")

            cfs = (
                db.execute(select(Counterfactual).where(Counterfactual.run_id == run_uuid).order_by(Counterfactual.id.asc()))
                .scalars()
                .all()
            )
            events = (
                db.execute(select(AuditEvent).where(AuditEvent.run_id == run_uuid).order_by(AuditEvent.seq.asc()))
                .scalars()
                .all()
            )

            return {
                "run_id": run_id,
                "artifacts": {
                    "report_json": out.report_json,
                    "fhir_bundle_json": out.fhir_bundle_json,
                    "confidence_json": out.confidence_json,
                },
                "counterfactuals": [
                    {
                        "scenario_name": c.scenario_name,
                        "change_json": c.change_json,
                        "risk_before_json": c.risk_before_json,
                        "risk_after_json": c.risk_after_json,
                        "delta_json": c.delta_json,
                        "rationale_json": c.rationale_json,
                    }
                    for c in cfs
                ],
                "audit": {
                    "events": [
                        {
                            "seq": e.seq,
                            "agent_name": e.agent_name,
                            "action": e.action,
                            "inputs_json": e.inputs_json,
                            "outputs_json": e.outputs_json,
                            "evidence_chunk_ids_json": e.evidence_chunk_ids_json,
                            "model_meta_json": e.model_meta_json,
                            "timestamp": e.timestamp.isoformat() if e.timestamp else None,
                            "prev_hash": e.prev_hash,
                            "event_hash": e.event_hash,
                        }
                        for e in events
                    ]
                },
                "verify": verify_audit_chain(db, run_id=run_uuid),
            }

        @app.post("/v1/runs/{run_id}/chat")
        def chat(run_id: str, payload: dict, db: Session = Depends(get_db)) -> dict:
            # DB mode: answer using persisted artifacts (no LLM required).
            try:
                run_uuid = uuid.UUID(run_id)
            except ValueError:
                raise HTTPException(status_code=400, detail="invalid_run_id")

            out = db.execute(select(Output).where(Output.run_id == run_uuid)).scalar_one_or_none()
            if not out:
                raise HTTPException(status_code=404, detail="run_not_found")
            cfs = (
                db.execute(select(Counterfactual).where(Counterfactual.run_id == run_uuid).order_by(Counterfactual.id.asc()))
                .scalars()
                .all()
            )
            merged = {
                "run_id": run_id,
                "report_json": out.report_json,
                "fhir_bundle_json": out.fhir_bundle_json,
                "confidence_json": out.confidence_json,
                "counterfactuals": [
                    {
                        "scenario_name": c.scenario_name,
                        "change_json": c.change_json,
                        "risk_before_json": c.risk_before_json,
                        "risk_after_json": c.risk_after_json,
                        "delta_json": c.delta_json,
                        "rationale_json": c.rationale_json,
                    }
                    for c in cfs
                ],
                "_openai": {
                    "enabled": bool(str(payload.get("openai_api_key") or "").strip() or settings.openai_api_key),
                    "api_key": (str(payload.get("openai_api_key") or "").strip() or settings.openai_api_key),
                    "model": (str(payload.get("openai_model") or "").strip() or settings.openai_model),
                    "base_url": (str(payload.get("openai_base_url") or "").strip() or settings.openai_base_url),
                },
            }
            msg = str(payload.get("message", "")).strip()
            ans = answer_case_question(run_payload=merged, message=msg)
            return {
                "ok": True,
                "answer": ans.answer,
                "citations": ans.citations,
                "suggested_prompts": ans.suggested_prompts,
                "meta": ans.meta or {},
            }

    @app.get("/ui", response_class=HTMLResponse)
    def ui(run_id: str | None = None) -> HTMLResponse:
        template_path = Path(__file__).resolve().parent / "ui" / "index.html"
        html = template_path.read_text(encoding="utf-8")
        return HTMLResponse(
            content=html.replace("__RUN_ID__", run_id or ""),
            headers={
                "Cache-Control": "no-store, max-age=0",
                "Pragma": "no-cache",
            },
        )

    @app.get("/ui-pharm", response_class=HTMLResponse)
    def ui_pharm(run_id: str | None = None) -> HTMLResponse:
        template_path = Path(__file__).resolve().parent / "ui" / "pharmacist.html"
        html = template_path.read_text(encoding="utf-8")
        return HTMLResponse(
            content=html.replace("__RUN_ID__", run_id or ""),
            headers={
                "Cache-Control": "no-store, max-age=0",
                "Pragma": "no-cache",
            },
        )

    @app.get("/ui-clinician", response_class=HTMLResponse)
    def ui_clinician(run_id: str | None = None) -> HTMLResponse:
        template_path = Path(__file__).resolve().parent / "ui" / "clinician.html"
        html = template_path.read_text(encoding="utf-8")
        return HTMLResponse(
            content=html.replace("__RUN_ID__", run_id or ""),
            headers={
                "Cache-Control": "no-store, max-age=0",
                "Pragma": "no-cache",
            },
        )

    return app


app = create_app()

