# MedForge — Medication Incident Commander + Digital Twin (Demo)

MedForge is a production-grade demo of an **agentic, precision-medicine clinical safety platform** (not a chatbot). It ingests real guideline evidence (CPIC PDF), runs a pretrained DDI model (with graceful fallback), simulates counterfactual medication strategies, and outputs **artifacts**:

- mechanistic explanation (gene → enzyme/pathway → drug metabolism/activation → clinical outcome)
- risk scoring + warnings (PGx + DDI + lab context)
- alternative strategies with deltas (counterfactual “digital twin”)
- guideline/literature evidence with citations
- confidence metrics
- FHIR-like JSON Bundle (validated)
- complete tamper-evident audit trail (hash-chained)

## Demo talk track (read this to a director)

“This is a medication incident commander. You give it a patient snapshot—meds, labs, symptoms, and genetics—and it produces a clinical-safety report and machine-parseable FHIR artifacts. Every claim is backed by retrieved guideline evidence with citations and page provenance. We run a pretrained DDI model and we log exactly what model ran, what it scored, and when a fallback was used. Then we simulate counterfactual strategies—switching clopidogrel to ticagrelor, removing omeprazole, and more—and show delta risk. Finally, every agent step is recorded in an immutable, tamper-evident audit chain you can verify with one endpoint.”

## Architecture (high level)

```
FastAPI (/app/main.py)
  ├─ /v1/ingest/cpic         → downloader + PDF chunker + embedder → pgvector
  ├─ /v1/analyze             → LangGraph(Variant→Evidence→Risk→Counterfactual) → Composer
  ├─ /v1/runs/{run_id}       → report_json + fhir_bundle_json + confidence + counterfactuals
  ├─ /v1/runs/{run_id}/audit → append-only audit events (hash chained)
  ├─ /v1/verify/{run_id}     → verifies tamper-evident chain
  └─ /ui                    → clinical safety cockpit UI

Postgres16+pgvector
  ├─ evidence_docs / evidence_chunks(embedding VECTOR(384))
  ├─ run_evidence (retrieval trace)
  ├─ model_scores (DDI model outputs + fallback meta)
  ├─ counterfactuals (before/after/delta)
  ├─ outputs (report + FHIR + confidence)
  └─ audit_events (prev_hash → event_hash chain)
```

## Run (one command)

From `medforge/`:

```bash
docker-compose up --build
```

API: `http://localhost:8000`

## Ingest CPIC guideline (real PDF)

```bash
curl -X POST http://localhost:8000/v1/ingest/cpic
```

Default CPIC PDF URL (configurable via env):
`https://files.cpicpgx.org/data/guideline/publication/clopidogrel/2022/35034351.pdf`

## Run demo scenario

```bash
curl -X POST http://localhost:8000/v1/analyze \\
  -H 'Content-Type: application/json' \\
  -d @data/sample_patient.json
```

Then open `http://localhost:8000/ui`.

## Useful API calls

```bash
# Fetch artifacts
curl http://localhost:8000/v1/runs/<run_id>

# Fetch audit timeline + hashes
curl http://localhost:8000/v1/runs/<run_id>/audit

# Verify tamper-evident audit chain
curl http://localhost:8000/v1/verify/<run_id>
```

## What to show in the demo (checklist)

- Evidence ingestion: call `/v1/ingest/cpic` and mention the PDF is the real CPIC guideline.
- Cited claims: in `/ui`, point to evidence chunk IDs with page provenance.
- Pretrained model: show `RiskOracleAgent` audit event; it records model id + fallback status.
- Counterfactual twin: show the counterfactual table and how delta risk changes per scenario.
- FHIR output: open `/v1/runs/<run_id>` and show the `fhir_bundle_json` is machine-parseable.
- Immutable audit: run `/v1/verify/<run_id>` live.

## Verify audit chain

```bash
curl http://localhost:8000/v1/verify/<run_id>
```

## Tests

```bash
docker-compose run --rm api pytest -q
```

## Limitations (demo scope)

- DDI classifier is applied to drug-name pair text; production DDI needs richer context/ontology and calibration.
- Drug normalization is minimal (demo mapping only).
- Default evidence source is the CPIC clopidogrel–CYP2C19 guideline.

## Troubleshooting

- If ingestion is slow the first time: embedding/model downloads may take a minute.
- If `ddi_biobert` download fails: MedForge falls back to a rule-based scorer and records that in the audit log.
- If you change data frequently: remove the `medforge_db` volume to reset DB state.

## Next steps

- add more CPIC/FDA-label evidence sources
- integrate RxNorm normalization
- add OpenTelemetry exports + auth/multi-tenant
- add evaluation harness and regression gates
