from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any
import json


@dataclass(frozen=True)
class ChatAnswer:
    answer: str
    citations: list[int]
    suggested_prompts: list[str]
    meta: dict[str, Any] | None = None


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _tokenize(text: str) -> list[str]:
    t = re.sub(r"[^a-z0-9\s\-_\/]", " ", (text or "").lower())
    toks = [x for x in t.split() if len(x) >= 3]
    # de-noise common filler
    stop = {
        "what",
        "why",
        "how",
        "tell",
        "show",
        "does",
        "this",
        "that",
        "with",
        "from",
        "about",
        "into",
        "when",
        "then",
        "should",
        "could",
        "would",
        "please",
        "explain",
    }
    return [x for x in toks if x not in stop]


def _pick_citations(report_json: dict[str, Any], *, max_cites: int = 4) -> list[int]:
    # Prefer citations already used by claims; otherwise fall back to first evidence chunks.
    cites: list[int] = []
    for c in (report_json.get("claims") or []):
        for cid in (c.get("citations") or []):
            if cid not in cites:
                cites.append(int(cid))
            if len(cites) >= max_cites:
                return cites
    for e in (report_json.get("evidence") or []):
        cid = e.get("chunk_id")
        if cid is None:
            continue
        if int(cid) not in cites:
            cites.append(int(cid))
        if len(cites) >= max_cites:
            break
    return cites


def _evidence_index(report_json: dict[str, Any]) -> dict[int, dict[str, Any]]:
    idx: dict[int, dict[str, Any]] = {}
    for e in (report_json.get("evidence") or []):
        try:
            cid = int(e.get("chunk_id"))
        except Exception:
            continue
        idx[cid] = e
    return idx


def _score_chunk(text: str, tokens: list[str]) -> float:
    t = _norm(text)
    if not t:
        return 0.0
    score = 0.0
    for tok in tokens:
        if tok in t:
            score += 1.0
    # bonus for exact phrases people ask about
    if "poor metabolizer" in t:
        score += 0.25
    if "avoid clopidogrel" in t:
        score += 0.25
    return score


def _top_evidence(report_json: dict[str, Any], message: str, *, k: int = 4) -> list[int]:
    tokens = _tokenize(message)
    ev = report_json.get("evidence") or []
    scored: list[tuple[float, int]] = []
    for e in ev:
        try:
            cid = int(e.get("chunk_id"))
        except Exception:
            continue
        scored.append((_score_chunk(str(e.get("text") or ""), tokens), cid))
    scored.sort(reverse=True)
    top = [cid for s, cid in scored if s > 0][:k]
    return top or _pick_citations(report_json, max_cites=k)


def _extract_snippets(text: str, tokens: list[str], *, max_lines: int = 3) -> list[str]:
    # Very simple: pick short sentences that contain any token.
    if not text:
        return []
    raw = re.split(r"(?<=[\.\!\?])\s+", text.strip())
    out: list[str] = []
    for sent in raw:
        s = sent.strip()
        if not s or len(s) < 20:
            continue
        low = s.lower()
        if any(tok in low for tok in tokens):
            out.append(s[:240])
        if len(out) >= max_lines:
            break
    return out


def answer_case_question(*, run_payload: dict[str, Any], message: str) -> ChatAnswer:
    """
    Deterministic, citation-grounded 'chat' over existing artifacts.
    No new clinical decisions are made here; it only explains what the system produced.
    """
    msg = (message or "").strip().lower()
    report = run_payload.get("report_json") or {}
    cfs = run_payload.get("counterfactuals") or []
    risk = None
    warnings = []
    try:
        risk = report.get("top_risks", [{}])[0].get("overall_risk")
        warnings = report.get("top_risks", [{}])[0].get("warnings") or []
    except Exception:
        pass

    citations = _pick_citations(report)
    ev_idx = _evidence_index(report)

    # Optional OpenAI wording layer (must remain grounded in artifacts + evidence)
    openai_cfg = run_payload.get("_openai") or {}
    meta: dict[str, Any] = {
        "llm_attempted": bool(openai_cfg.get("enabled") and openai_cfg.get("api_key")),
        "llm_used": False,
        "llm_model": str(openai_cfg.get("model") or "gpt-4o-mini"),
        "llm_error": None,
    }
    if openai_cfg.get("enabled") and openai_cfg.get("api_key"):
        try:
            llm_answer = _answer_with_openai(
                run_payload=run_payload,
                message=message,
                api_key=str(openai_cfg["api_key"]),
                model=str(openai_cfg.get("model") or "gpt-4o-mini"),
                base_url=str(openai_cfg.get("base_url") or "https://api.openai.com/v1"),
            )
            if llm_answer:
                # Ensure the caller can display what happened.
                if not llm_answer.meta:
                    return ChatAnswer(
                        answer=llm_answer.answer,
                        citations=llm_answer.citations,
                        suggested_prompts=llm_answer.suggested_prompts,
                        meta={**meta, "llm_used": True},
                    )
                return llm_answer
        except Exception:
            # Hard failover to deterministic path
            meta["llm_error"] = "exception"

    # Direct chunk access: "chunk 23" / "evidence 23"
    m = re.search(r"\b(chunk|evidence)\s*(\d{1,6})\b", msg)
    if m:
        cid = int(m.group(2))
        e = ev_idx.get(cid)
        if not e:
            return ChatAnswer(
                answer=f"I don’t have evidence chunk {cid} in this run. Try asking: “show evidence” to list available chunks.”",
                citations=[],
                suggested_prompts=["Show evidence and citations"],
                meta=meta,
            )
        answer = f"Evidence chunk {cid} (page {e.get('page')}):\n\n{e.get('text')}"
        return ChatAnswer(
            answer=answer,
            citations=[cid],
            suggested_prompts=[
                "Summarize what this chunk means",
                "How does this apply to clopidogrel + CYP2C19?",
            ],
            meta=meta,
        )

    if any(k in msg for k in ["why", "risk", "danger", "bad", "high"]):
        answer = (
            "Here’s what MedForge flagged and why:\n"
            f"- Overall risk score: {risk}\n"
            + "".join([f"- {w}\n" for w in warnings[:6]])
            + "\nThis explanation is grounded in the retrieved guideline evidence chunks listed in citations."
        )
        return ChatAnswer(
            answer=answer.strip(),
            citations=citations,
            suggested_prompts=[
                "Explain this in simple terms",
                "What does CYP2C19 poor metabolizer mean?",
                "Show the evidence for switching clopidogrel",
            ],
            meta=meta,
        )

    if any(k in msg for k in ["compare", "all counterfactual", "counterfactuals", "scenarios"]):
        if not cfs:
            return ChatAnswer(
                answer="No counterfactual scenarios were generated for this run.",
                citations=_pick_citations(report),
                suggested_prompts=["What’s the best alternative and why?"],
                meta=meta,
            )
        lines = ["Here’s the digital-twin comparison (lower after-risk is better):"]
        for c in cfs:
            name = c.get("scenario_name")
            after_risk = (c.get("risk_after_json") or {}).get("overall_risk")
            delta = (c.get("delta_json") or {}).get("overall_risk_delta")
            lines.append(f"- {name}: after={after_risk} (Δ={delta})")
        return ChatAnswer(
            answer="\n".join(lines),
            citations=_pick_citations(report),
            suggested_prompts=[
                "Which scenario is safest and why?",
                "Show evidence for the selected strategy",
            ],
            meta=meta,
        )

    if any(k in msg for k in ["recommend", "should i", "what to do", "best option", "counterfactual", "switch"]):
        best = None
        if cfs:
            best = min(cfs, key=lambda x: float((x.get("risk_after_json") or {}).get("overall_risk") or 9e9))
        if best:
            d = (best.get("delta_json") or {}).get("overall_risk_delta")
            answer = (
                "Best simulated strategy (digital twin):\n"
                f"- {best.get('scenario_name')}\n"
                f"- Δ overall risk: {d}\n"
                "\nThis is a simulation result; verify clinical appropriateness (contraindications, indication, bleeding risk)."
            )
        else:
            answer = "No counterfactual strategies were available for this run."
        return ChatAnswer(
            answer=answer,
            citations=citations,
            suggested_prompts=[
                "Compare all counterfactuals",
                "Why not keep clopidogrel?",
                "What evidence supports ticagrelor/prasugrel alternatives?",
            ],
            meta=meta,
        )

    if any(k in msg for k in ["evidence", "citation", "source", "paper", "guideline"]):
        ev = report.get("evidence") or []
        lines = []
        for e in ev[:8]:
            lines.append(f"- chunk {e.get('chunk_id')} (p{e.get('page')}): {str(e.get('text') or '')[:90]}…")
        answer = "Top evidence chunks retrieved for this case:\n" + ("\n".join(lines) if lines else "(none)")
        return ChatAnswer(
            answer=answer,
            citations=citations,
            suggested_prompts=[
                "Show me the chunk text for chunk 12",
                "What does the guideline say for poor metabolizers?",
            ],
            meta=meta,
        )

    if any(k in msg for k in ["audit", "log", "hash", "tamper", "verify"]):
        answer = (
            "This run has a tamper-evident audit chain: each event hash commits to the previous hash + canonical event JSON.\n"
            "Use the Verify button to validate the chain end-to-end."
        )
        return ChatAnswer(
            answer=answer,
            citations=[],
            suggested_prompts=[
                "Show the audit timeline",
                "What does 'event_hash' mean?",
            ],
            meta=meta,
        )

    # General question answering: retrieve best-matching evidence and quote snippets
    best_cites = _top_evidence(report, message, k=4)
    tokens = _tokenize(message)
    snippets: list[str] = []
    for cid in best_cites:
        e = ev_idx.get(cid)
        if not e:
            continue
        snippets.extend(_extract_snippets(str(e.get("text") or ""), tokens, max_lines=2))
    snippets = snippets[:4]

    if snippets:
        answer = (
            "Here’s what I can say from the guideline evidence retrieved for this run:\n"
            + "\n".join([f"- {s}" for s in snippets])
            + "\n\nTap a citation to open the full chunk."
        )
    else:
        answer = (
            "I can help with this run, but I need a more specific question.\n"
            "Try: “why is risk high”, “compare counterfactuals”, “show evidence”, or “chunk 23”."
        )
    return ChatAnswer(
        answer=answer,
        citations=best_cites if snippets else citations,
        suggested_prompts=[
            "Why is the risk high?",
            "Compare counterfactuals",
            "Show evidence and citations",
            "chunk 23",
        ],
        meta=meta,
    )


def _answer_with_openai(
    *,
    run_payload: dict[str, Any],
    message: str,
    api_key: str,
    model: str,
    base_url: str,
) -> ChatAnswer | None:
    """
    OpenAI-backed natural language phrasing.
    CRITICAL: It must only use provided artifacts and must include citations as chunk IDs.
    """
    import httpx

    report = run_payload.get("report_json") or {}
    evidence = report.get("evidence") or []
    # Keep prompt compact: include top evidence chunks and key computed fields
    ev_compact = [
        {
            "chunk_id": int(e.get("chunk_id")),
            "page": e.get("page"),
            "source": e.get("source"),
            "text": str(e.get("text") or "")[:900],
        }
        for e in evidence[:14]
        if e.get("chunk_id") is not None
    ]

    context = {
        "patient_summary": report.get("patient_summary"),
        "top_risks": report.get("top_risks"),
        "mechanism": report.get("mechanism"),
        "counterfactuals": [
            {
                "scenario_name": c.get("scenario_name"),
                "delta_overall_risk": (c.get("delta_json") or {}).get("overall_risk_delta"),
                "after_risk": (c.get("risk_after_json") or {}).get("overall_risk"),
                "evidence_chunk_ids": (c.get("rationale_json") or {}).get("evidence_chunk_ids", []),
            }
            for c in (run_payload.get("counterfactuals") or [])[:6]
        ],
        "evidence_chunks": ev_compact,
    }

    system = (
        "You are MedForge Assistant, a consumer-friendly explainer for a clinical safety platform.\n"
        "Rules:\n"
        "- You MUST ONLY use the provided JSON context (artifacts + evidence chunks).\n"
        "- Do NOT invent facts, studies, contraindications, or recommendations not present in context.\n"
        "- You may rephrase for clarity.\n"
        "- Whenever you state a factual claim, include citations as chunk IDs in the field `citations`.\n"
        "- Output MUST be strict JSON with keys: answer (string), citations (array of ints), suggested_prompts (array of strings).\n"
        "- If there is not enough information, say so and ask a clarifying question.\n"
    )

    user = {
        "question": message,
        "context": context,
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ],
        "temperature": 0.2,
    }

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}

    with httpx.Client(timeout=20.0) as client:
        r = client.post(url, headers=headers, json=payload)
        if r.status_code >= 400:
            return None
        data = r.json()
    content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    try:
        obj = json.loads(content)
    except Exception:
        # If model returns non-JSON, don't use it.
        return None

    ans = str(obj.get("answer") or "").strip()
    cites_raw = obj.get("citations") or []
    cites: list[int] = []
    for c in cites_raw:
        try:
            cites.append(int(c))
        except Exception:
            continue
    prompts_raw = obj.get("suggested_prompts") or []
    prompts = [str(p) for p in prompts_raw if str(p).strip()][:6]

    if not ans:
        return None
    # Keep citations bounded to those actually present in this run's evidence
    allowed = {int(e["chunk_id"]) for e in ev_compact if "chunk_id" in e}
    cites = [c for c in cites if c in allowed][:6]

    return ChatAnswer(
        answer=ans,
        citations=cites,
        suggested_prompts=prompts or ["Show evidence", "Compare counterfactuals"],
        meta={
            "llm_attempted": True,
            "llm_used": True,
            "llm_model": model,
            "llm_error": None,
        },
    )

