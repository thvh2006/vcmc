"""FastAPI service. Same tools and verifier as the app; no endpoint can return an unverified memo.

Run: uvicorn vcmc.api.main:app --port 8000
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from vcmc.audit.log import AuditLog
from vcmc.config import ROOT, config_hash, load_config
from vcmc.decision.overrides import Override, OverrideRejected, validate
from vcmc.memo.pipeline import run_memo
from vcmc.rag.answer import PolicyQA
from vcmc.rag.index import PolicyIndex
from vcmc.rag.parse import load_corpus
from vcmc.tools.core import explain_case, score_case

app = FastAPI(title="Verifiable Credit Memo Copilot", version="0.1.0",
              description="DEMO — synthetic components — not for real lending decisions.")


@lru_cache(maxsize=1)
def _qa() -> PolicyQA:
    import json
    p = ROOT / "reports" / "week4_rag.json"
    r = json.loads(p.read_text()) if p.exists() else {}
    tau = {"en": r.get("threshold", 0.45), "vi": r.get("threshold_vi", 0.75)}
    pq = load_config().get("policy_qa", {})
    return PolicyQA(PolicyIndex(load_corpus()), tau, structured=pq.get("structured_lookup", False),
                    definitions=pq.get("definition_lookup", False))


def _audit() -> AuditLog:
    return AuditLog(ROOT / load_config()["audit"]["path"])


class CaseIn(BaseModel):
    case: dict


class QueryIn(BaseModel):
    query: str


class OverrideIn(BaseModel):
    case: dict
    to_band: str
    user: str
    reason_code: str
    comment: str = ""


@app.get("/health")
def health():
    return {"status": "ok", "config_hash": config_hash(load_config())}


@app.post("/score")
def score(body: CaseIn):
    try:
        r = score_case(body.case)
        e = explain_case(body.case)
    except ValueError as ex:
        raise HTTPException(422, str(ex)) from ex
    _audit().append("score", {f.id: f.value for f in r.facts}, body.case.get("case_id"))
    return {"facts": [f.as_dict() for f in r.facts + e.facts], "rules": r.details["rules"],
            "model_ids": r.details["model_ids"]}


@app.post("/memo")
def memo(body: CaseIn):
    try:
        res = run_memo(body.case, writer=None, audit=_audit())
    except ValueError as ex:
        raise HTTPException(422, str(ex)) from ex
    return {"verified": res.report.passed, "fallback_used": res.fallback_used, "writer": res.writer,
            "markdown": res.rendered, "memo": res.memo.to_json(), "ledger_digest": res.ledger_digest}


@app.post("/policy/query")
def policy_query(body: QueryIn):
    a = _qa().ask(body.query)
    from vcmc.rag.gloss import key_facts
    cits = [{**c.as_dict(), "english_key_facts_unofficial": None if c.chunk_id.startswith("SAMPLE_POLICY")
             else (c.english or key_facts(c.quote))} for c in a.citations]
    return {"abstained": a.abstained, "answer": a.answer, "citations": cits,
            "flags": a.flags, "coverage": a.coverage}


@app.post("/override")
def override(body: OverrideIn):
    cfg = load_config()
    r = score_case(body.case, cfg)
    ov = Override(body.case["case_id"], r.fact("decision_band").value, body.to_band, body.user, body.reason_code,
                  body.comment)
    try:
        validate(ov, cfg, r.details["rules"]["hard_stops"])
    except OverrideRejected as ex:
        _audit().append("override_rejected", {**ov.as_dict(), "reason": str(ex)}, ov.case_id)
        raise HTTPException(409, str(ex)) from ex
    rec = _audit().append("override", {**ov.as_dict(), "config_hash": config_hash(cfg)}, ov.case_id)
    return {"accepted": True, "record": rec}


class AskIn(BaseModel):
    question: str
    cases: Optional[dict] = None  # optional {case_id: case}; defaults to the sample cases


@app.post("/analyst")
def analyst(body: AskIn):
    import glob
    import json as _json

    from vcmc.agent.analyst import AnthropicAnalyst, RuleBasedAnalyst, ToolBox
    cases = body.cases or {_json.load(open(p))["case_id"]: _json.load(open(p))
                           for p in sorted(glob.glob(str(ROOT / "data" / "sample_cases" / "*.json")))}
    tb = ToolBox(cases, _qa())
    import os
    agent = AnthropicAnalyst(tb, audit=_audit()) if os.environ.get("ANTHROPIC_API_KEY") else RuleBasedAnalyst(
        tb, _audit())
    r = agent.ask(body.question)
    return {"agent": agent.name, "answer": r.answer, "verified": r.verified, "fallback": r.fallback,
            "steps": r.steps, "tools": [c["tool"] for c in r.calls], "sources": r.sources}


@app.get("/audit")
def audit_summary():
    log = _audit()
    ok, msg = log.verify()
    return {"chain_ok": ok, "chain_msg": msg, "n_records": len(log.records()), "head": log.head(),
            "storage": "local file; temporary on hosted demos. Export with GET /audit/export.jsonl"}


@app.get("/audit/export.jsonl", response_class=PlainTextResponse)
def audit_export():
    return PlainTextResponse(_audit().export_text(), media_type="application/x-ndjson")


@app.get("/audit/{case_id}")
def audit(case_id: str):
    log = _audit()
    ok, msg = log.verify()
    return {"chain_ok": ok, "chain_msg": msg, "records": log.for_case(case_id)}
