"""Streamlit UI (plan §8.5). Run: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import glob
import json
import os
import warnings

import pandas as pd
import streamlit as st

from vcmc.agent.analyst import AnthropicAnalyst, RuleBasedAnalyst, ToolBox
from vcmc.audit.log import AuditLog
from vcmc.config import ROOT, config_hash, load_config
from vcmc.decision.overrides import Override, OverrideRejected, validate
from vcmc.memo.llm import AnthropicLLM, MockLyingLLM
from vcmc.memo.pipeline import memo_json, run_memo
from vcmc.rag.answer import PolicyQA
from vcmc.rag.index import PolicyIndex
from vcmc.rag.parse import load_corpus
from vcmc.tools.core import explain_case, load_bundle, score_case, what_if

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Verifiable Credit Memo Copilot", layout="wide")
CFG = load_config()
AUDIT = AuditLog(ROOT / CFG["audit"]["path"])

st.error("DEMO — synthetic components — not for real lending decisions. Financial PD is a bankruptcy proxy trained "
         "on US listed companies; non-financial and facility models are SYNTHETIC.", icon="⚠️")
st.title("Verifiable Credit Memo Copilot")
st.caption(f"Every number in a memo comes from a deterministic tool and is checked by a verifier · "
           f"config {config_hash(CFG)}")


@st.cache_resource
def bundle():
    return load_bundle()


@st.cache_resource
def qa():
    p = ROOT / "reports" / "week4_rag.json"
    r = json.loads(p.read_text()) if p.exists() else {}
    tau = {"en": r.get("threshold", 0.45), "vi": r.get("threshold_vi", 0.75)}
    return PolicyQA(PolicyIndex(load_corpus()), tau)


samples = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(str(ROOT / "data" / "sample_cases"
                                                                                         / "*.json")))}
tabs = st.tabs(["1 · Case input", "2 · Score & drivers", "3 · Policy Q&A", "4 · Memo", "5 · Audit & overrides",
                "6 · Analyst"])

with tabs[0]:
    name = st.selectbox("Sample case", list(samples), format_func=lambda k: f"{samples[k]['borrower_name']} — "
                                                                             f"{samples[k]['scenario_label']}")
    raw = st.text_area("Case JSON (editable; amounts in USD thousand)", json.dumps(samples[name], indent=2),
                       height=420)
    try:
        case = json.loads(raw)
        st.session_state["case"] = case
        st.success("Case loaded.")
    except json.JSONDecodeError as e:
        st.error(f"Invalid JSON: {e}")
    st.caption("Provenance: " + json.dumps(samples[name].get("data_provenance", {})))

case = st.session_state.get("case", samples[name])

with tabs[1]:
    try:
        r = score_case(case, CFG, bundle())
        e = explain_case(case, CFG, bundle())
    except ValueError as ex:
        st.error(str(ex))
        st.stop()
    f = {x.id: x for x in r.facts}
    band = f["decision_band"].value
    colour = {"approve": "green", "refer": "orange", "decline": "red"}[band]
    st.markdown(f"### Decision band: :{colour}[{band.upper()}]  (model band: {f['model_band'].value})")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Financial PD (real model)", f["pd_fin"].render(), help="Bankruptcy proxy, US listed companies")
    c2.metric("Facility PD — SYNTHETIC", f["pd_facility"].render())
    c3.metric("Break-even PD*", f["pd_breakeven"].render())
    c4.metric("Approve below", f["pd_approve_threshold"].render())
    st.write(f"Facility PD range (10th–90th pct of 30 refits): **{f['pd_facility_low'].render()} – "
             f"{f['pd_facility_high'].render()}**; crosses PD*: **{f['interval_crosses_breakeven'].value}**")
    rules = r.details["rules"]
    if rules["hard_stops"]:
        st.warning("Hard stops: " + ", ".join(rules["hard_stops"]))
    if rules["strict_rules"]:
        st.info("Strict rules: " + ", ".join(rules["strict_rules"]))
    st.subheader("Reason codes (financial model, by concept group)")
    st.dataframe(pd.DataFrame(e.details["codes"])[["rank", "concept_group", "direction", "contribution_logit",
                                                    "lead_feature", "lead_value"]], hide_index=True)
    st.subheader("What if the facility amount changes?")
    k = st.slider("Multiply requested amount by", 0.25, 3.0, 1.0, 0.25)
    if k != 1.0:
        st.json(what_if(case, {"facility.amount": case["facility"]["amount"] * k}, CFG, bundle()))
    with st.expander("All facts (the ledger the memo may use)"):
        st.dataframe(pd.DataFrame([{"id": x.id, "value": x.render(), "synthetic": x.synthetic,
                                    "source": x.source_tool} for x in r.facts + e.facts]), hide_index=True)

with tabs[2]:
    q = st.text_input("Ask about Circular 31/2024, Decree 86/2024 or the sample credit policy (English or Vietnamese)",
                      "Which debt group is a loan that is 91 to 180 days past due classified in?")
    if q:
        a = qa().ask(q)
        if a.abstained:
            st.warning(a.answer)
        else:
            for c in a.citations:
                lang = " · original Vietnamese text" if c.chunk_id.split(":")[0] != "SAMPLE_POLICY" else ""
                st.markdown(f"> {c.quote}\n\n— **{c.label}**{lang}")
        if "source_superseded" in a.flags:
            st.error("A retrieved clause of Circular 31/2024 was replaced by Circular 37/2025; cite the amending "
                     "provision.")
        if "skipped_suspicious_chunk" in a.flags:
            st.error("A retrieved passage looked like an instruction and was ignored.")
        st.caption(f"Coverage {a.coverage:.2f} (abstain below {qa().thresholds}) · top hits: "
                   + ", ".join(f"{cid} ({s:.1f})" for cid, s in a.retrieved[:3]))

with tabs[3]:
    writers = ["Template (no-key mode)", "Mock LLM that makes mistakes (demo of the verifier)"]
    if os.environ.get("ANTHROPIC_API_KEY"):
        writers.append("Claude (claude-opus-5-5)")
    w = st.radio("Writer", writers, horizontal=True)
    if st.button("Generate memo", type="primary"):
        writer = None if w.startswith("Template") else (MockLyingLLM(p=1.0, seed=0) if w.startswith("Mock")
                                                        else AnthropicLLM())
        with st.spinner("Running tools, building the ledger, writing and verifying…"):
            res = run_memo(case, writer=writer, cfg=CFG, bundle=bundle(), audit=AUDIT)
        st.session_state["memo"] = res
    res = st.session_state.get("memo")
    if res and res.case_id == case["case_id"]:
        (st.success if not res.fallback_used else st.warning)(
            f"Verifier: PASSED · writer: {res.writer} · fallback: {res.fallback_used} · ledger {res.ledger_digest}")
        for at in res.attempts:
            st.caption(f"Attempt {at['attempt']}: {'passed' if at['passed'] else 'rejected'} "
                       f"{', '.join(at['checks_failed'])}")
        st.markdown(res.rendered)
        st.download_button("Download memo (.md)", res.rendered, f"{case['case_id']}_memo.md")
        st.download_button("Download memo JSON", memo_json(res), f"{case['case_id']}_memo.json")
        st.caption("Decision-support draft — needs human review.")

with tabs[4]:
    r = score_case(case, CFG, bundle())
    cur = r.fact("decision_band").value
    st.write(f"Current band: **{cur}** · hard stops: {r.details['rules']['hard_stops'] or 'none'}")
    allowed = CFG["decision"]["override_matrix"][cur]
    with st.form("override"):
        to = st.selectbox("Override to", allowed + [b for b in ("approve", "refer", "decline") if b not in allowed
                                                    and b != cur], help="Disallowed moves are rejected and logged")
        user = st.text_input("Your name / user id")
        code = st.selectbox("Reason code", CFG["decision"]["override_reason_codes"])
        comment = st.text_input("Comment")
        if st.form_submit_button("Submit override"):
            ov = Override(case["case_id"], cur, to, user, code, comment)
            try:
                validate(ov, CFG, r.details["rules"]["hard_stops"])
                AUDIT.append("override", {**ov.as_dict(), "config_hash": config_hash(CFG)}, case["case_id"])
                st.success("Override recorded.")
            except OverrideRejected as ex:
                AUDIT.append("override_rejected", {**ov.as_dict(), "reason": str(ex)}, case["case_id"])
                st.error(f"Rejected: {ex}")
    ok, msg = AUDIT.verify()
    (st.success if ok else st.error)(f"Audit chain: {msg}")
    recs = AUDIT.for_case(case["case_id"])
    st.dataframe(pd.DataFrame([{"seq": x["seq"], "at": x["at"], "event": x["event"],
                                "hash": x["hash"][:12]} for x in recs]), hide_index=True)

with tabs[5]:
    st.caption("Ask about the sample cases or the policies. Tools are read-only; the answer is verified like a memo.")
    modes = ["Rule-based planner (no key; not an LLM)"] + (["Claude (claude-opus-5-5)"]
                                                          if os.environ.get("ANTHROPIC_API_KEY") else [])
    mode = st.radio("Agent", modes, horizontal=True)
    q = st.text_input("Question", "What if we reduce the facility for Borrower Gamma by 50%?")
    if st.button("Ask", type="primary") and q:
        tb = ToolBox(samples, qa(), CFG, bundle())
        agent = RuleBasedAnalyst(tb, AUDIT) if mode.startswith("Rule") else AnthropicAnalyst(tb, audit=AUDIT)
        with st.spinner("Calling tools and verifying the answer…"):
            ans = agent.ask(q)
        (st.success if ans.verified else st.warning)(ans.answer)
        for s_ in ans.sources:
            st.markdown(f"> {s_['quote']}\n\n— **{s_['label']}**")
        st.caption(f"Verified: {ans.verified} · steps: {ans.steps} · tools: "
                   + ", ".join(c["tool"] for c in ans.calls))
        with st.expander("Facts gathered by the tools"):
            st.dataframe(pd.DataFrame(ans.gathered), hide_index=True)
