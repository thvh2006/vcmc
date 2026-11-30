"""Streamlit UI. Run: streamlit run app/streamlit_app.py

Presentation only: every number shown comes from the deterministic tools (src/vcmc/tools) or the verified memo
pipeline; layout helpers live in app/ui.py.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
import ui  # noqa: E402

from vcmc.agent.analyst import AnthropicAnalyst, RuleBasedAnalyst, ToolBox  # noqa: E402
from vcmc.audit.log import AuditLog  # noqa: E402
from vcmc.config import ROOT, config_hash, load_config  # noqa: E402
from vcmc.decision.overrides import Override, OverrideRejected, validate  # noqa: E402
from vcmc.memo.llm import AnthropicLLM, MockLyingLLM  # noqa: E402
from vcmc.memo.pipeline import memo_json, run_memo  # noqa: E402
from vcmc.rag.answer import PolicyQA  # noqa: E402
from vcmc.rag.index import PolicyIndex  # noqa: E402
from vcmc.rag.parse import load_corpus  # noqa: E402
from vcmc.tools.core import compute_ratios, debt_and_provision, explain_case, load_bundle, score_case, what_if  # noqa

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Verifiable Credit Memo Copilot", page_icon="📑", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)
CFG = load_config()
AUDIT = AuditLog(ROOT / CFG["audit"]["path"])
HAS_KEY = bool(os.environ.get("ANTHROPIC_API_KEY"))


@st.cache_resource
def bundle():
    return load_bundle()


@st.cache_resource
def qa():
    p = ROOT / "reports" / "week4_rag.json"
    r = json.loads(p.read_text()) if p.exists() else {}
    return PolicyQA(PolicyIndex(load_corpus()), {"en": r.get("threshold", 0.45), "vi": r.get("threshold_vi", 0.55)})


SAMPLES = {json.load(open(p))["case_id"]: json.load(open(p))
           for p in sorted(glob.glob(str(ROOT / "data" / "sample_cases" / "*.json")))}

# ---------------------------------------------------------------- header
st.markdown(
    '<div class="vc-header"><div><p class="vc-title">Verifiable Credit Memo Copilot</p>'
    '<div class="vc-sub">Corporate credit scoring, policy look-up and credit memos in which every number is '
    'traced to a deterministic tool and checked by a verifier.</div></div>'
    f'<div>{ui.pill("Demo")}{ui.pill("config " + config_hash(CFG), "")}</div></div>'
    '<div class="vc-banner"><b>Demo only — not for real lending decisions.</b> Financial PD is a bankruptcy proxy '
    'trained on US listed companies; non-financial, facility and debt-status data are SYNTHETIC.</div>',
    unsafe_allow_html=True)

# ---------------------------------------------------------------- sidebar: case
with st.sidebar:
    st.markdown("### Case")
    cid = st.selectbox("Sample borrower", list(SAMPLES),
                       format_func=lambda k: f"{SAMPLES[k]['borrower_name']} — {SAMPLES[k]['scenario_label']}",
                       label_visibility="collapsed")
    if st.session_state.get("base_case") != cid:
        st.session_state.update(base_case=cid, case=SAMPLES[cid])
    with st.expander("Edit case JSON (advanced)"):
        raw = st.text_area("Case JSON (amounts in USD thousand)", json.dumps(st.session_state["case"], indent=2),
                           height=300, label_visibility="collapsed")
        if st.button("Apply changes", use_container_width=True):
            try:
                st.session_state["case"] = json.loads(raw)
                st.success("Case updated.")
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
    case = st.session_state["case"]
    fac = case.get("facility", {})
    st.markdown(f"**{ui.esc(case['borrower_name'])}**")
    st.markdown(
        f'<div class="vc-muted">{ui.SECTOR.get(case.get("sic_division"), "Sector n/a")} · FY {case["fiscal_year"]}'
        f'</div>', unsafe_allow_html=True)
    st.markdown(
        f"Facility **USD {fac.get('amount', 0):,.0f}k** · {str(fac.get('product_group', '')).replace('_', ' ')}  \n"
        f"Purpose: {str(fac.get('purpose', '')).replace('_', ' ')} · Collateral: "
        f"{str(fac.get('collateral_type', '')).replace('_', ' ')}")
    st.markdown(ui.pill("Financials: REAL", "ok") + ui.pill("Facility & non-fin: SYNTHETIC", "syn"),
                unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="vc-muted">Source & docs: <a href="https://github.com/thvh2006/vcmc">GitHub</a> · '
                'methodology in <code>docs/</code></div>', unsafe_allow_html=True)

try:
    R = score_case(case, CFG, bundle())
    E = explain_case(case, CFG, bundle())
except ValueError as ex:
    st.error(f"This case cannot be scored: {ex}")
    st.stop()
F = {f.id: f for f in R.facts}
RULES = R.details["rules"]

PAGES = ["Overview", "Drivers", "Credit memo", "Policy Q&A", "Analyst", "Audit & overrides"]
PAGE = st.segmented_control("Section", PAGES, default="Overview", key="page", label_visibility="collapsed") \
    or "Overview"

# ---------------------------------------------------------------- overview
if PAGE == "Overview":
    band = F["decision_band"].value
    reasons = [ui.RULE_LABEL.get(x, x) for x in RULES["hard_stops"] + RULES["strict_rules"]]
    if F["interval_crosses_breakeven"].value == "yes":
        reasons.append("PD range crosses the break-even PD")
    c1, c2, c3, c4 = st.columns([1.5, 1, 1, 1])
    c1.markdown(ui.decision_card(band, F["model_band"].value, reasons), unsafe_allow_html=True)
    c2.markdown(ui.card("Financial PD", F["pd_fin"].render(), "Real-data model (bankruptcy proxy)"),
                unsafe_allow_html=True)
    c3.markdown(ui.card("Facility PD", F["pd_facility"].render(),
                        f'{F["pd_facility_low"].render()} – {F["pd_facility_high"].render()} range',
                        ui.pill("SYNTHETIC", "syn")), unsafe_allow_html=True)
    c4.markdown(ui.card("Break-even PD*", F["pd_breakeven"].render(),
                        f'Approve below {F["pd_approve_threshold"].render()}'), unsafe_allow_html=True)
    st.markdown("#### Where the PD sits")
    st.altair_chart(ui.pd_chart(F["pd_facility"].value, F["pd_facility_low"].value, F["pd_facility_high"].value,
                                F["pd_approve_threshold"].value, F["pd_breakeven"].value, F["pd_fin"].value),
                    use_container_width=True)
    st.markdown("#### Rules and regulatory checks")
    rc1, rc2, rc3 = st.columns(3)
    hs = "".join(ui.pill(ui.RULE_LABEL.get(x, x), "bad") for x in RULES["hard_stops"]) or ui.pill("None", "ok")
    sr = "".join(ui.pill(ui.RULE_LABEL.get(x, x), "warn") for x in RULES["strict_rules"]) or ui.pill("None", "ok")
    rc1.markdown(f'<div class="vc-card"><h4>Hard stops</h4>{hs}<div class="vc-kpi-sub" style="margin-top:.5rem">'
                 'Block any loosening override</div></div>', unsafe_allow_html=True)
    rc2.markdown(f'<div class="vc-card"><h4>Tightening rules</h4>{sr}<div class="vc-kpi-sub" '
                 'style="margin-top:.5rem">Financial PD can only tighten, never decline</div></div>',
                 unsafe_allow_html=True)
    dp = debt_and_provision(case)
    if dp:
        dg, pv = dp[0], dp[1]
        rc3.markdown(ui.card("Debt group · Circular 31/2024 Art. 10", dg.fact("debt_group_name").value,
                             f'Provision {pv.fact("provision_total").render()} (Decree 86/2024 Art. 4, 7)'),
                     unsafe_allow_html=True)
    st.markdown("#### What if the requested amount changes?")
    k = st.select_slider("Multiply the requested amount by", [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], value=1.0)
    if k != 1.0:
        wi = what_if(case, {"facility.amount": fac.get("amount", 0) * k}, CFG, bundle())
        w1, w2, w3 = st.columns(3)
        w1.metric("Requested amount", f"USD {fac.get('amount', 0) * k:,.0f}k",
                  f"{(k - 1):+.0%}")
        w2.metric("Facility PD (SYNTHETIC)", f"{wi['pd_facility']['after']:.2%}",
                  f"{(wi['pd_facility']['after'] - wi['pd_facility']['before']) * 100:+.2f} pp", delta_color="inverse")
        w3.metric("Decision", wi["decision_band"]["after"].title(),
                  "unchanged" if wi["decision_band"]["after"] == wi["decision_band"]["before"]
                  else f"was {wi['decision_band']['before']}", delta_color="off")
    else:
        st.caption("Move the slider to re-score a copy of this case. The case itself is never changed.")

# ---------------------------------------------------------------- drivers
if PAGE == "Drivers":
    codes = E.details["codes"]
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("#### What drives the financial PD")
        st.markdown(ui.driver_bars_html(codes), unsafe_allow_html=True)
        st.caption("Concept-group contributions (TreeSHAP × Platt slope, plus sector calibration). Groups are used "
                   "because single ratios are unstable across model refits.")
    with right:
        st.markdown("#### In plain words")
        for c in codes:
            arrow = "▲ raises" if c["contribution_logit"] > 0 else "▼ lowers"
            lead = ui.FEATURE_LABEL.get(c["lead_feature"], c["lead_feature"])
            val = "" if c["lead_value"] is None else f" (value {c['lead_value']:.2f})"
            st.markdown(f"**{c['concept_group'].title()}** {arrow} risk — led by *{lead}*{val}.")
    st.markdown("#### Key ratios")
    ratios = compute_ratios(case, CFG)
    st.dataframe(pd.DataFrame([{"Ratio": ui.FEATURE_LABEL.get(f.id.replace("ratio_", ""), f.description),
                                "Value": f.render()} for f in ratios.facts]), hide_index=True,
                 use_container_width=True)

# ---------------------------------------------------------------- memo
if PAGE == "Credit memo":
    writers = ["Template (no API key)", "Error-prone mock LLM (watch the verifier)"]
    if HAS_KEY:
        writers.append("Claude (claude-opus-5-5)")
    a, b = st.columns([3, 1])
    w = a.radio("Writer", writers, horizontal=True)
    go = b.button("Generate memo", type="primary", use_container_width=True)
    if go:
        writer = None if w.startswith("Template") else (MockLyingLLM(p=1.0, seed=0) if w.startswith("Error")
                                                        else AnthropicLLM())
        with st.spinner("Running tools, building the fact ledger, writing and verifying…"):
            st.session_state["memo"] = run_memo(case, writer=writer, cfg=CFG, bundle=bundle(), audit=AUDIT)
    res = st.session_state.get("memo")
    if res and res.case_id == case["case_id"]:
        steps = "".join(ui.pill(f"Attempt {x['attempt']}: " + ("passed" if x["passed"] else
                                                                   "rejected " + ", ".join(x["checks_failed"])),
                                "ok" if x["passed"] else "bad") for x in res.attempts)
        status = ui.pill("Verifier: PASSED", "ok") + ui.pill(f"writer: {res.writer}") + (
            ui.pill("template fallback", "warn") if res.fallback_used else "")
        st.markdown(f"{status}{steps}", unsafe_allow_html=True)
        st.markdown(ui.memo_html(res.rendered, f"Credit memo — {case['borrower_name']}",
                                 f"Decision-support draft · needs human review · ledger {res.ledger_digest}"),
                    unsafe_allow_html=True)
        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button("Download .md", res.rendered, f"{case['case_id']}_memo.md", use_container_width=True)
        d2.download_button("Download JSON", memo_json(res), f"{case['case_id']}_memo.json", use_container_width=True)
    else:
        st.info("Generate a memo. Every number in it is a placeholder filled from the fact ledger, and the verifier "
                "(12 checks) must pass before anything is shown.")

# ---------------------------------------------------------------- policy Q&A
if PAGE == "Policy Q&A":
    st.markdown("#### Ask the regulations")
    st.caption("Circular 31/2024 (with its amendment Circular 37/2025), Decree 86/2024 and the sample credit "
               "policy. Ask in English or Vietnamese; answers quote the source verbatim or abstain.")
    examples = ["Which debt group is a loan that is 91 to 180 days past due classified in?",
                "What is the maximum collateral deduction rate for real estate?",
                "Can a decision be overridden from the decline band straight to the approve band?"]
    ex_cols = st.columns(3)
    for i, q in enumerate(examples):
        if ex_cols[i].button(q, use_container_width=True, key=f"ex{i}"):
            st.session_state["q"] = q
    q = st.text_input("Your question", key="q", placeholder="e.g. What is the general provision rate?")
    if q:
        ans = qa().ask(q)
        if ans.abstained:
            st.warning("Not enough support in the loaded documents to answer this question.")
        for c in ans.citations:
            lang = ui.pill("original Vietnamese", "") if not c.chunk_id.startswith("SAMPLE_POLICY") else ui.pill(
                "sample policy", "syn")
            st.markdown(f'<div class="vc-quote">{ui.esc(c.quote)}</div>'
                        f'<div class="vc-source"><b>{ui.esc(c.label)}</b> {lang}</div>', unsafe_allow_html=True)
        for f in ans.flags:
            if f.startswith("replaced:"):
                old, new = f[9:].split("->")
                st.info(f"The clause found ({old}) was replaced by Circular 37/2025; the amending clause ({new}) "
                        "is quoted instead.")
            elif f == "skipped_suspicious_chunk":
                st.error("A retrieved passage looked like an instruction and was ignored.")
        st.caption(f"Coverage {ans.coverage:.2f} · top matches: "
                   + ", ".join(cid for cid, _ in ans.retrieved[:3]))

# ---------------------------------------------------------------- analyst
if PAGE == "Analyst":
    st.markdown("#### Analyst")
    st.caption("Ask about the sample cases. The agent can only call read-only tools; its answer is verified like a "
               "memo. Without an API key a rule-based planner (not an LLM) answers.")
    hist = st.session_state.setdefault("chat", [])
    prompts = ["What if we reduce the facility for Borrower Gamma by 50%?", "Compare Alpha and Zeta",
               "Why is the PD of Borrower Epsilon high?"]
    pc = st.columns(3)
    for i, p in enumerate(prompts):
        if pc[i].button(p, use_container_width=True, key=f"ap{i}"):
            st.session_state["ask"] = p
    with st.form("ask_form", clear_on_submit=True):
        typed = st.text_input("Question", placeholder="Ask about a borrower, a what-if, or a policy…")
        sent = st.form_submit_button("Ask", type="primary")
    question = st.session_state.pop("ask", None) or (typed if sent and typed else None)
    if question:
        tb = ToolBox(SAMPLES, qa(), CFG, bundle())
        agent = AnthropicAnalyst(tb, audit=AUDIT) if HAS_KEY else RuleBasedAnalyst(tb, AUDIT)
        with st.spinner("Calling tools and verifying the answer…"):
            ans = agent.ask(question)
        hist.append((question, ans))
    for qn, ans in reversed(hist[-6:]):
        with st.chat_message("user"):
            st.write(qn)
        with st.chat_message("assistant"):
            (st.success if ans.verified else st.warning)(ans.answer)
            for s_ in ans.sources:
                st.markdown(f'<div class="vc-quote">{ui.esc(s_["quote"])}</div><div class="vc-source">'
                            f'<b>{ui.esc(s_["label"])}</b></div>', unsafe_allow_html=True)
            st.markdown(ui.pill("verified" if ans.verified else "fallback", "ok" if ans.verified else "warn")
                        + "".join(ui.pill(c["tool"]) for c in ans.calls), unsafe_allow_html=True)

# ---------------------------------------------------------------- audit
if PAGE == "Audit & overrides":
    left, right = st.columns([1, 1.4])
    with left:
        st.markdown("#### Override the decision")
        cur = F["decision_band"].value
        allowed = CFG["decision"]["override_matrix"][cur]
        st.markdown(f"Current decision: **{cur.title()}** · allowed moves: "
                    + ", ".join(a.title() for a in allowed))
        with st.form("override"):
            to = st.selectbox("Move to", allowed + [x for x in ("approve", "refer", "decline")
                                                    if x not in allowed and x != cur],
                              format_func=str.title, help="Disallowed moves are rejected and logged")
            user = st.text_input("Credit officer (name or ID)")
            code = st.selectbox("Reason code", CFG["decision"]["override_reason_codes"],
                                format_func=lambda s: s.replace("_", " ").title())
            comment = st.text_area("Comment", height=80)
            if st.form_submit_button("Submit override", type="primary"):
                ov = Override(case["case_id"], cur, to, user, code, comment)
                try:
                    validate(ov, CFG, RULES["hard_stops"])
                    AUDIT.append("override", {**ov.as_dict(), "config_hash": config_hash(CFG)}, case["case_id"])
                    st.success("Override recorded in the audit log.")
                except OverrideRejected as ex:
                    AUDIT.append("override_rejected", {**ov.as_dict(), "reason": str(ex)}, case["case_id"])
                    st.error(f"Rejected: {ex}")
    with right:
        st.markdown("#### Audit trail")
        ok, msg = AUDIT.verify()
        st.markdown(ui.pill("Hash chain intact" if ok else f"Chain broken: {msg}", "ok" if ok else "bad"),
                    unsafe_allow_html=True)
        recs = AUDIT.for_case(case["case_id"])
        if recs:
            st.dataframe(pd.DataFrame([{"#": x["seq"], "Time (UTC)": x["at"].replace("T", " ")[:19],
                                        "Event": x["event"].replace("_", " "), "Hash": x["hash"][:12]}
                                       for x in reversed(recs)]), hide_index=True, use_container_width=True)
        else:
            st.caption("No events for this case yet. Generating a memo or submitting an override adds entries.")
