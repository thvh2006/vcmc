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
import importlib  # noqa: E402

import ui  # noqa: E402

ui = importlib.reload(ui)   # hosted Streamlit keeps imported modules across redeploys; always use the current ui.py


def _code_signature() -> str:
    """Fingerprint of the engine code, config and model bundle (paths, sizes, modification times)."""
    import hashlib
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "src" / "vcmc").rglob("*.py")) + [root / "config.yaml",
                                                             root / "artifacts" / "production" / "bundle.pkl"]
    h = hashlib.sha256()
    for f in files:
        if f.exists():
            st_ = f.stat()
            h.update(f"{f}:{st_.st_mtime_ns}:{st_.st_size}".encode())
    return h.hexdigest()


# Hosted Streamlit pulls new commits but keeps already-imported `vcmc` modules and cached models in memory,
# so a redeploy could mix old and new code (it needed manual reboots). When the code changes, drop them.
_SIG = _code_signature()
if getattr(sys, "_vcmc_code_sig", None) not in (None, _SIG):
    for _m in [m for m in sys.modules if m == "vcmc" or m.startswith("vcmc.")]:
        del sys.modules[_m]
    st.cache_resource.clear()
    st.cache_data.clear()
sys._vcmc_code_sig = _SIG

from vcmc.agent.analyst import AnthropicAnalyst, RuleBasedAnalyst, ToolBox  # noqa: E402
from vcmc.audit.log import AuditLog, verify_text  # noqa: E402
from vcmc.config import ROOT, config_hash, load_config  # noqa: E402
from vcmc.decision.overrides import Override, OverrideRejected, validate  # noqa: E402
from vcmc.memo.llm import AnthropicLLM, MockLyingLLM  # noqa: E402
from vcmc.memo.pipeline import memo_json, run_memo  # noqa: E402
from vcmc.rag.answer import PolicyQA  # noqa: E402
from vcmc.rag.gloss import claude_translation, key_facts  # noqa: E402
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
    return PolicyQA(PolicyIndex(load_corpus()), {"en": r.get("threshold", 0.45), "vi": r.get("threshold_vi", 0.55)},
                    structured=CFG.get("policy_qa", {}).get("structured_lookup", False),
                    definitions=CFG.get("policy_qa", {}).get("definition_lookup", False))


SAMPLES = {json.load(open(p))["case_id"]: json.load(open(p))
           for p in sorted(glob.glob(str(ROOT / "data" / "sample_cases" / "*.json")))}

# ---------------------------------------------------------------- header


@st.cache_data
def headline_stats() -> list[tuple[str, str]]:
    def load(name):
        p = ROOT / "reports" / name
        return json.loads(p.read_text()) if p.exists() else {}
    sc, memo, rag = load("sector_calibration.json"), load("week5_memo.json"), load("week4_rag.json")
    out = []
    if sc:
        out.append(("out-of-time AUC (2015–18)", f"{sc['test_after']['auc']:.3f}"))
    if memo:
        out.append(("corrupted memos caught", f"{memo['detection_rate_covered_operators']:.0%}"))
        out.append(("clean memos wrongly blocked", str(memo["false_reject"]["n_rejected"])))
    if rag:
        out.append(("off-topic questions refused", f"{rag['test']['abstain_recall_unanswerable']:.0%}"))
    return out


st.markdown(ui.hero(headline_stats()) +
            '<div class="vc-banner"><span><b>Demo only — not for real lending decisions.</b> Financial PD is a '
            'bankruptcy proxy trained on US listed companies; non-financial, facility and debt-status data are '
            'SYNTHETIC.</span></div>',
            unsafe_allow_html=True)

# ---------------------------------------------------------------- sidebar: case
@st.cache_data(show_spinner=False)
def band_of(case_json: str) -> str:
    return score_case(json.loads(case_json), CFG, bundle()).fact("decision_band").value


BAND_COLOURS = {"approve": ("#1B7F4B", "#E6F4EC"), "refer": ("#B76E00", "#FFF4E0"), "decline": ("#B42318", "#FDECEA")}


def borrower_css(bands: dict, active: str) -> str:
    rules = []
    for cid_, band_ in bands.items():
        fg, bg = BAND_COLOURS.get(band_, ("#41536B", "#F6F8FB"))
        on = cid_ == active
        rules.append(
            f"div.st-key-case_{cid_} div.stButton > button {{border:none !important; border-radius:6px !important;"
            f" background:{bg if on else 'transparent'} !important; justify-content:flex-start !important;"
            f" padding:.45rem .6rem !important; box-shadow:none !important; min-height:0 !important;}}"
            f"div.st-key-case_{cid_} div.stButton > button p {{color:{fg if on else '#0F172A'} !important;"
            f" font-weight:{650 if on else 500} !important; font-size:.9rem !important; text-align:left;"
            f" white-space:nowrap; display:flex; align-items:center; gap:.55rem;}}"
            f"div.st-key-case_{cid_} div.stButton > button p:before {{content:''; width:.55rem; height:.55rem;"
            f" border-radius:50%; background:{fg}; flex:none;}}"
            f"div.st-key-case_{cid_} div.stButton > button:hover {{background:{bg} !important;}}"
            f"div.st-key-case_{cid_} {{margin-bottom:-.6rem;}}")
    return "<style>" + "".join(rules) + "</style>"


with st.sidebar:
    st.markdown("### Borrowers")
    bands = {k: band_of(json.dumps(v)) for k, v in SAMPLES.items()}
    st.markdown('<div class="vc-legend">' + "".join(
        f'<span><span class="vc-dot" style="background:{BAND_COLOURS[b_][0]}"></span>{b_.title()}</span>'
        for b_ in ("approve", "refer", "decline")) + "</div>", unsafe_allow_html=True)
    if "cid" not in st.session_state:
        st.session_state["cid"] = next(iter(SAMPLES))
    for k in SAMPLES:
        if st.button(f"{SAMPLES[k]['borrower_name'].replace('Borrower ', '')}  ·  {bands[k].title()}", key=f"case_{k}",
                     use_container_width=True):
            st.session_state["cid"] = k
    cid = st.session_state["cid"]
    st.markdown(borrower_css(bands, cid), unsafe_allow_html=True)
    st.caption(SAMPLES[cid]["scenario_label"].capitalize())
    if st.session_state.get("base_case") != cid:
        st.session_state.update(base_case=cid, case=SAMPLES[cid])
    with st.expander("Edit case JSON (advanced)"):
        raw = st.text_area("Case JSON (amounts in USD thousand)", json.dumps(st.session_state["case"], indent=2),
                           height=300, label_visibility="collapsed")
        if st.button("Apply changes", type="primary", use_container_width=True):
            try:
                st.session_state["case"] = json.loads(raw)
                st.success("Case updated.")
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
    case = st.session_state["case"]
    fac = case.get("facility", {})
    st.divider()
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

@st.cache_data(show_spinner=False)
def ratio_contributions(case_json: str) -> dict:
    from vcmc.data.us_features import FEATURES_US
    from vcmc.models.explain import calibrate_contributions, contributions
    from vcmc.tools.case import feature_row
    b = bundle()
    X = feature_row(json.loads(case_json))
    c, base = contributions(b.fin.model, X[FEATURES_US])
    c, _ = calibrate_contributions(c, base, b.fin.calibrator.params)
    row = c.iloc[0]
    return row.reindex(row.abs().sort_values(ascending=False).index)[:8].to_dict()


def case_values(c: dict) -> dict:
    from vcmc.tools.case import feature_row
    return feature_row(c).iloc[0].to_dict()


@st.cache_data(show_spinner=False, max_entries=500)
def english_for(quote: str) -> tuple[str | None, str]:
    """Unofficial English above a Vietnamese quote: Claude's translation if a key is set and its numbers match the
    source exactly, otherwise deterministic key facts. Cached so a quote is never translated twice."""
    if HAS_KEY:
        try:
            t = claude_translation(quote)
            if t:
                return t, "Unofficial English (Claude; numbers checked against the source)"
        except Exception:  # noqa: BLE001 — any API problem falls back to the free key facts
            pass
    kf = key_facts(quote)
    return kf, "Key facts in English (unofficial)"


PAGES = ["Overview", "Drivers", "Credit memo", "Policy Q&A", "Analyst", "Audit & overrides"]
PAGE = st.segmented_control("Section", PAGES, default="Overview", key="page", label_visibility="collapsed") \
    or "Overview"

# ---------------------------------------------------------------- overview
if PAGE == "Overview":
    band = F["decision_band"].value
    reasons = [ui.RULE_LABEL.get(x, x) for x in RULES["hard_stops"] + RULES["strict_rules"]]
    if F["interval_crosses_breakeven"].value == "yes":
        reasons.append("PD range crosses the break-even PD")
    st.markdown(ui.strip([
        ui.decision_card(band, F["model_band"].value, reasons),
        ui.card("Financial PD", F["pd_fin"].render(), "Real-data model (bankruptcy proxy)"),
        ui.card("Facility PD", F["pd_facility"].render(),
                f'{F["pd_facility_low"].render()} – {F["pd_facility_high"].render()} range '
                + ui.pill("SYNTHETIC", "syn")),
        ui.card("Break-even PD*", F["pd_breakeven"].render(), f'Approve below {F["pd_approve_threshold"].render()}'),
    ], [1.6, 1, 1, 1]), unsafe_allow_html=True)
    st.markdown(ui.section("Where the PD sits"), unsafe_allow_html=True)
    st.altair_chart(ui.pd_chart(F["pd_facility"].value, F["pd_facility_low"].value, F["pd_facility_high"].value,
                                F["pd_approve_threshold"].value, F["pd_breakeven"].value, F["pd_fin"].value),
                    use_container_width=True)
    st.caption("Hover the markers for exact values. Coloured zones are the decision bands from cost logic.")
    st.markdown(ui.section("Rules and regulatory checks"), unsafe_allow_html=True)
    hs = "".join(ui.pill(ui.RULE_LABEL.get(x, x), "bad") for x in RULES["hard_stops"]) or ui.pill("None", "ok")
    sr = "".join(ui.pill(ui.RULE_LABEL.get(x, x), "warn") for x in RULES["strict_rules"]) or ui.pill("None", "ok")
    cells = [ui.cell("Hard stops", hs + '<div class="vc-kpi-sub">Block any loosening override</div>'),
             ui.cell("Tightening rules", sr + '<div class="vc-kpi-sub">Financial PD can only tighten, never decline'
                                              '</div>')]
    dp = debt_and_provision(case)
    if dp:
        dg, pv = dp[0], dp[1]
        g_ = dg.fact("debt_group").value
        cells.append(ui.cell("Debt group · Circular 31/2024",
                             f'<div style="font-size:1.15rem; font-weight:650; display:flex; align-items:center;'
                             f' gap:.45rem"><span class="vc-dot" style="background:'
                             f'{"#16A34A" if g_ == 1 else "#D97706" if g_ == 2 else "#DC2626"}"></span>'
                             f'{ui.esc(dg.fact("debt_group_name").value)}</div><div class="vc-kpi-sub">Provision '
                             f'{pv.fact("provision_total").render()} (Decree 86/2024 Art. 4, 7)</div>'))
    st.markdown(ui.strip(cells), unsafe_allow_html=True)

    st.markdown(ui.section("Scenario simulator"), unsafe_allow_html=True)
    st.caption("Change the deal and see the decision move. A copy of the case is re-scored; the case itself and "
               "the audit log are untouched.")
    s1, s2, s3 = st.columns(3)
    mult = s1.select_slider("Requested amount", [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0], value=1.0,
                            format_func=lambda x: f"{x:g}× (USD {fac.get('amount', 0) * x:,.0f}k)")
    coll_opts = ["none", "real_estate", "receivables", "cash"]
    cur_coll = fac.get("collateral_type", "none")
    coll = s2.selectbox("Collateral", coll_opts, index=coll_opts.index(cur_coll) if cur_coll in coll_opts else 0,
                        format_func=lambda x: x.replace("_", " ").title())
    dpd0 = int((case.get("debt_status") or {}).get("days_past_due", 0))
    dpd = s3.slider("Existing loan: days past due", 0, 400, dpd0, step=10)
    changed = mult != 1.0 or coll != cur_coll or dpd != dpd0
    if changed:
        import copy
        sc = copy.deepcopy(case)
        sc["facility"]["amount"] = fac.get("amount", 0) * mult
        sc["facility"]["collateral_type"] = coll
        sc.setdefault("debt_status", {})["days_past_due"] = dpd
        R2 = score_case(sc, CFG, bundle())
        F2 = {f.id: f for f in R2.facts}
        dp2 = debt_and_provision(sc)
        r2 = R2.details["rules"]
        st.markdown(ui.strip([
            ui.decision_card(band, F["model_band"].value,
                             [ui.RULE_LABEL.get(x, x) for x in RULES["hard_stops"] + RULES["strict_rules"]], "Now"),
            ui.decision_card(F2["decision_band"].value, F2["model_band"].value,
                             [ui.RULE_LABEL.get(x, x) for x in r2["hard_stops"] + r2["strict_rules"]], "Scenario"),
        ]), unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        dpp = (F2["pd_facility"].value - F["pd_facility"].value) * 100
        m1.metric("Facility PD (SYNTHETIC)", F2["pd_facility"].render(),
                  f"{dpp:+.2f} pp" if abs(dpp) >= 0.005 else "unchanged",
                  delta_color="inverse" if abs(dpp) >= 0.005 else "off")
        if dp and dp2:
            m2.metric("Debt group", dp2[0].fact("debt_group_name").value.split(" (")[0],
                      "unchanged" if dp2[0].fact("debt_group").value == dp[0].fact("debt_group").value
                      else f"was {dp[0].fact('debt_group_name').value.split(' (')[0]}", delta_color="off")
            pv0, pv1 = dp[1].fact("provision_total").value, dp2[1].fact("provision_total").value
            m3.metric("Total provision", dp2[1].fact("provision_total").render(), f"USD {pv1 - pv0:+,.0f}k",
                      delta_color="inverse")
    else:
        st.caption("Adjust any control above to simulate a different deal.")

if PAGE == "Drivers":
    codes = E.details["codes"]
    view = st.segmented_control("View", ["By concept group", "By individual ratio"], default="By concept group",
                                key="drv_view", label_visibility="collapsed") or "By concept group"
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown(ui.section("What drives the financial PD"), unsafe_allow_html=True)
        if view == "By concept group":
            st.markdown(ui.driver_bars_html(codes), unsafe_allow_html=True)
            st.caption("Groups are used in memos because single ratios are unstable across model refits.")
        else:
            st.markdown(ui.ratio_bars_html(ratio_contributions(json.dumps(case)), case_values(case)),
                        unsafe_allow_html=True)
            st.caption("Top individual ratios by absolute contribution (TreeSHAP × Platt slope). Hover a bar for "
                       "the exact value.")
    with right:
        st.markdown(ui.section("In plain words"), unsafe_allow_html=True)
        items = []
        for c in codes:
            arrow = "▲ raises" if c["contribution_logit"] > 0 else "▼ lowers"
            colour = "#B42318" if c["contribution_logit"] > 0 else "#1B7F4B"
            lead = ui.FEATURE_LABEL.get(c["lead_feature"], c["lead_feature"])
            val = "" if c["lead_value"] is None else f" (value {c['lead_value']:.2f})"
            items.append(f'<b>{c["concept_group"].title()}</b> <span style="color:{colour}">{arrow} risk</span><br>'
                         f'<span class="vc-muted">led by {ui.esc(lead)}{ui.esc(val)}</span>')
        st.markdown(ui.rows(items), unsafe_allow_html=True)
    st.markdown(ui.section("Key ratios"), unsafe_allow_html=True)
    ratios = compute_ratios(case, CFG)
    st.dataframe(pd.DataFrame([{"Ratio": ui.FEATURE_LABEL.get(f.id.replace("ratio_", ""), f.description),
                                "Value": f.render()} for f in ratios.facts]), hide_index=True,
                 use_container_width=True)

if PAGE == "Credit memo":
    writers = ["Template (no API key)", "Error-prone mock LLM (watch the verifier)"]
    if HAS_KEY:
        writers.append("Claude (claude-opus-5-5)")
    a, b = st.columns([3, 1])
    w = a.radio("Writer", writers, horizontal=True)
    go = b.button("✍  Generate memo", type="primary", use_container_width=True)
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
        d1.download_button("⬇ Download .md", res.rendered, f"{case['case_id']}_memo.md", use_container_width=True)
        d2.download_button("⬇ Download JSON", memo_json(res), f"{case['case_id']}_memo.json",
                           use_container_width=True)
    else:
        st.caption("Generate a memo. Every number in it is a placeholder filled from the fact ledger, and the verifier "
                "(12 checks) must pass before anything is shown.")

# ---------------------------------------------------------------- policy Q&A
if PAGE == "Policy Q&A":
    st.markdown(ui.section("Ask the regulations"), unsafe_allow_html=True)
    st.caption("Circular 31/2024 (with its amendment Circular 37/2025), Decree 86/2024 and the sample credit "
               "policy. Ask in English or Vietnamese; answers quote the source verbatim or abstain.")
    examples = ["Which debt group is a loan that is 91 to 180 days past due classified in?",
                "What is the maximum collateral deduction rate for real estate?",
                "Can a decision be overridden from the decline band straight to the approve band?"]
    pick = st.pills("Try an example", examples, key="ex_pick")
    if pick and st.session_state.get("_last_ex") != pick:
        st.session_state["q"] = pick
        st.session_state["_last_ex"] = pick
    q = st.text_input("Your question", key="q", placeholder="e.g. What is the general provision rate?")
    if q:
        ans = qa().ask(q)
        if ans.abstained:
            st.warning("Not enough support in the loaded documents to answer this question.")
        for c in ans.citations:
            lang = ui.pill("original Vietnamese", "") if not c.chunk_id.startswith("SAMPLE_POLICY") else ui.pill(
                "sample policy", "syn")
            if not c.chunk_id.startswith("SAMPLE_POLICY"):
                table_label = ("Defined term (unofficial English)" if "structured_lookup:definition" in ans.flags
                               else "From the regulation's table (unofficial English; numbers checked)")
                en, how = (c.english, table_label) if c.english else english_for(c.quote)
                if en:
                    st.markdown(f'<div class="vc-en"><span class="vc-en-label">{ui.esc(how)}</span>'
                                f'{ui.esc(en)}</div>', unsafe_allow_html=True)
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
    st.markdown(ui.section("Analyst"), unsafe_allow_html=True)
    st.caption("Ask about the sample cases. The agent can only call read-only tools; its answer is verified like a "
               "memo. Without an API key a rule-based planner (not an LLM) answers.")
    hist = st.session_state.setdefault("chat", [])
    prompts = ["What if we reduce the facility for Borrower Gamma by 50%?", "Compare Alpha and Zeta",
               "Why is the PD of Borrower Epsilon high?"]
    chosen = st.pills("Try an example", prompts, key="ap_pick")
    if chosen and st.session_state.get("_last_ap") != chosen:
        st.session_state["ask"] = chosen
        st.session_state["_last_ap"] = chosen
    with st.form("ask_form", clear_on_submit=True):
        typed = st.text_input("Question", placeholder="Ask about a borrower, a what-if, or a policy…")
        sent = st.form_submit_button("Ask the analyst  →", type="primary")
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
        st.markdown(ui.section("Override the decision"), unsafe_allow_html=True)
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
            if st.form_submit_button("Submit override", type="primary", use_container_width=True):
                ov = Override(case["case_id"], cur, to, user, code, comment)
                try:
                    validate(ov, CFG, RULES["hard_stops"])
                    AUDIT.append("override", {**ov.as_dict(), "config_hash": config_hash(CFG)}, case["case_id"])
                    st.success("Override recorded in the audit log.")
                except OverrideRejected as ex:
                    AUDIT.append("override_rejected", {**ov.as_dict(), "reason": str(ex)}, case["case_id"])
                    st.error(f"Rejected: {ex}")
    with right:
        st.markdown(ui.section("Audit trail"), unsafe_allow_html=True)
        ok, msg = AUDIT.verify()
        n_all = len(AUDIT.records())
        st.markdown(ui.pill("Hash chain intact" if ok else f"Chain broken: {msg}", "ok" if ok else "bad")
                    + ui.pill(f"{n_all} records") + ui.pill(f"head {AUDIT.head()[:12]}"),
                    unsafe_allow_html=True)
        st.markdown('<div class="vc-banner"><span><b>Demo storage is temporary.</b> This log is a file on the demo '
                    'server and is wiped whenever the app restarts or goes to sleep. Download it to keep a copy; the '
                    'hash chain lets anyone check later that the copy is complete and unaltered. A production '
                    'deployment would write to append-only storage (a database without update/delete rights, or a '
                    'WORM bucket).</span></div>', unsafe_allow_html=True)
        dl, up = st.columns(2)
        with dl:
            st.download_button("Download full log (.jsonl)", AUDIT.export_text() or "",
                               file_name="vcmc_audit_log.jsonl", mime="application/x-ndjson",
                               use_container_width=True, disabled=n_all == 0)
        with up:
            f = st.file_uploader("Verify an exported log", type=["jsonl", "txt"])
        if f is not None:
            v_ok, v_msg, v_n, v_head = verify_text(f.getvalue().decode("utf-8", errors="replace"))
            if v_ok:
                st.success(f"Uploaded log verified: {v_n} records, chain intact, head {v_head[:12]}.")
            else:
                st.error(f"Uploaded log fails verification: {v_msg}.")
        recs = AUDIT.for_case(case["case_id"])
        if recs:
            st.dataframe(pd.DataFrame([{"#": x["seq"], "Time (UTC)": x["at"].replace("T", " ")[:19],
                                        "Event": x["event"].replace("_", " "), "Hash": x["hash"][:12]}
                                       for x in reversed(recs)]), hide_index=True, use_container_width=True)
        else:
            st.caption("No events for this case yet. Generating a memo or submitting an override adds entries.")
