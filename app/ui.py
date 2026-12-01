"""Presentation helpers for the Streamlit app: labels, CSS, cards, charts. No business logic here."""
from __future__ import annotations

import html
import re

import altair as alt
import pandas as pd

BAND_STYLE = {
    "approve": ("#1B7F4B", "#E6F4EC", "Approve"),
    "refer": ("#A15C00", "#FFF4E0", "Refer to credit officer"),
    "decline": ("#B42318", "#FDECEA", "Decline"),
}
from vcmc.labels import FEATURE_LABEL  # noqa: E402,F401

RULE_LABEL = {
    "hard_stop:tax_enforcement_36m": "Tax enforcement in last 36 months",
    "hard_stop:tax_arrears_36m": "Tax arrears in last 36 months",
    "hard_stop:related_party_bad_count": "Related party with bad debt",
    "hard_stop:debt_group": "Existing loan in debt group 3+",
    "strict:fin_weak_and_large_facility": "Financially weak + large facility",
    "strict:fin_weak_and_new_to_bank": "Financially weak + new to bank",
    "strict:fin_weak_and_multiple_prior_facilities": "Financially weak + several prior facilities",
}
SECTOR = {"A": "Agriculture", "B": "Mining", "C": "Construction", "D": "Manufacturing",
          "E": "Transport & utilities", "F": "Wholesale", "G": "Retail", "H": "Finance & real estate",
          "I": "Services", "J": "Public administration"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root {--ink:#0F172A; --muted:#64748B; --line:#E5E7EB; --soft:#F8FAFC; --accent:#1E3A5F;}
.stApp, .stMarkdown, .stMarkdown p, .stButton p, [data-testid="stWidgetLabel"] p, input, textarea,
.vc-hero h1, .vc-doc h2 {font-family: Inter, -apple-system, "Segoe UI", Roboto, sans-serif;}
[data-testid="stIconMaterial"], .material-symbols-rounded {font-family: "Material Symbols Rounded" !important;}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {background:#FFFFFF;}
.block-container {padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1200px;}
h1, h2, h3, h4 {letter-spacing: -0.015em; color:var(--ink);}
/* ---------- header: plain type, stats as a hairline strip (no boxes) */
.vc-hero {margin: 0 0 1rem 0;}
.vc-eyebrow {font-size:.74rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; color:var(--muted);}
.vc-hero h1 {font-size:1.9rem; font-weight:700; margin:.15rem 0 .35rem 0; color:var(--ink);}
.vc-hero p {color:var(--muted); margin:0 0 1rem 0; font-size:.98rem; max-width:720px; line-height:1.55;}
.vc-stats {display:flex; flex-wrap:wrap; border-top:1px solid var(--line); border-bottom:1px solid var(--line);}
.vc-stat {padding:.75rem 1.4rem .75rem 0; margin-right:1.4rem; border-right:1px solid var(--line);}
.vc-stat:last-child {border-right:none;}
.vc-stat b {display:block; font-size:1.25rem; font-weight:700; color:var(--ink); line-height:1.2;}
.vc-stat span {font-size:.78rem; color:var(--muted);}
.vc-banner {color:#92400E; font-size:.85rem; margin:.7rem 0 1.1rem 0; display:flex; gap:.5rem; align-items:baseline;}
.vc-banner:before {content:""; width:7px; height:7px; border-radius:50%; background:#F59E0B; flex:none;
  transform:translateY(-1px);}
/* ---------- status labels: flat tint, no border */
.vc-pill {display:inline-block; padding:.12rem .5rem; border-radius:4px; font-size:.74rem; font-weight:600;
          background:#F1F5F9; color:#334155; margin:0 .3rem .3rem 0; white-space:nowrap;}
.vc-pill.syn {background:#F3F0FF; color:#5B3FA8;}
.vc-pill.warn {background:#FEF3C7; color:#92400E;}
.vc-pill.bad {background:#FEE2E2; color:#991B1B;}
.vc-pill.ok {background:#DCFCE7; color:#166534;}
/* ---------- hairline strip: cells divided by 1px lines (Stripe / Vercel style) */
.vc-strip {display:grid; border-top:1px solid var(--line); border-bottom:1px solid var(--line); margin:.2rem 0 .6rem 0;}
.vc-cell {padding:1rem 1.2rem 1rem 1.2rem; border-left:1px solid var(--line); min-width:0;}
.vc-cell:first-child {border-left:none; padding-left:0;}
.vc-cell h4 {margin:0 0 .45rem 0; font-size:.74rem; font-weight:600; text-transform:uppercase; letter-spacing:.07em;
             color:var(--muted);}
.vc-kpi {font-size:1.9rem; font-weight:700; color:var(--ink); line-height:1.1; letter-spacing:-.02em;}
.vc-kpi-sub {font-size:.82rem; color:var(--muted); margin-top:.35rem; line-height:1.45;}
.vc-band {font-size:1.7rem; font-weight:700; display:flex; align-items:center; gap:.55rem; letter-spacing:-.02em;}
.vc-dot {display:inline-block; width:.62rem; height:.62rem; border-radius:50%; flex:none;}
.vc-why {font-size:.86rem; color:#334155; margin-top:.45rem; line-height:1.5;}
/* ---------- section titles: weight + a hairline above, no coloured bar */
.vc-section {font-size:1.02rem; font-weight:650; color:var(--ink); margin:1.6rem 0 .6rem 0; padding-top:1rem;
             border-top:1px solid var(--line);}
.vc-list {border-top:1px solid var(--line);}
.vc-row {padding:.7rem 0; border-bottom:1px solid var(--line); font-size:.92rem; color:var(--ink);}
.vc-quote {border-left:2px solid #CBD5E1; padding:.2rem 0 .2rem 1rem; color:var(--ink); font-size:.98rem;
           margin:.5rem 0; line-height:1.6;}
.vc-en {font-size:1.02rem; color:var(--ink); font-weight:600; margin:.6rem 0 .3rem 0; line-height:1.5;}
.vc-en-label {display:block; font-size:.72rem; font-weight:600; letter-spacing:.07em; text-transform:uppercase;
  color:var(--muted); margin-bottom:.15rem;}
.vc-source {font-size:.82rem; color:var(--muted); margin-bottom:.9rem; padding-left:1.1rem;}
/* ---------- memo: a document, not a card */
.vc-doc {max-width:780px; font-size:.97rem; line-height:1.7; color:#1E293B; padding:.4rem 0 1rem 0;}
.vc-doc h2 {font-size:1.45rem !important; font-weight:700; margin:.25rem 0 .2rem 0 !important; color:var(--ink);}
.vc-doc h3 {font-size:.76rem; font-weight:600; text-transform:uppercase; letter-spacing:.08em; color:var(--muted);
            border-top:1px solid var(--line); padding-top:.9rem; margin:1.4rem 0 .45rem 0;}
.vc-doc .meta {color:var(--muted); font-size:.8rem;}
.vc-doc ul {padding-left:1.1rem;} .vc-doc li {margin-bottom:.3rem; font-size:.85rem; color:#475569;}
.vc-muted {color:var(--muted); font-size:.85rem;}
.vc-delta-up {color:#B42318; font-weight:700;} .vc-delta-down {color:#1B7F4B; font-weight:700;}
/* ---------- buttons: flat; primary = solid ink, secondary = hairline */
.stButton > button, [data-testid="stFormSubmitButton"] > button, [data-testid="stDownloadButton"] > button {
  border-radius:6px !important; font-weight:600 !important; padding:.5rem 1rem !important;
  border:1px solid #D1D5DB !important; background:#FFFFFF !important; color:var(--ink) !important;
  box-shadow:none !important; transition: background .12s ease, border-color .12s ease !important;}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover,
[data-testid="stDownloadButton"] > button:hover {background:#F9FAFB !important; border-color:#9CA3AF !important;}
button[kind="primary"], button[kind="primaryFormSubmit"] {background:#111827 !important; color:#fff !important;
  border:1px solid #111827 !important;}
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {background:#1F2937 !important;
  border-color:#1F2937 !important;}
button[kind="primary"] p, button[kind="primaryFormSubmit"] p {color:#fff !important;}
/* ---------- page navigation: underlined tabs */
div[data-testid="stButtonGroup"] {border-bottom:1px solid var(--line); margin:.2rem 0 1.2rem 0; width:100%;
  gap:0 !important;}
button[kind="segmented_control"], button[kind="segmented_controlActive"] {background:transparent !important;
  border:none !important; border-radius:0 !important; border-bottom:2px solid transparent !important;
  padding:.55rem .9rem !important; margin-bottom:-1px; box-shadow:none !important;}
button[kind="segmented_control"]:hover {border-bottom-color:#CBD5E1 !important;}
button[kind="segmented_controlActive"] {border-bottom-color:var(--ink) !important;}
button[kind="segmented_control"] p {color:var(--muted) !important; font-weight:500; font-size:.92rem;}
button[kind="segmented_controlActive"] p {color:var(--ink) !important; font-weight:600; font-size:.92rem;}
/* ---------- example chips */
button[kind="pills"], button[kind="pillsActive"] {border-radius:999px !important; padding:.3rem .85rem !important;
  border:1px solid var(--line) !important; background:#fff !important; box-shadow:none !important;}
button[kind="pills"]:hover {background:var(--soft) !important; border-color:#CBD5E1 !important;}
button[kind="pillsActive"] {background:#111827 !important; border-color:#111827 !important;}
button[kind="pillsActive"] p {color:#fff !important;}
/* ---------- sidebar */
[data-testid="stSidebar"] {background:#FAFAFA; border-right:1px solid var(--line);}
[data-testid="stSidebar"] .stMarkdown p {font-size:.88rem;}
[data-testid="stSidebar"] h3 {font-size:.76rem !important; font-weight:600; text-transform:uppercase;
  letter-spacing:.08em; color:var(--muted) !important;}
.vc-legend {font-size:.78rem; color:var(--muted); display:flex; gap:.9rem; margin:-.2rem 0 .6rem 0;}
.vc-legend span {display:inline-flex; align-items:center; gap:.35rem;}
div[data-testid="stMetric"] {padding:.2rem 0;}
[data-testid="stForm"] {border:none !important; padding:0 !important;}
div[data-testid="stExpander"] details {border:1px solid var(--line) !important; border-radius:6px !important;}
</style>
"""


def esc(s) -> str:
    return html.escape(str(s))


def pill(text: str, kind: str = "") -> str:
    return f'<span class="vc-pill {kind}">{esc(text)}</span>'


def card(title: str, value: str, sub: str = "", extra: str = "", accent: str = "") -> str:
    """One cell of a hairline strip: label, big number, note. `accent` (optional) colours a small dot."""
    dot = f'<span class="vc-dot" style="background:{accent}; margin-right:.45rem"></span>' if accent else ""
    return (f'<div class="vc-cell"><h4>{esc(title)}</h4><div class="vc-kpi" style="display:flex;'
            f' align-items:center">{dot}{esc(value)}</div><div class="vc-kpi-sub">{sub}</div>{extra}</div>')


def cell(title: str, body: str) -> str:
    return f'<div class="vc-cell"><h4>{esc(title)}</h4>{body}</div>'


def strip(cells: list[str], widths: list[float] | None = None) -> str:
    """Cells side by side, divided by 1px hairlines; no boxes, no rounded borders."""
    cols = " ".join(f"{w}fr" for w in (widths or [1] * len(cells)))
    return f'<div class="vc-strip" style="grid-template-columns:{cols}">{"".join(cells)}</div>'


def rows(items: list[str]) -> str:
    """A plain list separated by hairlines."""
    return '<div class="vc-list">' + "".join(f'<div class="vc-row">{x}</div>' for x in items) + "</div>"


def section(title: str) -> str:
    return f'<div class="vc-section">{esc(title)}</div>'


def hero(stats: list[tuple[str, str]]) -> str:
    chips = "".join(f'<div class="vc-stat"><b>{esc(v)}</b><span>{esc(k)}</span></div>' for k, v in stats)
    return ('<div class="vc-hero"><div class="vc-eyebrow">Credit decision support · demo</div>'
            '<h1>Verifiable Credit Memo Copilot</h1>'
            '<p>Corporate credit scoring, policy look-up and credit memos in which every number is traced to a '
            'deterministic tool and checked by a verifier before anyone sees it.</p>'
            f'<div class="vc-stats">{chips}</div></div>')


def decision_card(band: str, model_band: str, reasons: list[str], title: str = "Recommended decision") -> str:
    """Decision as a strip cell: coloured dot + coloured band name, reasons as plain text."""
    fg, _, label = BAND_STYLE[band]
    why = " · ".join(esc(r) for r in reasons) if reasons else "Cost-based band; no rule changed it."
    changed = f" · model band {esc(model_band)}" if model_band != band else ""
    return (f'<div class="vc-cell"><h4>{esc(title)}{changed}</h4>'
            f'<div class="vc-band" style="color:{fg}"><span class="vc-dot" style="background:{fg}"></span>{label}</div>'
            f'<div class="vc-why">{why}</div></div>')


def pd_chart(pd_pt: float, lo: float, hi: float, approve_below: float, pd_star: float,
             fin_pd: float | None = None) -> alt.LayerChart:
    """PD range against the decision thresholds, with coloured zones."""
    top = min(max(hi, pd_star) * 1.35, 1.0)
    zones = pd.DataFrame([
        {"x0": 0, "x1": approve_below, "zone": "Approve"},
        {"x0": approve_below, "x1": pd_star, "zone": "Refer"},
        {"x0": pd_star, "x1": top, "zone": "Decline"},
    ])
    scale = alt.Scale(domain=["Approve", "Refer", "Decline"], range=["#E6F4EC", "#FFF4E0", "#FDECEA"])
    x = alt.X("x0:Q", title="Probability of default (%)", scale=alt.Scale(domain=[0, top * 100], nice=False))
    base_zones = alt.Chart(zones.assign(x0=zones.x0 * 100, x1=zones.x1 * 100)).mark_rect(opacity=1).encode(
        x=x, x2="x1:Q", color=alt.Color("zone:N", scale=scale, legend=alt.Legend(orient="top", title=None)))
    rules = pd.DataFrame([{"x": approve_below * 100, "t": f"Approve below {approve_below:.2%}", "row": 2},
                          {"x": pd_star * 100, "t": f"Break-even PD* {pd_star:.2%}", "row": 16}])
    r = alt.Chart(rules).mark_rule(color="#7A8BA3", strokeDash=[4, 3]).encode(x="x:Q")
    txt = dict(align="left", dx=4, baseline="top", fontSize=11, color="#41536B")
    rt = (alt.Chart(rules.iloc[[0]]).mark_text(**txt).encode(x="x:Q", y=alt.value(2), text="t:N")
          + alt.Chart(rules.iloc[[1]]).mark_text(**txt).encode(x="x:Q", y=alt.value(17), text="t:N"))
    rows = [{"lo": lo * 100, "hi": hi * 100, "pt": pd_pt * 100, "y": "Facility PD (SYNTHETIC)"}]
    if fin_pd is not None:
        rows.append({"lo": fin_pd * 100, "hi": fin_pd * 100, "pt": fin_pd * 100, "y": "Financial PD (real model)"})
    d = pd.DataFrame(rows)
    y = alt.Y("y:N", title=None, sort=None, scale=alt.Scale(paddingInner=0.6, paddingOuter=0.5),
              axis=alt.Axis(labelFontSize=12, labelLimit=220, labelPadding=8))
    bar = alt.Chart(d).mark_rule(strokeWidth=10, color="#1F4E79", opacity=.35).encode(x="lo:Q", x2="hi:Q", y=y)
    pt = alt.Chart(d).mark_point(filled=True, size=140, color="#1F4E79").encode(
        x="pt:Q", y=y, tooltip=[alt.Tooltip("pt:Q", title="PD %", format=".2f"),
                               alt.Tooltip("lo:Q", title="low %", format=".2f"),
                               alt.Tooltip("hi:Q", title="high %", format=".2f")])
    return (base_zones + r + rt + bar + pt).properties(height=210).configure_view(stroke=None).configure_axis(
        grid=False, labelColor="#41536B", titleColor="#41536B")


def driver_chart(codes: list[dict]) -> alt.Chart:
    d = pd.DataFrame([{"Group": c["concept_group"].title(),
                       "lead": FEATURE_LABEL.get(c["lead_feature"], c["lead_feature"]),
                       "value": c["contribution_logit"],
                       "effect": "Raises risk" if c["contribution_logit"] > 0 else "Lowers risk"} for c in codes])
    return alt.Chart(d).mark_bar(cornerRadius=4).encode(
        x=alt.X("value:Q", title="Contribution to financial log-odds"),
        y=alt.Y("Group:N", sort=None, title=None, scale=alt.Scale(paddingInner=0.35),
                axis=alt.Axis(labelFontSize=12, labelPadding=8)),
        color=alt.Color("effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                    range=["#D9534F", "#2E8B57"]), legend=alt.Legend(
            orient="top", title=None)),
        tooltip=["Group", "lead", alt.Tooltip("value:Q", format="+.2f")],
    ).properties(height=max(120, 46 * len(d)), width=520).configure_view(stroke=None)


def memo_html(markdown: str, title: str, meta: str) -> str:
    """Render the verified memo markdown (## headings, paragraphs, '- ' source lines) as a document."""
    out = [f'<div class="vc-doc"><div class="meta">{esc(meta)}</div><h2>{esc(title)}</h2>']
    in_list = False
    for line in markdown.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("> "):
            out.append(f'<div class="vc-banner"><span>{esc(s[2:].replace("**", ""))}</span></div>')
        elif s.startswith("## "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{esc(s[3:])}</h3>")
        elif s.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{esc(s[2:])}</li>")
        else:
            txt = esc(s)
            txt = re.sub(r"\(SYNTHETIC\)", '<span class="vc-pill syn" style="font-size:.65rem">SYNTHETIC</span>',
                         txt)
            out.append(f"<p>{txt}</p>")
    if in_list:
        out.append("</ul>")
    out.append("</div>")
    return "".join(out)


def driver_bars_html(codes: list[dict]) -> str:
    """Diverging bars around zero, drawn in plain HTML (robust inside hidden Streamlit tabs)."""
    if not codes:
        return ""
    m = max(abs(c["contribution_logit"]) for c in codes) or 1.0
    rows = []
    for c in codes:
        v = c["contribution_logit"]
        w = 46 * abs(v) / m
        up = v > 0
        color = "#D9534F" if up else "#2E8B57"
        bar = (f'<div style="position:absolute; top:6px; height:18px; border-radius:2px; background:{color};'
               f'{"left:50%" if up else f"left:{50 - w:.1f}%"}; width:{w:.1f}%"></div>')
        lead = FEATURE_LABEL.get(c["lead_feature"], c["lead_feature"])
        rows.append(
            f'<div style="display:flex; align-items:center; gap:.8rem; margin:.35rem 0">'
            f'<div style="width:120px; font-weight:600; color:#14213D; font-size:.9rem">'
            f'{esc(c["concept_group"].title())}</div>'
            f'<div style="position:relative; flex:1; height:30px; background:#F3F4F6; border-radius:2px">'
            f'<div style="position:absolute; left:50%; top:0; bottom:0; width:1px; background:#B8C4D6"></div>{bar}'
            f'</div><div style="width:150px; font-size:.82rem; color:#41536B">{v:+.2f} · {esc(lead)}</div></div>')
    legend = (f'<div class="vc-muted" style="margin-top:.4rem">{pill("Raises risk", "bad")}'
              f'{pill("Lowers risk", "ok")} Contribution to the financial log-odds</div>')
    return "<div>" + "".join(rows) + legend + "</div>"


def ratio_bars_html(contrib: dict, values: dict) -> str:
    """Top individual ratio contributions as diverging HTML bars with hover tooltips."""
    if not contrib:
        return ""
    m = max(abs(v) for v in contrib.values()) or 1.0
    rows = []
    for name, v in contrib.items():
        w = 46 * abs(v) / m
        up = v > 0
        color = "#D9534F" if up else "#2E8B57"
        raw = values.get(name)
        raw_txt = "n/a" if raw is None or raw != raw else f"{raw:.3g}"
        tip = f"{FEATURE_LABEL.get(name, name)}: value {raw_txt}, contribution {v:+.3f}"
        rows.append(
            f'<div title="{esc(tip)}" style="display:flex; align-items:center; gap:.8rem; margin:.3rem 0">'
            f'<div style="width:190px; font-size:.86rem; color:#14213D">{esc(FEATURE_LABEL.get(name, name))}</div>'
            f'<div style="position:relative; flex:1; height:24px; background:#F3F4F6; border-radius:2px">'
            f'<div style="position:absolute; left:50%; top:0; bottom:0; width:1px; background:#B8C4D6"></div>'
            f'<div style="position:absolute; top:4px; height:16px; border-radius:2px; background:{color};'
            f'{"left:50%" if up else f"left:{50 - w:.1f}%"}; width:{w:.1f}%"></div></div>'
            f'<div style="width:110px; font-size:.8rem; color:#41536B">{v:+.2f} · {esc(raw_txt)}</div></div>')
    return "<div>" + "".join(rows) + "</div>"
