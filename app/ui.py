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
.block-container {padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1250px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.vc-header {display:flex; align-items:flex-end; justify-content:space-between; gap:1rem; margin-bottom:.4rem;}
.vc-title {font-size:1.65rem; font-weight:700; color:#14213D; margin:0;}
.vc-sub {color:#5B6B82; font-size:.95rem; margin-top:.15rem;}
.vc-pill {display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.75rem; font-weight:600;
          border:1px solid #D5DEEA; background:#fff; color:#41536B; margin-right:.35rem; white-space:nowrap;}
.vc-pill.syn {background:#F3EEFF; color:#5B3FA8; border-color:#DCD0FA;}
.vc-pill.warn {background:#FFF4E0; color:#8A4B00; border-color:#F5D9A8;}
.vc-pill.bad {background:#FDECEA; color:#9B1C12; border-color:#F5C2BC;}
.vc-pill.ok {background:#E6F4EC; color:#155E39; border-color:#BFE3CD;}
.vc-banner {background:#FFF8E6; border:1px solid #F2DDA4; color:#6B4E00; padding:.55rem .9rem; border-radius:10px;
            font-size:.85rem; margin:.4rem 0 1rem 0;}
.vc-card {background:#fff; border:1px solid #E1E8F0; border-radius:14px; padding:1rem 1.15rem;
          box-shadow:0 1px 2px rgba(16,24,40,.04); min-height:148px;}
.vc-card h4 {margin:0 0 .35rem 0; font-size:.8rem; text-transform:uppercase; letter-spacing:.05em; color:#5B6B82;}
.vc-kpi {font-size:1.7rem; font-weight:700; color:#14213D; line-height:1.15;}
.vc-kpi-sub {font-size:.8rem; color:#6B7A90; margin-top:.2rem;}
.vc-decision {border-radius:16px; padding:1.1rem 1.3rem; border:1px solid; display:flex; flex-direction:column;
              gap:.35rem; min-height:148px;}
.vc-decision .label {font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; opacity:.85;}
.vc-decision .band {font-size:1.6rem; font-weight:750;}
.vc-decision .why {font-size:.9rem;}
.vc-quote {border-left:4px solid #1F4E79; background:#fff; padding:.8rem 1rem; border-radius:0 10px 10px 0;
           color:#14213D; font-size:.95rem; margin:.4rem 0;}
.vc-source {font-size:.82rem; color:#41536B; margin-bottom:.8rem;}
.vc-doc {background:#fff; border:1px solid #E1E8F0; border-radius:14px; padding:1.6rem 2rem;
         box-shadow:0 2px 8px rgba(16,24,40,.06); font-size:.96rem; line-height:1.6; color:#1D2939;}
.vc-doc h3 {font-size:1.02rem; color:#1F4E79; border-bottom:1px solid #EAF0F7; padding-bottom:.25rem;
            margin:1.1rem 0 .5rem 0;}
.vc-doc .meta {color:#6B7A90; font-size:.82rem;}
.vc-doc ul {padding-left:1.1rem;} .vc-doc li {margin-bottom:.35rem; font-size:.86rem; color:#41536B;}
.vc-muted {color:#6B7A90; font-size:.85rem;}
[data-testid="stSidebar"] {background:#FFFFFF; border-right:1px solid #E1E8F0;}
div[data-testid="stTabs"] button p {font-size:.95rem; font-weight:600;}
div[data-testid="stButtonGroup"] {margin:.2rem 0 1.1rem 0;}
div[data-testid="stButtonGroup"] button {padding:.45rem 1rem;}
div[data-testid="stButtonGroup"] button p {font-weight:600; font-size:.92rem;}
</style>
"""


def esc(s) -> str:
    return html.escape(str(s))


def pill(text: str, kind: str = "") -> str:
    return f'<span class="vc-pill {kind}">{esc(text)}</span>'


def card(title: str, value: str, sub: str = "", extra: str = "") -> str:
    return (f'<div class="vc-card"><h4>{esc(title)}</h4><div class="vc-kpi">{esc(value)}</div>'
            f'<div class="vc-kpi-sub">{sub}</div>{extra}</div>')


def decision_card(band: str, model_band: str, reasons: list[str]) -> str:
    fg, bg, label = BAND_STYLE[band]
    why = " · ".join(esc(r) for r in reasons) if reasons else "Cost-based band; no rule changed it."
    changed = f" (model band: {esc(model_band)})" if model_band != band else ""
    return (f'<div class="vc-decision" style="background:{bg}; border-color:{fg}33; color:{fg}">'
            f'<div class="label">Recommended decision{changed}</div><div class="band">{label}</div>'
            f'<div class="why" style="color:#1D2939">{why}</div></div>')


def pd_chart(pd_pt: float, lo: float, hi: float, approve_below: float, pd_star: float,
             fin_pd: float | None = None) -> alt.LayerChart:
    """PD range against the decision thresholds, with coloured zones."""
    top = max(hi, pd_star) * 1.35
    zones = pd.DataFrame([
        {"x0": 0, "x1": approve_below, "zone": "Approve"},
        {"x0": approve_below, "x1": pd_star, "zone": "Refer"},
        {"x0": pd_star, "x1": top, "zone": "Decline"},
    ])
    scale = alt.Scale(domain=["Approve", "Refer", "Decline"], range=["#E6F4EC", "#FFF4E0", "#FDECEA"])
    x = alt.X("x0:Q", title="Probability of default (%)", scale=alt.Scale(domain=[0, top * 100], nice=False))
    base_zones = alt.Chart(zones.assign(x0=zones.x0 * 100, x1=zones.x1 * 100)).mark_rect(opacity=1).encode(
        x=x, x2="x1:Q", color=alt.Color("zone:N", scale=scale, legend=alt.Legend(orient="top", title=None)))
    rules = pd.DataFrame([{"x": approve_below * 100, "t": f"Approve below {approve_below:.2%}"},
                          {"x": pd_star * 100, "t": f"Break-even PD* {pd_star:.2%}"}])
    r = alt.Chart(rules).mark_rule(color="#7A8BA3", strokeDash=[4, 3]).encode(x="x:Q")
    rt = alt.Chart(rules).mark_text(align="left", dx=4, baseline="top", fontSize=11, color="#41536B").encode(
        x="x:Q", y=alt.value(2), text="t:N")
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
    out = [f'<div class="vc-doc"><div class="meta">{esc(meta)}</div>'
           f'<h2 style="margin:.2rem 0 .6rem 0; font-size:1.35rem; color:#14213D">{esc(title)}</h2>']
    in_list = False
    for line in markdown.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("> "):
            out.append(f'<div class="vc-banner">{esc(s[2:].replace("**", ""))}</div>')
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
        bar = (f'<div style="position:absolute; top:6px; height:18px; border-radius:4px; background:{color};'
               f'{"left:50%" if up else f"left:{50 - w:.1f}%"}; width:{w:.1f}%"></div>')
        lead = FEATURE_LABEL.get(c["lead_feature"], c["lead_feature"])
        rows.append(
            f'<div style="display:flex; align-items:center; gap:.8rem; margin:.35rem 0">'
            f'<div style="width:120px; font-weight:600; color:#14213D; font-size:.9rem">'
            f'{esc(c["concept_group"].title())}</div>'
            f'<div style="position:relative; flex:1; height:30px; background:#F6F8FB; border-radius:6px">'
            f'<div style="position:absolute; left:50%; top:0; bottom:0; width:1px; background:#B8C4D6"></div>{bar}'
            f'</div><div style="width:150px; font-size:.82rem; color:#41536B">{v:+.2f} · {esc(lead)}</div></div>')
    legend = (f'<div class="vc-muted" style="margin-top:.4rem">{pill("Raises risk", "bad")}'
              f'{pill("Lowers risk", "ok")} Contribution to the financial log-odds</div>')
    return '<div class="vc-card">' + "".join(rows) + legend + "</div>"
