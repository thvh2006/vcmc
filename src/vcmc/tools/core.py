"""Deterministic tools (plan §8.1). Pure functions: same inputs -> same facts. No tool writes anything."""
from __future__ import annotations

import pickle
from functools import lru_cache

import numpy as np

from vcmc.config import ROOT, config_hash, load_config
from vcmc.data.us_features import FEATURES_US
from vcmc.decision.bands import band, params_from_config
from vcmc.decision.rules import apply_rules
from vcmc.labels import FEATURE_LABEL
from vcmc.models.explain import calibrate_contributions, contributions, group_reason_codes
from vcmc.tools.case import feature_row, validate_case
from vcmc.tools.debt_classification import classify_debt_group
from vcmc.tools.facts import Fact, ToolResult
from vcmc.tools.provisioning import estimate_provision

RISK_LEVEL = {"approve": "low", "refer": "moderate", "decline": "high"}


@lru_cache(maxsize=1)
def load_bundle(path: str | None = None):
    p = path or str(ROOT / "artifacts" / "production" / "bundle.pkl")
    with open(p, "rb") as f:  # trusted: built by eval.build_production
        return pickle.load(f)


def _version(name: str, cfg: dict) -> str:
    return f"{name}@cfg-{config_hash(cfg)}"


def compute_ratios(case: dict, cfg: dict | None = None) -> ToolResult:
    cfg = cfg or load_config()
    v = _version("compute_ratios", cfg)
    row = feature_row(case).iloc[0]
    show = ["liab_to_assets", "current_ratio", "quick_ratio", "roa", "net_margin", "ebitda_to_liab",
            "mv_equity_to_liab", "revenue_growth"]
    facts = [Fact(f"ratio_{k}", None if np.isnan(row[k]) else float(row[k]),
                  "percent_rate" if k in ("roa", "net_margin", "revenue_growth") else "ratio",
                  "compute_ratios", v, k) for k in show]
    facts.append(Fact("total_assets", float(case["financials"]["current"]["total_assets"]), "money_usd_k",
                      "compute_ratios", v, "Total assets"))
    facts.append(Fact("revenue", float(case["financials"]["current"]["revenue"]), "money_usd_k",
                      "compute_ratios", v, "Revenue"))
    return ToolResult("compute_ratios", facts, [], {"row": row[FEATURES_US].to_dict()})


def score_case(case: dict, cfg: dict | None = None, bundle=None) -> ToolResult:
    cfg = cfg or load_config()
    errs = validate_case(case)
    if errs:
        raise ValueError("; ".join(errs))
    b = bundle or load_bundle()
    v = _version("score_case", cfg)
    q = tuple(cfg["decision"]["uncertainty"]["interval"])
    X = feature_row(case)
    pd_fin = float(b.fin.predict_pd(X)[0])
    f_lo, f_hi = (float(a[0]) for a in b.fin.predict_interval(X, q))
    pr = b.facility.predict(X).iloc[0]
    p = float(pr["pd_facility"])
    lo, hi = (float(a[0]) for a in b.facility.predict_interval(X, q))
    lo, hi = min(lo, p), max(hi, p)
    params = params_from_config(cfg)
    bd = band(p, params, lo, hi)
    debt = case.get("debt_status")
    debt_group = None
    if debt:
        debt_group = int(classify_debt_group(**debt).fact("debt_group").value)
    rule_case = {**X.iloc[0].to_dict(), "debt_group": debt_group}
    rules = apply_rules(bd["band"], rule_case, pd_fin, b.thresholds, cfg)
    T = "score_case"
    facts = [
        Fact("pd_fin", pd_fin, "probability", T, v, "Financial PD (bankruptcy proxy, real-data model)"),
        Fact("pd_fin_low", min(f_lo, pd_fin), "probability", T, v, "Financial PD, 10th percentile"),
        Fact("pd_fin_high", max(f_hi, pd_fin), "probability", T, v, "Financial PD, 90th percentile"),
        Fact("fin_weak_flag", "yes" if rules["fin_weak"] else "no", "label", T, v,
             "Financial PD at or above the KS cut-off"),
        Fact("pd_nonfin", float(pr["pd_nonfin"]), "probability", T, v, "Non-financial PD (SYNTHETIC model)", True),
        Fact("pd_facility", p, "probability", T, v, "Facility PD (SYNTHETIC two-tier model)", True),
        Fact("pd_facility_low", lo, "probability", T, v, "Facility PD, 10th percentile", True),
        Fact("pd_facility_high", hi, "probability", T, v, "Facility PD, 90th percentile", True),
        Fact("pd_breakeven", params.pd_star, "probability", T, v, "Break-even PD* = m / (m + LGD)"),
        Fact("pd_approve_threshold", params.approve_below, "probability", T, v, "Approve threshold"),
        Fact("pd_vs_breakeven", bd["pd_vs_breakeven"], "label", T, v, "Facility PD above/below break-even"),
        Fact("interval_crosses_breakeven", "yes" if bd["interval_crosses_breakeven"] else "no", "label", T, v,
             "Whether the PD interval crosses PD*"),
        Fact("model_band", bd["band"], "label", T, v, "Band from cost logic"),
        Fact("decision_band", rules["final_band"], "label", T, v, "Band after strict rules and hard stops"),
        Fact("risk_level", RISK_LEVEL[rules["final_band"]], "label", T, v, "Controlled risk label for the band"),
        Fact("n_hard_stops", len(rules["hard_stops"]), "count", T, v, "Number of hard stops hit"),
        Fact("n_strict_rules", len(rules["strict_rules"]), "count", T, v, "Number of strict rules hit"),
    ]
    return ToolResult(T, facts, [], {"band": bd, "rules": rules, "debt_group": debt_group,
                                     "model_ids": {"fin": b.fin.model_id, "facility": b.facility.model_id}})


def explain_case(case: dict, cfg: dict | None = None, bundle=None, k: int = 3) -> ToolResult:
    cfg = cfg or load_config()
    b = bundle or load_bundle()
    v = _version("explain_case", cfg)
    X = feature_row(case)
    c, base = contributions(b.fin.model, X[FEATURES_US])
    c, base = calibrate_contributions(c, base, b.fin.calibrator.params)
    shift = float(b.fin._shift(X)[0]) if hasattr(b.fin, "_shift") else 0.0
    if shift:   # sector calibration is part of the final financial log-odds, so it is a driver too
        c["sector_adjustment"] = shift
    codes = group_reason_codes(c.iloc[0], X[FEATURES_US].iloc[0], k=k)
    facts = []
    for r in codes:
        i = r["rank"]
        facts += [Fact(f"driver_{i}_group", r["concept_group"], "label", "explain_case", v, "Concept group"),
                  Fact(f"driver_{i}_direction", r["direction"], "label", "explain_case", v, "Effect on risk"),
                  Fact(f"driver_{i}_feature", FEATURE_LABEL.get(r["lead_feature"], r["lead_feature"]), "text",
                       "explain_case", v, "Leading ratio"),
                  Fact(f"driver_{i}_contribution", r["contribution_logit"], "logit", "explain_case", v,
                       "Contribution to financial log-odds")]
    return ToolResult("explain_case", facts, [], {"codes": codes, "base_logit": base})


def debt_and_provision(case: dict, cfg: dict | None = None) -> list[ToolResult]:
    out = []
    debt = case.get("debt_status")
    if debt:
        dg = classify_debt_group(**debt)
        out.append(dg)
        fac = case.get("facility", {})
        principal = float(fac.get("existing_debt_at_bank", 0) or 0) + float(fac.get("amount", 0) or 0)
        coll = case.get("collateral", [])
        out.append(estimate_provision([{"principal": principal, "group": int(dg.fact("debt_group").value),
                                        "collateral": coll}]))
    return out


def what_if(case: dict, changes: dict, cfg: dict | None = None, bundle=None) -> dict:
    """Re-score a copy of the case with nested changes like {"facility.amount": 500}. Read-only."""
    import copy
    c2 = copy.deepcopy(case)
    for path, val in changes.items():
        node = c2
        keys = path.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = val
    a, b2 = score_case(case, cfg, bundle), score_case(c2, cfg, bundle)
    keys = ["pd_facility", "decision_band", "pd_fin"]
    return {k: {"before": a.fact(k).value, "after": b2.fact(k).value} for k in keys}
