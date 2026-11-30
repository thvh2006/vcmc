"""Explanations and reason codes (plan §18.7).

GBM: TreeSHAP (shap.TreeExplainer) on the raw log-odds. Contributions are additive:
     base + sum(contrib) = model log-odds. With Platt calibration (calibrated logit = a + b * raw logit),
     calibrated contributions are b * contrib, and the base becomes a + b * base. This is exact, not approximate.
LR:  contribution = coef * standardized value (relative to the train mean).
SHAP explains the model, not causality. Reason codes are later written into the fact ledger.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from vcmc.data.catalog import load_catalog


def contributions(model: Pipeline, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Per-feature log-odds contributions and the base value, for a vcmc baseline pipeline."""
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    Z = pre.transform(X)
    if isinstance(clf, LogisticRegression):
        c = Z.to_numpy() * clf.coef_[0]
        return pd.DataFrame(c, columns=Z.columns, index=X.index), float(clf.intercept_[0])
    import shap
    e = shap.TreeExplainer(clf)
    sv = np.asarray(e.shap_values(Z))
    base = float(np.ravel(e.expected_value)[0])
    return pd.DataFrame(sv, columns=Z.columns, index=X.index), base


def calibrate_contributions(contrib: pd.DataFrame, base: float, platt: dict) -> tuple[pd.DataFrame, float]:
    a, b = platt["a"], platt["b"]
    return contrib * b, a + b * base


def reason_codes(contrib_row: pd.Series, raw_row: pd.Series, k: int = 4, dataset: str = "us") -> list[dict]:
    """Top-k drivers by |contribution|, each with direction, raw value and catalog definition."""
    cat = {f["name"]: f for f in load_catalog(dataset)["features"]}
    top = contrib_row.reindex(contrib_row.abs().sort_values(ascending=False).index)[:k]
    out = []
    for rank, (name, c) in enumerate(top.items(), 1):
        base_name = name.replace("__missing", "")
        v = raw_row.get(base_name, np.nan)
        out.append({
            "rank": rank, "feature": name,
            "definition": cat.get(base_name, {}).get("definition", ""),
            "concept_group": cat.get(base_name, {}).get("concept_group", ""),
            "value": None if pd.isna(v) else float(v),
            "contribution_logit": float(c),
            "direction": "increases_risk" if c > 0 else "decreases_risk",
        })
    return out


def reason_code_facts(codes: list[dict], tool_version: str) -> list[dict]:
    """Reason codes in fact-ledger form (id, name, value, unit, source_tool, tool_version)."""
    facts = []
    for c in codes:
        i = c["rank"]
        for key, unit in [("feature", "text"), ("direction", "label"), ("contribution_logit", "logit"),
                          ("value", "ratio")]:
            facts.append({"id": f"driver_{i}_{'name' if key == 'feature' else key}", "value": c[key], "unit": unit,
                          "source_tool": "explain_case", "tool_version": tool_version})
    return facts


def global_importance(contrib: pd.DataFrame) -> pd.Series:
    return contrib.abs().mean().sort_values(ascending=False)


def learned_direction(contrib: pd.DataFrame, X_transformed: pd.DataFrame) -> pd.Series:
    """Spearman correlation between a feature's value and its contribution: the sign the model learned."""
    out = {}
    for c in contrib.columns:
        v = X_transformed[c]
        ok = v.notna()
        if ok.sum() < 30 or v[ok].nunique() < 3:
            out[c] = np.nan
            continue
        out[c] = float(pd.Series(v[ok]).rank().corr(pd.Series(contrib.loc[ok, c]).rank()))
    return pd.Series(out)


def group_reason_codes(contrib_row: pd.Series, raw_row: pd.Series, k: int = 3, dataset: str = "us") -> list[dict]:
    """Reason codes at concept-group level (signed sum of contributions within a group), with the group's leading
    feature as detail. Groups are about twice as stable across refits as single ratios (see model card)."""
    cat = {f["name"]: f for f in load_catalog(dataset)["features"]}
    cat["sector_adjustment"] = {"concept_group": "sector", "definition": "sector calibration shift (SIC division)"}
    grp = pd.Series({f: cat.get(f.replace("__missing", ""), {}).get("concept_group", "other")
                     for f in contrib_row.index})
    sums = contrib_row.groupby(grp).sum()
    out = []
    for rank, (g, total) in enumerate(sums.reindex(sums.abs().sort_values(ascending=False).index)[:k].items(), 1):
        members = contrib_row[grp == g]
        lead = members.abs().idxmax()
        v = raw_row.get(lead.replace("__missing", ""), np.nan)
        out.append({"rank": rank, "concept_group": g, "contribution_logit": float(total),
                    "direction": "increases_risk" if total > 0 else "decreases_risk",
                    "lead_feature": lead, "lead_definition": cat.get(lead, {}).get("definition", ""),
                    "lead_value": None if pd.isna(v) else float(v),
                    "lead_contribution_logit": float(members[lead])})
    return out
