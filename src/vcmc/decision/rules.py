"""Strict rules and hard stops (plan §18.8). Pure functions over the case and model outputs.

- Strict rule (financial PD is a tightening signal, never a decline on its own):
    APPROVE -> REFER if PD_fin >= fin_weak_threshold AND (large facility OR new to bank OR > 1 prior facility).
- Hard stops: tax enforcement / arrears, bad related parties, current debt group >= 3.
  A hard stop forces at least REFER and blocks any override to a looser band.
"""
from __future__ import annotations

from vcmc.decision.bands import APPROVE, REFER, tighten


def hard_stops(case: dict, cfg: dict) -> list[str]:
    hs = cfg["decision"]["hard_stops"]
    hits = []
    for key in ("tax_enforcement_36m", "tax_arrears_36m", "related_party_bad_count"):
        if float(case.get(key, 0) or 0) >= hs[key]:
            hits.append(f"hard_stop:{key}")
    dg = case.get("debt_group")
    if dg is not None and int(dg) >= hs["debt_group_at_least"]:
        hits.append("hard_stop:debt_group")
    return hits


def strict_rules(case: dict, pd_fin: float, thresholds: dict) -> list[str]:
    weak = pd_fin >= thresholds["fin_weak_pd"]
    if not weak:
        return []
    triggers = []
    if case.get("log_amount") is not None and case["log_amount"] >= thresholds["large_log_amount"]:
        triggers.append("large_facility")
    if float(case.get("is_new_to_bank", 0) or 0) >= 1:
        triggers.append("new_to_bank")
    if float(case.get("n_prior_facilities", 0) or 0) > 1:
        triggers.append("multiple_prior_facilities")
    return [f"strict:fin_weak_and_{t}" for t in triggers]


def apply_rules(model_band: str, case: dict, pd_fin: float, thresholds: dict, cfg: dict) -> dict:
    hs = hard_stops(case, cfg)
    sr = strict_rules(case, pd_fin, thresholds)
    final = model_band
    if sr and final == APPROVE:
        final = REFER
    if hs:
        final = tighten(final, REFER)
    return {"model_band": model_band, "final_band": final, "hard_stops": hs, "strict_rules": sr,
            "fin_weak": pd_fin >= thresholds["fin_weak_pd"]}
