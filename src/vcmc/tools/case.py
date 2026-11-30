"""Case schema: what a user enters. Amounts are in USD thousand (the units of the US source data)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from vcmc.data.us_features import FEATURES_US, build_features
from vcmc.simulator.world import FACILITY_CAT, FACILITY_NUM, NONFIN_CAT, NONFIN_NUM

RAW_ITEMS = ["current_assets", "total_assets", "cogs", "lt_debt", "dep_amort", "ebit", "ebitda", "gross_profit",
             "inventory", "current_liabilities", "net_income", "retained_earnings", "receivables", "revenue",
             "market_value", "total_liabilities", "operating_expenses"]
REQUIRED = ["case_id", "borrower_name", "fiscal_year", "financials"]


def validate_case(case: dict) -> list[str]:
    errs = [f"missing {k}" for k in REQUIRED if k not in case]
    fin = case.get("financials", {})
    cur = fin.get("current", {})
    errs += [f"financials.current.{k} missing" for k in RAW_ITEMS if k not in cur]
    for k, v in cur.items():
        if not isinstance(v, (int, float)):
            errs.append(f"financials.current.{k} not numeric")
    fac = case.get("facility", {})
    if fac and float(fac.get("amount", 0)) <= 0:
        errs.append("facility.amount must be > 0")
    return errs


def feature_row(case: dict) -> pd.DataFrame:
    """One-row frame with financial ratios (from current + optional prior year), non-financial and facility fields."""
    fy = int(case["fiscal_year"])
    rows = []
    prior = case["financials"].get("prior")
    if prior:
        rows.append({"company_id": case["case_id"], "fyear": fy - 1, **prior})
    rows.append({"company_id": case["case_id"], "fyear": fy, **case["financials"]["current"]})
    panel = pd.DataFrame(rows)
    feats = build_features(panel).iloc[[-1]].reset_index(drop=True)
    nf = case.get("nonfinancial", {})
    fac = case.get("facility", {})
    out = feats[FEATURES_US].copy()
    for k in NONFIN_NUM:
        out[k] = float(nf.get(k, 0) or 0)
    for k in NONFIN_CAT:
        out[k] = nf.get(k, "unknown")
    amount = float(fac.get("amount", np.nan))
    existing = float(fac.get("existing_debt_at_bank", 0) or 0)
    new = float(fac.get("is_new_to_bank", 1 if existing <= 0 else 0))
    out["log_amount"] = np.log(amount) if amount > 0 else np.nan
    out["log_amount_to_existing_debt"] = np.log(amount / existing) if existing > 0 and amount > 0 else np.nan
    out["is_new_to_bank"] = new
    out["revolving_flag"] = float(fac.get("revolving_flag", 0))
    out["n_prior_facilities"] = float(fac.get("n_prior_facilities", 0))
    for k in FACILITY_CAT:
        out[k] = fac.get(k, "unknown")
    out["sic_division"] = case.get("sic_division")      # optional; enables the sector calibration shift
    return out[FEATURES_US + NONFIN_NUM + NONFIN_CAT + FACILITY_NUM + FACILITY_CAT + ["sic_division"]]
