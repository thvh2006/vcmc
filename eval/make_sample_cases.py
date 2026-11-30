"""Build demo cases: REAL financials (US test-period firms, anonymized) + SYNTHETIC non-financial / facility data
chosen to exercise each decision path. Run: python -m eval.make_sample_cases"""
from __future__ import annotations

import json
import warnings

import numpy as np

from eval.model_eval_us import load_frames
from vcmc.config import ROOT, load_config
from vcmc.data import us
from vcmc.data.repair import ITEMS
from vcmc.tools.case import RAW_ITEMS
from vcmc.tools.core import load_bundle

warnings.filterwarnings("ignore")
BASE_NF = {"firm_age_years": 18, "employee_count_log": 5.2, "tax_enforcement_36m": 0, "tax_arrears_36m": 0,
           "tax_events_12m": 0, "related_party_bad_count": 0, "business_outlook_score": 4,
           "repayment_source_score": 4, "industry_cycle_flag": 0, "legal_form": "jsc",
           "industry_l1": "manufacturing", "audit_opinion": "unqualified"}
BASE_FAC = {"amount": 5000, "existing_debt_at_bank": 12000, "product_group": "working_capital",
            "purpose": "working_capital", "collateral_type": "real_estate", "revolving_flag": 1,
            "n_prior_facilities": 1}


def pick(df, te, q=None, defaulted=False):
    """Pick a test-period row at a PD quantile, among rows that pass the accounting-identity checks only."""
    b = load_bundle()
    p = b.fin.predict_pd(te)
    # clean = passes the accounting identities AND has no cell the thousands-separator repair would change
    # market_value is excluded: its units differ across rows (mostly decimals), it is range-checked below instead
    frac = (te[[c for c in ITEMS if c != "market_value"]].abs() % 1 > 1e-9).any(axis=1).to_numpy()
    # and plausible headline ratios (market value units are inconsistent in the source; see limitations)
    base_ok = (te["mv_equity_to_liab"].between(0.01, 50) & te["current_ratio"].between(0.1, 10)
               & te["liab_to_assets"].between(0.05, 2.0) & te["mv_growth"].fillna(0).between(-1.0, 5)).to_numpy()
    # firms about to fail legitimately have very negative ROA, so the ROA bound applies to the others only
    plausible = base_ok & (te["roa"].between(-0.5, 0.5).to_numpy() | defaulted)
    # the prior-year statement is shown in the memo and feeds growth ratios, so it must be clean too
    cols = [c for c in ITEMS if c != "market_value"]
    ok_df = ~df["_acct_violation"].to_numpy() & ~(df[cols].abs() % 1 > 1e-9).any(axis=1).to_numpy()
    clean_keys = set(zip(df.loc[ok_df, us.ID], df.loc[ok_df, us.TIME]))
    prior_ok = np.array([(i, t - 1) in clean_keys for i, t in zip(te[us.ID], te[us.TIME])])
    growth_ok = te["revenue_growth"].fillna(0).between(-0.8, 3).to_numpy()
    clean = ~te["_acct_violation"].to_numpy() & ~frac & plausible & prior_ok & growth_ok
    if defaulted:
        idx = np.where((te[us.TARGET].to_numpy() == 1) & clean)[0]
        return int(idx[np.argsort(p[idx])][len(idx) // 2])
    idx = np.where(clean)[0]
    return int(idx[np.argsort(p[idx])][int(q * (len(idx) - 1))])


def make(df, te, i, name, label, nf=None, fac=None, debt=None, coll=None):
    r = te.iloc[i]
    prev = df[(df[us.ID] == r[us.ID]) & (df[us.TIME] == r[us.TIME] - 1)]
    fin = {"current": {k: float(r[k]) for k in RAW_ITEMS}}
    if len(prev):
        fin["prior"] = {k: float(prev.iloc[0][k]) for k in RAW_ITEMS}
    return {"case_id": name.lower().replace(" ", "_"), "borrower_name": name, "fiscal_year": int(r[us.TIME]),
            "sic_division": str(r["Division"]),
            "scenario_label": label,
            "data_provenance": {"financials": "REAL (US listed company, anonymized; USD thousand)",
                                "nonfinancial": "SYNTHETIC", "facility": "SYNTHETIC", "debt_status": "SYNTHETIC"},
            "financials": fin, "nonfinancial": {**BASE_NF, **(nf or {})}, "facility": {**BASE_FAC, **(fac or {})},
            "debt_status": debt or {"days_past_due": 0}, "collateral": coll or [{"type": "real_estate", "value": 8000}]}


def main():
    cfg = load_config()
    df, s = load_frames(cfg)
    te = s["test"]
    cases = [
        make(df, te, pick(df, te, 0.10), "Borrower Alpha", "low financial risk, clean profile"),
        make(df, te, pick(df, te, 0.55), "Borrower Beta", "median financial risk"),
        make(df, te, pick(df, te, 0.985), "Borrower Gamma", "financially weak + large facility (strict rule)",
             fac={"amount": 40000, "collateral_type": "none"}, coll=[]),
        make(df, te, pick(df, te, 0.40), "Borrower Delta", "tax enforcement in last 36 months (hard stop)",
             nf={"tax_enforcement_36m": 2, "tax_events_12m": 1, "audit_opinion": "qualified"}),
        make(df, te, pick(df, te, 0, defaulted=True), "Borrower Epsilon",
             "filed for bankruptcy the next fiscal year (real outcome)",
             nf={"business_outlook_score": 2, "repayment_source_score": 2}),
        make(df, te, pick(df, te, 1.0), "Borrower Eta",
             "highest financial risk + tax enforcement, tax arrears, bad related parties (decline)",
             nf={"business_outlook_score": 1, "repayment_source_score": 1, "audit_opinion": "none_or_adverse",
                 "firm_age_years": 2, "legal_form": "private", "industry_l1": "real_estate", "industry_cycle_flag": 1,
                 "tax_enforcement_36m": 3, "tax_arrears_36m": 3, "tax_events_12m": 1, "related_party_bad_count": 3},
             fac={"amount": 30000, "existing_debt_at_bank": 0, "is_new_to_bank": 1, "collateral_type": "none",
                  "purpose": "refinancing", "product_group": "term_loan", "n_prior_facilities": 0}, coll=[]),
        make(df, te, pick(df, te, 0.70), "Borrower Zeta", "existing loan 120 days past due (debt group 3)",
             debt={"days_past_due": 120}, coll=[{"type": "deposit_vnd_same_bank", "value": 2000},
                                                {"type": "real_estate", "value": 6000}]),
    ]
    out = ROOT / "data" / "sample_cases"
    out.mkdir(parents=True, exist_ok=True)
    for c in cases:
        (out / f"{c['case_id']}.json").write_text(json.dumps(c, indent=2))
    print([c["case_id"] for c in cases])


if __name__ == "__main__":
    main()
