"""SYNTHETIC world for the two-tier pipeline (plan §17.5, §17.6, §18.6).

Each firm has one proposed facility. The true default probability is known by construction:

    true_logit = alpha + drift * (year - y0)
                 + gamma_fin * fin_score            # fixed linear score on REAL US ratios (realistic inputs)
                 + gamma_latent * z                 # unobserved non-financial quality
                 + legal form + industry + capped tax / related-party counts
                 + product + purpose + collateral + amount-to-debt + new-to-bank + revolving(=0)

Observed non-financial features are noisy functions of z, so no model can see z exactly: the Bayes-optimal
AUC is below 1 and is reported as the "oracle" benchmark. `alpha` is solved to hit `target_bad_rate`.
Columns starting with `_truth_` are ground truth. They are for evaluation only and never used as features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

NONFIN_NUM = ["firm_age_years", "employee_count_log", "tax_enforcement_36m", "tax_arrears_36m", "tax_events_12m",
              "related_party_bad_count", "business_outlook_score", "repayment_source_score", "industry_cycle_flag"]
NONFIN_CAT = ["legal_form", "industry_l1", "audit_opinion"]
FACILITY_NUM = ["log_amount", "log_amount_to_existing_debt", "revolving_flag", "is_new_to_bank", "n_prior_facilities"]
FACILITY_CAT = ["product_group", "purpose", "collateral_type"]
NONFIN_FEATURES = NONFIN_NUM + NONFIN_CAT
FACILITY_FEATURES = FACILITY_NUM + FACILITY_CAT


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _cat(rng, probs: dict, n: int) -> np.ndarray:
    keys = list(probs)
    p = np.array([probs[k] for k in keys], float)
    return rng.choice(keys, size=n, p=p / p.sum())


def fin_score(fin: pd.DataFrame, weights: dict) -> np.ndarray:
    """Known financial truth: weighted sum of winsorized, standardized real ratios, rescaled to unit variance."""
    s = np.zeros(len(fin))
    for col, w in weights.items():
        v = fin[col].astype(float)
        lo, hi = v.quantile(0.01), v.quantile(0.99)
        v = v.clip(lo, hi)
        v = ((v - v.mean()) / (v.std(ddof=0) or 1.0)).fillna(0.0)
        s += w * v.to_numpy()
    return (s - s.mean()) / (s.std() or 1.0)


def simulate(cfg: dict, fin_pool: pd.DataFrame, n: int | None = None, seed: int | None = None) -> pd.DataFrame:
    sc = cfg["simulator"]
    nf, fc = sc["nonfin"], sc["facility"]
    n = n or sc["n_firms"]
    rng = np.random.default_rng(sc["seed"] if seed is None else seed)

    fin = fin_pool.sample(n=n, replace=True, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    s_fin = fin_score(fin, sc["fin_truth"])
    z = rng.normal(size=n)
    y0, y1 = sc["cohort_years"]
    year = rng.integers(y0, y1 + 1, size=n)

    d = pd.DataFrame({"firm_id": [f"S{i:06d}" for i in range(n)], "cohort_year": year})
    # --- non-financial (observed, noisy views of z) ---
    d["legal_form"] = _cat(rng, nf["legal_forms"], n)
    d["industry_l1"] = _cat(rng, nf["industries"], n)
    d["industry_cycle_flag"] = d["industry_l1"].isin(nf["cyclical_industries"]).astype(float)
    d["firm_age_years"] = np.clip(np.round(np.exp(2.2 - 0.25 * z + 0.5 * rng.normal(size=n))), 1, 60)
    a = -0.8 * z + rng.normal(0, 0.6, n)
    d["audit_opinion"] = np.where(a > -0.5, "unqualified", np.where(a > -1.3, "qualified", "none_or_adverse"))
    d["employee_count_log"] = 3.5 - 0.2 * z + rng.normal(0, 1.0, n)
    enf = rng.poisson(np.exp(-2.6 + 0.9 * z))
    arr = rng.poisson(np.exp(-2.2 + 0.7 * z))
    d["tax_enforcement_36m"] = enf.astype(float)
    d["tax_arrears_36m"] = arr.astype(float)
    d["tax_events_12m"] = (rng.binomial(enf + arr, 0.4) > 0).astype(float)
    rp = rng.poisson(np.exp(-3.0 + 0.8 * z))
    d["related_party_bad_count"] = rp.astype(float)
    d["business_outlook_score"] = np.clip(np.round(3 - 0.7 * z + rng.normal(0, 1, n)), 1, 5)   # 5 = best
    d["repayment_source_score"] = np.clip(np.round(3 - 0.6 * z + rng.normal(0, 1, n)), 1, 5)
    # --- facility ---
    d["product_group"] = _cat(rng, fc["products"], n)
    d["purpose"] = _cat(rng, fc["purposes"], n)
    d["collateral_type"] = _cat(rng, fc["collaterals"], n)
    rev_p = np.where(d["product_group"].isin(["overdraft", "working_capital"]), 0.8, 0.1)
    d["revolving_flag"] = (rng.random(n) < rev_p).astype(float)
    new = rng.random(n) < 0.25
    d["is_new_to_bank"] = new.astype(float)
    l_a2d = rng.normal(-1.0, 0.8, n)
    d["log_amount_to_existing_debt"] = np.where(new, np.nan, l_a2d)   # undefined without existing debt
    d["log_amount"] = 8.5 + rng.normal(0, 1.2, n)   # log(amount in USD thousand) + np.where(new, 0.0, 0.3 * l_a2d)
    d["n_prior_facilities"] = np.where(new, 0, rng.poisson(2.0, n)).astype(float)

    lp = lambda col, table: d[col].map(table).to_numpy(float)  # noqa: E731
    eta = (sc["gamma_fin"] * s_fin + sc["gamma_latent"] * z
           + lp("legal_form", nf["legal_form_logit"]) + lp("industry_l1", nf["industry_logit"])
           + nf["tax_enforcement_logit"] * np.minimum(enf, 3) + nf["tax_arrears_logit"] * np.minimum(arr, 3)
           + nf["related_party_bad_logit"] * np.minimum(rp, 3)
           + lp("product_group", fc["product_logit"]) + lp("purpose", fc["purpose_logit"])
           + lp("collateral_type", fc["collateral_logit"])
           + fc["log_amount_to_debt_logit"] * np.where(new, 0.0, l_a2d - (-1.0))
           + fc["new_to_bank_logit"] * new + fc["revolving_logit"] * d["revolving_flag"].to_numpy()
           + sc["year_drift_logit"] * (year - y0))
    alpha = brentq(lambda a_: _sigmoid(a_ + eta).mean() - sc["target_bad_rate"], -20, 10)
    true_logit = alpha + eta
    d["_truth_logit"] = true_logit
    d["_truth_pd"] = _sigmoid(true_logit)
    d["_truth_fin_score"] = s_fin
    d["_truth_z"] = z
    d["default"] = (rng.random(n) < d["_truth_pd"]).astype(int)
    out = pd.concat([d, fin], axis=1)
    out.attrs.update({"SYNTHETIC": True, "alpha": float(alpha)})
    return out
