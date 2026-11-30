"""SYNTHETIC simulation-based validation of the two-tier pipeline (plan §16 #4, §18.6, §18.9 "synthetic only").

Nothing here is model performance on real borrowers. Questions it answers, given a world where true PD is known:
  Q1  Does Tier 2 recover true PD (error vs truth, AUC vs oracle)?
  Q2  Does Tier 2 beat Tier 1 alone, and do facility features add value?
  Q3  Does the leakage test work: in-sample stacking vs OOF stacking?
  Q4  Are facility effects recovered (sign / size), and does the zero-effect feature get ~0 weight?
Repeated over 5 simulator seeds; mean and sd reported.
Run: python -m eval.sim_eval
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from vcmc.config import ROOT, config_hash, load_config
from vcmc.data import us
from vcmc.data.us_features import FEATURES_US, build_features
from vcmc.eval import metrics
from vcmc.models.calibration import calibration_slope_intercept, logit
from vcmc.models.two_tier import TwoTierModel
from vcmc.simulator.world import simulate

warnings.filterwarnings("ignore")
SEEDS = [7, 8, 9, 10, 11]


def score(y, p, truth=None) -> dict:
    out = {"auc": metrics.auc(y, p), "brier": metrics.brier(y, p), "logloss": metrics.logloss(y, p),
           "cal_slope": calibration_slope_intercept(y, p)[0]}
    if truth is not None:
        out["pd_mae_vs_truth"] = float(np.mean(np.abs(p - truth)))
        out["logit_rmse_vs_truth"] = float(np.sqrt(np.mean((logit(p) - logit(truth)) ** 2)))
        out["spearman_vs_truth"] = float(spearmanr(p, truth)[0])
    return out


def true_contrasts(cfg) -> dict:
    """True facility effects relative to the category OneHotEncoder(drop='first') drops (alphabetically first)."""
    fc = cfg["simulator"]["facility"]
    out = {}
    for col, key in [("collateral_type", "collateral_logit"), ("product_group", "product_logit"),
                     ("purpose", "purpose_logit")]:
        t = fc[key]
        base = sorted(t)[0]
        for k in sorted(t)[1:]:
            out[f"{col}_{k}"] = t[k] - t[base]
    return out


def run_seed(cfg, pool, seed) -> dict:
    w = simulate(cfg, pool, seed=seed)
    last = cfg["simulator"]["train_last_year"]
    tr, te = w[w.cohort_year <= last].reset_index(drop=True), w[w.cohort_year > last].reset_index(drop=True)
    y, truth = te["default"].to_numpy(), te["_truth_pd"].to_numpy()

    m = TwoTierModel(cfg, seed=0).fit(tr)
    pr = m.predict(te)
    # Tier-1 only combination (no facility features), same OOF logits
    lr12 = LogisticRegression(max_iter=1000).fit(m.oof_, tr["default"])
    p12 = lr12.predict_proba(m.tier1_logits(te))[:, 1]

    leak = TwoTierModel(cfg, seed=0, stacking="in_sample").fit(tr)
    pl = leak.predict(te)["pd_facility"]

    res = {
        "n_train": len(tr), "n_test": len(te), "bad_rate_train": float(tr["default"].mean()),
        "bad_rate_test": float(te["default"].mean()),
        "oracle_true_pd": score(y, truth),
        "tier1_fin_only": score(y, pr.pd_fin.to_numpy(), truth),
        "tier1_nonfin_only": score(y, pr.pd_nonfin.to_numpy(), truth),
        "tier1_combined_no_facility": score(y, p12, truth),
        "tier2_oof": score(y, pr.pd_facility.to_numpy(), truth),
        "tier2_in_sample_LEAKY": score(y, pl.to_numpy(), truth),
        "coef_oof": m.tier2_coefficients(),
        "coef_in_sample": leak.tier2_coefficients(),
        "tier2_train_auc_oof": metrics.auc(tr["default"], m.tier2_.predict_proba(
            pd.concat([m.oof_, tr[[c for c in tr.columns if c in m.tier2_.feature_names_in_ and c not in m.oof_]]],
                      axis=1)[m.tier2_.feature_names_in_])[:, 1]),
        "tier2_train_auc_in_sample": metrics.auc(tr["default"], leak.tier2_.predict_proba(
            pd.concat([leak.oof_, tr[[c for c in tr.columns if c in leak.tier2_.feature_names_in_
                                      and c not in leak.oof_]]], axis=1)[leak.tier2_.feature_names_in_])[:, 1]),
    }
    print(f"seed {seed}: oracle {res['oracle_true_pd']['auc']:.3f} | tier2 {res['tier2_oof']['auc']:.3f} "
          f"| fin {res['tier1_fin_only']['auc']:.3f} | nonfin {res['tier1_nonfin_only']['auc']:.3f} "
          f"| t1comb {res['tier1_combined_no_facility']['auc']:.3f} | leaky {res['tier2_in_sample_LEAKY']['auc']:.3f}")
    return res


def aggregate(runs, key) -> dict:
    keys = runs[0][key].keys()
    return {k: {"mean": float(np.mean([r[key][k] for r in runs])), "sd": float(np.std([r[key][k] for r in runs]))}
            for k in keys}


def main():
    cfg = load_config()
    df = us.load(cfg)
    F = build_features(df)
    lo, hi = cfg["us"]["oot"]["train"]
    pool = F[df[us.TIME].between(lo, hi)][FEATURES_US]
    runs = [run_seed(cfg, pool, s) for s in SEEDS]
    blocks = ["oracle_true_pd", "tier1_fin_only", "tier1_nonfin_only", "tier1_combined_no_facility",
              "tier2_oof", "tier2_in_sample_LEAKY"]
    truec = true_contrasts(cfg)
    rec = {}
    for k, tv in truec.items():
        est = [r["coef_oof"][k] for r in runs]
        rec[k] = {"true": tv, "est_mean": float(np.mean(est)), "est_sd": float(np.std(est))}
    out = {
        "SYNTHETIC": True,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_hash": config_hash(cfg), "seeds": SEEDS,
        "sizes": {k: float(np.mean([r[k] for r in runs])) for k in ("n_train", "n_test", "bad_rate_train",
                                                                     "bad_rate_test")},
        "metrics_test": {b: aggregate(runs, b) for b in blocks},
        "leakage_experiment": {
            "tier2_train_auc_oof": float(np.mean([r["tier2_train_auc_oof"] for r in runs])),
            "tier2_train_auc_in_sample": float(np.mean([r["tier2_train_auc_in_sample"] for r in runs])),
            "coef_fin_logit_oof": float(np.mean([r["coef_oof"]["fin_logit"] for r in runs])),
            "coef_fin_logit_in_sample": float(np.mean([r["coef_in_sample"]["fin_logit"] for r in runs])),
            "coef_nonfin_logit_oof": float(np.mean([r["coef_oof"]["nonfin_logit"] for r in runs])),
            "coef_nonfin_logit_in_sample": float(np.mean([r["coef_in_sample"]["nonfin_logit"] for r in runs])),
        },
        "facility_effect_recovery": rec,
        "zero_effect_feature_revolving_flag": {
            "true": 0.0, "est_mean_std_units": float(np.mean([r["coef_oof"]["revolving_flag"] for r in runs])),
            "est_sd": float(np.std([r["coef_oof"]["revolving_flag"] for r in runs]))},
    }
    (ROOT / "reports" / "sim_validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["leakage_experiment"], indent=1))
    print(json.dumps(out["facility_effect_recovery"], indent=1))
    print(out["zero_effect_feature_revolving_flag"])
    return out


if __name__ == "__main__":
    main()
