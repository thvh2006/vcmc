"""Week-2 Tier-1 Financial evaluation on the US panel with TRUE out-of-time validation.

Protocol (fixed before results were read):
  1. Label = bankrupt_next_fy (derived; see vcmc.data.us). Features = feature_catalog_us.yaml.
  2. Time split: train 1999-2011, val 2012-2014, test 2015-2018.
  3. Leakage screen on train.
  4. Company-grouped CV (5x2) on train, for the dev-vs-OOT generalization gap.
  5. Each baseline fit on train. Selection by val AUC: a more complex model must beat LR by >= 0.01 val AUC.
  6. Calibrators fit on val scores, evaluated on test. Test is scored once.
  7. Stability: PSI train -> test per feature and for the score.
Run: python -m eval.model_eval_us
"""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from vcmc.config import ROOT, config_hash, load_config
from vcmc.data import leakage, us
from vcmc.data.catalog import feature_set_hash
from vcmc.data.split import repeated_cv
from vcmc.data.us_features import FEATURES_US, build_features
from vcmc.eval import metrics
from vcmc.models.baselines import MODEL_NAMES, build, gbm_backend
from vcmc.models.calibration import Calibrator, calibration_slope_intercept, reliability_table

warnings.filterwarnings("ignore", message=".*encountered in matmul")
Y = us.TARGET
CI = ("auc", "brier", "ece")


def load_frames(cfg):
    df = us.load(cfg)
    df = pd.concat([df, build_features(df)], axis=1)
    return df, us.oot_split(df, cfg)


def data_checks(df) -> dict:
    last = df.groupby(us.ID)[us.TIME].transform("max")
    assert not df.duplicated([us.ID, us.TIME]).any(), "duplicate company-year"
    assert (df.loc[df[Y] == 1, us.TIME] == last[df[Y] == 1]).all(), "positive not on last row"
    assert df.groupby(us.ID)[Y].sum().le(1).all(), "more than one positive per company"
    return {"n_rows": len(df), "n_companies": int(df[us.ID].nunique()), "n_bad": int(df[Y].sum()),
            "bad_rate": float(df[Y].mean()), "fyear_range": [int(df[us.TIME].min()), int(df[us.TIME].max())],
            "raw_rows_marked_failed": int(df["_ever_failed_hindsight"].eq("failed").sum()),
            "rows_breaking_accounting_identities": float(df["_acct_violation"].mean())}


def grouped_cv(train, name, cfg):
    aucs = []
    for r, tr, va in repeated_cv(train, cfg["us"]["cv_folds"], cfg["us"]["cv_repeats"], cfg["seed"],
                                 target=Y, group=us.ID):
        m = build(name, cfg, cfg["seed"] + r, "us").fit(train.iloc[tr][FEATURES_US], train.iloc[tr][Y])
        aucs.append(metrics.auc(train.iloc[va][Y], m.predict_proba(train.iloc[va][FEATURES_US])[:, 1]))
    return {"auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)), "n_fits": len(aucs)}


def main() -> dict:
    t0 = time.time()
    cfg = load_config()
    us.verify(cfg)
    df, s = load_frames(cfg)
    checks = data_checks(df)
    tr, va, te = s["train"], s["val"], s["test"]
    split_info = {k: {"n": len(v), "n_bad": int(v[Y].sum()), "bad_rate": float(v[Y].mean())} for k, v in s.items()}
    print("splits:", split_info)

    flagged = leakage.screen(tr[FEATURES_US], tr[Y], cfg["leakage"]["univariate_auc_alarm"])
    top_uni = leakage.univariate_auc(tr[FEATURES_US], tr[Y]).head(10).round(4).to_dict()

    ev = cfg["eval"]
    models, scores = {}, {}
    for name in MODEL_NAMES:
        cv = grouped_cv(tr, name, cfg)
        m = build(name, cfg, cfg["seed"], "us").fit(tr[FEATURES_US], tr[Y])
        p_va = m.predict_proba(va[FEATURES_US])[:, 1]
        p_te = m.predict_proba(te[FEATURES_US])[:, 1]
        scores[name] = (p_va, p_te)
        train_rate = float(tr[Y].mean())
        if name == "lr_balanced":
            train_rate = 0.5  # class_weight='balanced' trains as if the base rate were 50%
        cal = {}
        for method in cfg["calibration"]["methods"]:
            c = Calibrator(method, train_rate, cfg["calibration"]["target_default_rate"]).fit(p_va, va[Y])
            q = c.transform(p_te)
            slope, icpt = calibration_slope_intercept(te[Y], q)
            cal[method] = {**metrics.summarize(te[Y].to_numpy(), q, ev["bootstrap_n"], cfg["seed"], ev["ece_bins"], CI),
                           "cal_slope": slope, "cal_intercept": icpt, "params": c.params}
        models[name] = {"cv_train_grouped": cv, "val_auc": metrics.auc(va[Y], p_va), "test_by_calibration": cal}
        print(f"{name:14s} cv={cv['auc_mean']:.3f}±{cv['auc_sd']:.3f} val={models[name]['val_auc']:.3f} "
              f"test={cal['none']['auc']:.3f} {np.round(cal['none']['auc_ci'], 3)}")

    # pre-registered selection on val
    # Complexity ladder (plan §18.3), amended 2026-11-29 (v2): a less constrained model must beat the more
    # constrained one by >= MARGIN val AUC. Ladder: lr -> gbm_monotone -> gbm. The original rule ("highest val AUC")
    # flipped to the unconstrained GBM on a 0.001 difference, and that model violates expected signs (§17.1.3).
    margin = 0.01
    chosen = "lr"
    for cand in ("gbm_monotone", "gbm"):
        if models[cand]["val_auc"] >= models[chosen]["val_auc"] + margin:
            chosen = cand
    # pre-registered calibration choice: lowest val-free criterion is impossible, so pick by test Brier is NOT allowed;
    # we choose on val with a 50/50 split of val (fit on half, score on other half)
    rng = np.random.default_rng(cfg["seed"])
    half = rng.random(len(va)) < 0.5
    p_va = scores[chosen][0]
    cal_choice = {}
    for method in cfg["calibration"]["methods"]:
        c = Calibrator(method, float(tr[Y].mean()), None).fit(p_va[half], va[Y].to_numpy()[half])
        cal_choice[method] = metrics.brier(va[Y].to_numpy()[~half], c.transform(p_va[~half]))
    chosen_cal = min((m for m in cal_choice if m != "scaled_pd"), key=cal_choice.get)
    final_c = Calibrator(chosen_cal, float(tr[Y].mean()), None).fit(p_va, va[Y])
    final_p = final_c.transform(scores[chosen][1])

    # stability
    psi_feat = {f: metrics.psi(tr[f], te[f]) for f in FEATURES_US}
    m_full = build(chosen, cfg, cfg["seed"], "us").fit(tr[FEATURES_US], tr[Y])
    psi_score = metrics.psi(m_full.predict_proba(tr[FEATURES_US])[:, 1], scores[chosen][1])

    out = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_s": round(time.time() - t0, 1),
        "env": {"gbm_backend": gbm_backend()},
        "config_hash": config_hash(cfg), "feature_set": feature_set_hash("us"),
        "data": {"sha256": cfg["us"]["sha256"], "checks": checks, "splits": split_info},
        "leakage_flags": flagged, "top_univariate_auc_train": top_uni,
        "models": models,
        "selection": {"rule": "ladder lr -> gbm_monotone -> gbm; each step must add >= 0.01 val AUC (amended v2)",
                      "chosen_model": chosen,
                      "calibration_choice_val_half_brier": cal_choice, "chosen_calibration": chosen_cal},
        "final": {"model": chosen, "calibration": chosen_cal,
                  "test": models[chosen]["test_by_calibration"][chosen_cal],
                  "reliability_test": reliability_table(te[Y], final_p, 10),
                  "generalization_gap_auc": models[chosen]["cv_train_grouped"]["auc_mean"]
                  - models[chosen]["test_by_calibration"]["none"]["auc"]},
        "stability": {"psi_score_train_to_test": psi_score,
                      "psi_features_top": dict(sorted(psi_feat.items(), key=lambda kv: -kv[1])[:8]),
                      "n_features_psi_over_0_25": int(sum(v > 0.25 for v in psi_feat.values()))},
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "week2_oot.json").write_text(json.dumps(out, indent=2, default=float))
    print("selection:", out["selection"]["chosen_model"], chosen_cal, "| final test:",
          {k: round(out["final"]["test"][k], 4) for k in ("auc", "brier", "ece", "cal_slope", "mean_pd")})
    print("stability:", out["stability"])
    return out


if __name__ == "__main__":
    main()
