"""How optimistic is the headline AUC? Clean-row check (measurement only).
Protocol fixed before running: docs/clean_subset_check.md. Run: python -m eval.clean_subset_eval
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from eval.model_eval_us import load_frames
from vcmc.config import ROOT, load_config
from vcmc.data import us
from vcmc.data.repair import ITEMS
from vcmc.data.us_features import FEATURES_US
from vcmc.eval import metrics
from vcmc.models.baselines import build
from vcmc.models.calibration import Calibrator
from vcmc.tools.core import load_bundle

warnings.filterwarnings("ignore")
Y = us.TARGET
N_BOOT = 1000


MIN_BADS = 20   # below this, an AUC or a calibration fit on the clean subset is not meaningful


def suspect_flags(df, definition="preregistered"):
    """Row-level suspect flag, and 'clean' = row not suspect and prior-year row absent or not suspect.
    preregistered: identity violation OR any fractional item (except market value);
    violation_only: identity violation (deviation, see docs/clean_subset_check.md)."""
    cols = [c for c in ITEMS if c != "market_value"]
    sus = df["_acct_violation"].to_numpy()
    if definition == "preregistered":
        sus = sus | (df[cols].abs() % 1 > 1e-9).any(axis=1).to_numpy()
    bad_keys = set(zip(df.loc[sus, us.ID], df.loc[sus, us.TIME]))
    prior_bad = np.array([(i, t - 1) in bad_keys for i, t in zip(df[us.ID], df[us.TIME])])
    return sus, ~sus & ~prior_bad


def auc_block(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"n": int(len(y)), "n_bad": int(y.sum()), "bad_rate": float(y.mean()),
            "auc": metrics.auc(y, p), "auc_ci": metrics.bootstrap_ci(y, p, metrics.auc, N_BOOT, 0)}


def paired_diff(y, p1, p2, seed=0):
    """Stratified paired bootstrap of AUC(p1) - AUC(p2)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d[i] = metrics.auc(y[idx], p1[idx]) - metrics.auc(y[idx], p2[idx])
    return {"diff": float(metrics.auc(y, p1) - metrics.auc(y, p2)),
            "ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}


def analyse(cfg, df, s, fin, definition):
    sus_all, clean_all = suspect_flags(df, definition)
    flags = df[[us.ID, us.TIME]].assign(_suspect=sus_all, _clean=clean_all)
    # splits are re-indexed copies: attach the flags by (company, year), never by row index
    split = {k: v.merge(flags, on=[us.ID, us.TIME], how="left", validate="one_to_one") for k, v in s.items()}
    assert all(v["_suspect"].notna().all() for v in split.values())
    tr, va, te = split["train"], split["val"], split["test"]
    p_te = fin.predict_pd(te)   # no sic_division column -> pre-sector-calibration PD, as in the 0.886 headline
    c, sus = te["_clean"].to_numpy(), te["_suspect"].to_numpy()

    out = {"definition": definition,
           "shares": {k: {"suspect": float(v["_suspect"].mean()), "clean": float(v["_clean"].mean()),
                          "clean_bads": int(v.loc[v["_clean"], Y].sum())} for k, v in split.items()},
           "A_production_on_test": {"all": auc_block(te[Y], p_te), "clean": auc_block(te[Y][c], p_te[c]),
                                    "suspect": auc_block(te[Y][sus], p_te[sus])},
           "B_corruption_as_signal": {
               k: {"bad_rate_suspect": float(v.loc[v["_suspect"], Y].mean()),
                   "bad_rate_not_suspect": float(v.loc[~v["_suspect"], Y].mean()),
                   "auc_of_suspect_flag": metrics.auc(v[Y], v["_suspect"].astype(float))}
               for k, v in (("train", tr), ("test", te))}}

    trc, vac, tec = tr[tr["_clean"]], va[va["_clean"]], te[te["_clean"]]
    if min(int(vac[Y].sum()), int(tec[Y].sum())) < MIN_BADS:
        out["C_clean_world"] = {"skipped": f"fewer than {MIN_BADS} clean bankruptcies in val or test"}
        return out
    m = build("gbm_monotone", cfg, cfg["seed"], "us").fit(trc[FEATURES_US], trc[Y])
    cal = Calibrator("platt", float(trc[Y].mean())).fit(m.predict_proba(vac[FEATURES_US])[:, 1], vac[Y])
    p_clean_model = cal.transform(m.predict_proba(tec[FEATURES_US])[:, 1])
    p_prod_clean = p_te[c]
    out["C_clean_world"] = {
        "train_rows": int(len(trc)), "train_bads": int(trc[Y].sum()),
        "val_auc_clean_model": metrics.auc(vac[Y], m.predict_proba(vac[FEATURES_US])[:, 1]),
        "test_clean_rows": {"clean_model": auc_block(tec[Y], p_clean_model),
                            "production": auc_block(tec[Y], p_prod_clean),
                            "production_minus_clean_model": paired_diff(tec[Y].to_numpy(), p_prod_clean,
                                                                        p_clean_model)},
        "clean_model_calibration": {"mean_pd": float(p_clean_model.mean()), "observed": float(tec[Y].mean())},
    }
    return out


def main():
    cfg = load_config()
    df, s = load_frames(cfg)
    fin = load_bundle().fin
    res = {"protocol": "docs/clean_subset_check.md", "model_id": fin.model_id,
           "preregistered": analyse(cfg, df, s, fin, "preregistered"),
           "violation_only_deviation": analyse(cfg, df, s, fin, "violation_only")}
    (ROOT / "reports" / "clean_subset.json").write_text(json.dumps(res, indent=2, default=float))

    def f(b):
        return f"AUC {b['auc']:.3f} [{b['auc_ci'][0]:.3f}, {b['auc_ci'][1]:.3f}] n={b['n']} bads={b['n_bad']} " \
               f"rate={b['bad_rate']:.2%}"
    for name in ("preregistered", "violation_only_deviation"):
        out = res[name]
        print("\n==", name, out["shares"])
        for k, v in out["A_production_on_test"].items():
            print("A", k, f(v))
        print("B", out["B_corruption_as_signal"])
        cw = out["C_clean_world"]
        if "skipped" in cw:
            print("C skipped:", cw["skipped"])
            continue
        print("C train", cw["train_rows"], cw["train_bads"], "val auc", round(cw["val_auc_clean_model"], 3))
        for k in ("clean_model", "production"):
            print("C", k, f(cw["test_clean_rows"][k]))
        print("C diff", cw["test_clean_rows"]["production_minus_clean_model"], cw["clean_model_calibration"])


if __name__ == "__main__":
    main()
