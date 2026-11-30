"""v6 part 1: do macro / market-stress features help through a shock? Rolling-origin backtest on 1999-2014 only.
Protocol fixed before running: docs/v6_macro_and_stress.md. Run: python -m eval.macro_backtest
"""
from __future__ import annotations

import json
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from eval.model_eval_us import load_frames
from vcmc.config import ROOT, load_config
from vcmc.data import us
from vcmc.data.catalog import monotone_constraints
from vcmc.data.macro import MACRO_SIGNS, add_macro_features
from vcmc.data.preprocess import FinancialPreprocessor
from vcmc.data.us_features import FEATURES_US
from vcmc.eval import metrics
from vcmc.models.calibration import Calibrator

warnings.filterwarnings("ignore")
Y, T = us.TARGET, us.TIME
VARIANTS = {"base": [], "+market": ["market_mv_growth"], "+sector": ["sector_mv_growth"],
            "+oil": ["oil_shock_mining"], "+market+oil": ["market_mv_growth", "oil_shock_mining"]}
YEARS = list(range(2004, 2015))
LAST_DECISION_YEAR = 2014


class _MonoHGB(HistGradientBoostingClassifier):
    """Maps the constraint dict onto whichever columns survive preprocessing (as production's _MonotoneHGB)."""

    cons: dict = {}   # set per instance after construction (keeps sklearn's __init__ introspection intact)

    def fit(self, X, y, sample_weight=None):
        self.monotonic_cst = {c: s for c, s in self.cons.items() if c in X.columns} or None
        return super().fit(X, y, sample_weight)


def make_model(cfg, extra, seed):
    p, g = cfg["preprocess"], cfg["models"]["gbm"]
    feats = FEATURES_US + extra
    cons = {**monotone_constraints("us"), **{k: v for k, v in MACRO_SIGNS.items() if k in extra}}
    pre = FinancialPreprocessor(features=feats, derive="none", winsor_lower=p["winsor_lower"],
                                winsor_upper=p["winsor_upper"], missing_flag_min_rate=p["missing_flag_min_rate"],
                                max_missing_rate=p["max_missing_rate"], impute=False, scale=False, add_flags=False)
    clf = _MonoHGB(
        max_depth=g["max_depth"], learning_rate=g["learning_rate"], max_iter=g["max_iter"],
        l2_regularization=g["l2_regularization"], min_samples_leaf=g["min_samples_leaf"], early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=30, random_state=seed)
    clf.cons = {c: s for c, s in cons.items() if c in feats}
    return Pipeline([("pre", pre), ("clf", clf)]), feats


def score_year(cfg, df, extra, year):
    """Fit on years <= year-4, Platt on year-3..year-2 (labels known by then), score `year`."""
    fit, cal, sc = df[df[T] <= year - 4], df[df[T].between(year - 3, year - 2)], df[df[T] == year]
    m, feats = make_model(cfg, extra, cfg["seed"])
    m.fit(fit[feats], fit[Y])
    c = Calibrator("platt", float(fit[Y].mean())).fit(m.predict_proba(cal[feats])[:, 1], cal[Y])
    return sc[Y].to_numpy(), c.transform(m.predict_proba(sc[feats])[:, 1]), sc["Division"].to_numpy()


def main():
    cfg = load_config()
    df, _ = load_frames(cfg)
    df = add_macro_features(df, cfg)
    assert df[T].max() >= LAST_DECISION_YEAR
    dec = df[df[T] <= LAST_DECISION_YEAR]           # the 2015-2018 test years are never touched here

    res = {}
    for name, extra in VARIANTS.items():
        ys, ps, divs, per_year = [], [], [], {}
        for yr in YEARS:
            y, p, d = score_year(cfg, dec, extra, yr)
            per_year[yr] = {"n": int(len(y)), "bads": int(y.sum()), "observed": float(y.mean()),
                            "mean_pd": float(p.mean()), "logloss": metrics.logloss(y, p),
                            "auc": metrics.auc(y, p) if 0 < y.sum() < len(y) else None}
            ys.append(y)
            ps.append(p)
            divs.append(d)
        y, p, d = np.concatenate(ys), np.concatenate(ps), np.concatenate(divs)
        mine = d == "B"
        res[name] = {"pooled": {"logloss": metrics.logloss(y, p), "auc": metrics.auc(y, p),
                                "brier": metrics.brier(y, p), "n": int(len(y)), "bads": int(y.sum())},
                     "mining": {"n": int(mine.sum()), "bads": int(y[mine].sum()), "observed": float(y[mine].mean()),
                                "mean_pd": float(p[mine].mean())},
                     "per_year": per_year}
        print(f"{name:12} logloss {res[name]['pooled']['logloss']:.5f} auc {res[name]['pooled']['auc']:.4f} "
              f"mining obs {res[name]['mining']['observed']:.2%} pd {res[name]['mining']['mean_pd']:.2%}")

    base = res["base"]
    rule = {}
    for name in VARIANTS:
        if name == "base":
            continue
        r = res[name]
        wins = sum(r["per_year"][yr]["logloss"] < base["per_year"][yr]["logloss"] for yr in YEARS)
        rel = 1 - r["pooled"]["logloss"] / base["pooled"]["logloss"]
        d_auc = r["pooled"]["auc"] - base["pooled"]["auc"]
        rule[name] = {"logloss_improvement_rel": rel, "years_better": wins, "auc_change": d_auc,
                      "passes": bool(rel >= 0.01 and wins >= 7 and d_auc >= -0.005)}
    best = min((n for n in VARIANTS if n != "base"), key=lambda n: res[n]["pooled"]["logloss"])
    adopt = rule[best]["passes"]
    out = {"protocol": "docs/v6_macro_and_stress.md", "scored_years": YEARS, "variants": VARIANTS,
           "results": res, "rule": rule, "best_variant": best, "adopted": best if adopt else None}
    (ROOT / "reports" / "macro_backtest.json").write_text(json.dumps(out, indent=2, default=float))
    print("rule", json.dumps(rule, indent=1, default=float))
    print("best", best, "ADOPT" if adopt else "not adopted")
    for yr in (2007, 2008, 2009):
        print(yr, {n: (round(res[n]["per_year"][yr]["mean_pd"], 4), round(res[n]["per_year"][yr]["observed"], 4))
                   for n in VARIANTS})


if __name__ == "__main__":
    main()
