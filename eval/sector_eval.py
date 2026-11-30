"""Subgroup analysis of the Tier-1 financial PD on the REAL out-of-time test set (plan §18.9 "Subgroup").

By SIC division and by year: n, bankruptcies, AUC with stratified bootstrap 95% CI (only when >= 5 bankruptcies),
mean predicted PD vs observed rate. Also: overall AUC with and without Mining, to test whether the OOT-above-CV
gap (validation report §2.1) is driven by the 2015-16 commodity-sector failures.
Run: python -m eval.sector_eval
"""
from __future__ import annotations

import json
import warnings

from eval.model_eval_us import load_frames
from vcmc.config import ROOT, load_config
from vcmc.data import us
from vcmc.eval.metrics import auc, bootstrap_ci
from vcmc.tools.core import load_bundle

warnings.filterwarnings("ignore")
SIC = {"A": "Agriculture, forestry, fishing", "B": "Mining", "C": "Construction", "D": "Manufacturing",
       "E": "Transportation, communications, utilities", "F": "Wholesale trade", "G": "Retail trade",
       "H": "Finance, insurance, real estate", "I": "Services"}
Y = us.TARGET


def row(g, p, cfg) -> dict:
    y = g[Y].to_numpy()
    k = int(y.sum())
    out = {"n": len(g), "bankruptcies": k, "observed_rate": float(y.mean()), "mean_pd": float(p.mean())}
    if k >= 5 and k < len(g):
        out["auc"] = auc(y, p)
        out["auc_ci"] = bootstrap_ci(y, p, auc, 500, cfg["seed"])
    return out


def main():
    cfg = load_config()
    _, s = load_frames(cfg)
    te = s["test"]
    p = load_bundle().fin.predict_pd(te)
    by_div = {d: {"name": SIC.get(d, d), **row(te[te.Division == d], p[(te.Division == d).to_numpy()], cfg)}
              for d in sorted(te.Division.unique())}
    by_year = {int(y): row(te[te[us.TIME] == y], p[(te[us.TIME] == y).to_numpy()], cfg)
               for y in sorted(te[us.TIME].unique())}
    m = (te.Division != "B").to_numpy()
    out = {"overall": row(te, p, cfg), "excluding_mining": row(te[m], p[m], cfg),
           "mining_share_of_bankruptcies": float(te[Y][~m].sum() / te[Y].sum()),
           "by_division": by_div, "by_year": by_year}
    (ROOT / "reports" / "sector_oot.json").write_text(json.dumps(out, indent=2, default=float))
    fmt = lambda r: (f"n={r['n']:5d} bk={r['bankruptcies']:3d} obs={100*r['observed_rate']:.2f}% "  # noqa: E731
                     f"pd={100*r['mean_pd']:.2f}% " + (f"AUC={r['auc']:.3f} [{r['auc_ci'][0]:.3f},{r['auc_ci'][1]:.3f}]"
                                                      if "auc" in r else "AUC n/a"))
    print("overall          ", fmt(out["overall"]))
    print("excluding mining ", fmt(out["excluding_mining"]), "| mining share of bankruptcies",
          round(out["mining_share_of_bankruptcies"], 3))
    for d, r in by_div.items():
        print(f"{d} {r['name'][:30]:30s}", fmt(r))
    for y, r in by_year.items():
        print(y, fmt(r))


if __name__ == "__main__":
    main()
