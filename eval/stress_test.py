"""v6 part 2: stress test the production financial PD on the latest portfolio (fiscal 2018). Measurement only.
Shocks are applied to raw statement items of the 2018 rows; ratios are rebuilt exactly as in production
(prior-year rows untouched, so growth features see the shock). Protocol: docs/v6_macro_and_stress.md.
Run: python -m eval.stress_test
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from vcmc.config import ROOT, load_config
from vcmc.data import us
from vcmc.data.us_features import build_features
from vcmc.decision.bands import APPROVE, DECLINE, REFER, band, params_from_config
from vcmc.tools.core import load_bundle

warnings.filterwarnings("ignore")
YEAR = 2018
MINING = "B"
PROFIT = ["ebit", "ebitda", "net_income", "gross_profit"]


def mild(d, m):
    lost = 0.10 * d.loc[m, "revenue"]
    d.loc[m, "revenue"] -= lost
    for c in PROFIT:
        d.loc[m, c] -= 0.3 * lost
    d.loc[m, "market_value"] *= 0.80


def severe(d, m):
    lost = 0.25 * d.loc[m, "revenue"]
    d.loc[m, "revenue"] -= lost
    for c in PROFIT:
        d.loc[m, c] -= 0.3 * lost
    d.loc[m, "market_value"] *= 0.55
    for c in ("total_liabilities", "current_liabilities", "lt_debt"):
        d.loc[m, c] *= 1.10


def commodity(d, m):
    m = m & (d["Division"].astype(str) == MINING)
    hit = 0.15 * d.loc[m, "total_assets"]
    d.loc[m, "revenue"] *= 0.60
    d.loc[m, "market_value"] *= 0.40
    for c in ("ebit", "ebitda", "net_income"):
        d.loc[m, c] -= hit


SCENARIOS = {"mild_downturn": mild, "severe_recession": severe, "commodity_crash": commodity}


def score(raw: pd.DataFrame, b, params, q):
    df = pd.concat([raw, build_features(raw)], axis=1)
    x = df[df[us.TIME] == YEAR].copy()
    x["sic_division"] = x["Division"].astype(str)
    p = b.fin.predict_pd(x)
    lo, hi = b.fin.predict_interval(x, q)
    bands = np.array([band(p[i], params, min(lo[i], p[i]), max(hi[i], p[i]))["band"] for i in range(len(x))])
    return x, p, bands


def summary(x, p, bands, thr, mask=None):
    m = np.ones(len(x), bool) if mask is None else mask
    return {"n": int(m.sum()), "mean_pd": float(p[m].mean()), "median_pd": float(np.median(p[m])),
            "share_fin_weak": float((p[m] >= thr).mean()),
            "bands": {k: float(np.mean(bands[m] == k)) for k in (APPROVE, REFER, DECLINE)}}


def main():
    cfg = load_config()
    b = load_bundle()
    params = params_from_config(cfg)
    q = tuple(cfg["decision"]["uncertainty"]["interval"])
    thr = b.thresholds["fin_weak_pd"]
    raw = us.load(cfg)
    x0, p0, b0 = score(raw, b, params, q)
    mining = (x0["Division"].astype(str) == MINING).to_numpy()
    out = {"protocol": "docs/v6_macro_and_stress.md", "year": YEAR, "model_id": b.fin.model_id,
           "observed_next_year_bankruptcy_rate": float(x0[us.TARGET].mean()),
           "baseline": {"all": summary(x0, p0, b0, thr), "mining": summary(x0, p0, b0, thr, mining)}}
    for name, fn in SCENARIOS.items():
        d = raw.copy()
        fn(d, (d[us.TIME] == YEAR).to_numpy())
        x, p, bb = score(d, b, params, q)
        assert (x[us.ID].to_numpy() == x0[us.ID].to_numpy()).all()
        out[name] = {"all": summary(x, p, bb, thr), "mining": summary(x, p, bb, thr, mining),
                     "pd_ratio_mean": float(p.mean() / p0.mean())}
    (ROOT / "reports" / "stress_test.json").write_text(json.dumps(out, indent=2))
    for k in ["baseline", *SCENARIOS]:
        a, mn = out[k]["all"], out[k]["mining"]
        print(f"{k:17} all: PD {a['mean_pd']:.2%} weak {a['share_fin_weak']:.1%} bands "
              f"{ {kk: round(v, 3) for kk, v in a['bands'].items()} } | mining PD {mn['mean_pd']:.2%} "
              f"weak {mn['share_fin_weak']:.1%} decline {mn['bands'][DECLINE]:.1%}")


if __name__ == "__main__":
    main()
