"""Sector calibration experiment (follow-up to eval/sector_eval.py).

Method (fixed before results were read):
  logit(p') = logit(p) + w_d * [logit(observed_d) - logit(mean_pd_d)]   per SIC division d, fitted on VAL 2012-2014
  credibility weight w_d = k_d / (k_d + 20), k_d = val bankruptcies in d (few defaults -> little adjustment)
Decision rule: adopt only if TEST log-loss improves and no division's calibration error gets worse by > 0.5 pp.
The test set has already been used for earlier candidates; this is one more, disclosed, look.
Run: python -m eval.sector_calibration
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from eval.model_eval_us import load_frames
from vcmc.config import ROOT, load_config
from vcmc.data import us
from vcmc.eval import metrics
from vcmc.models.calibration import logit, sigmoid
from vcmc.models.sector import fit_shifts
from vcmc.tools.core import load_bundle

warnings.filterwarnings("ignore")
Y, K = us.TARGET, 20.0


def main():
    cfg = load_config()
    _, s = load_frames(cfg)
    va, te = s["val"], s["test"]
    fin = load_bundle().fin
    saved = getattr(fin, "sector_shift", {})
    fin.sector_shift = {}                    # evaluate against the un-shifted model
    pv, pt = fin.predict_pd(va), fin.predict_pd(te)
    fin.sector_shift = saved
    fitted = fit_shifts(va.Division, va[Y], pv)
    shift = {}
    for d in sorted(va.Division.unique()):
        m = (va.Division == d).to_numpy()
        k = int(va[Y][m].sum())
        shift[d] = {"val_n": int(m.sum()), "val_bankruptcies": k, "weight": k / (k + K), "delta_logit": fitted[d]}
    adj = np.array([shift.get(d, {"delta_logit": 0.0})["delta_logit"] for d in te.Division])
    pa = sigmoid(logit(pt) + adj)
    y = te[Y].to_numpy()
    by_div = {}
    worse = []
    for d in sorted(te.Division.unique()):
        m = (te.Division == d).to_numpy()
        o = float(y[m].mean())
        e0, e1 = abs(pt[m].mean() - o), abs(pa[m].mean() - o)
        by_div[d] = {"n": int(m.sum()), "bankruptcies": int(y[m].sum()), "observed": o,
                     "mean_pd_before": float(pt[m].mean()), "mean_pd_after": float(pa[m].mean()),
                     "abs_error_before": float(e0), "abs_error_after": float(e1)}
        if e1 > e0 + 0.005:
            worse.append(d)
    before = {k: metrics.METRICS[k](y, pt) for k in ("auc", "brier", "logloss", "ece")}
    after = {k: metrics.METRICS[k](y, pa) for k in ("auc", "brier", "logloss", "ece")}
    adopt = after["logloss"] < before["logloss"] and not worse
    out = {"method": "per-division log-odds shift fitted on val, credibility weight k/(k+20)",
           "shifts": shift, "test_before": before, "test_after": after, "by_division_test": by_div,
           "divisions_worse_by_more_than_0.5pp": worse, "adopted": adopt}
    (ROOT / "reports" / "sector_calibration.json").write_text(json.dumps(out, indent=2, default=float))
    print("shifts:", {d: (v["val_bankruptcies"], round(v["delta_logit"], 2)) for d, v in shift.items()})
    print("before", {k: round(v, 5) for k, v in before.items()})
    print("after ", {k: round(v, 5) for k, v in after.items()})
    for d, r in by_div.items():
        print(d, r["n"], r["bankruptcies"], f"obs {100*r['observed']:.2f}% pd {100*r['mean_pd_before']:.2f}% -> "
              f"{100*r['mean_pd_after']:.2f}%")
    print("worse:", worse, "ADOPT:", adopt)


if __name__ == "__main__":
    main()
