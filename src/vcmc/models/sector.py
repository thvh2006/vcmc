"""Sector (SIC division) calibration shift for the financial PD. Fitted on VAL; see eval/sector_calibration.py.
logit(p') = logit(p) + w_d * [logit(observed_d) - logit(mean_pd_d)],  w_d = k_d / (k_d + 20)."""
from __future__ import annotations

import numpy as np

from vcmc.models.calibration import logit

CREDIBILITY_K = 20.0
SIC = {"A": "Agriculture, forestry, fishing", "B": "Mining", "C": "Construction", "D": "Manufacturing",
       "E": "Transportation, communications, utilities", "F": "Wholesale trade", "G": "Retail trade",
       "H": "Finance, insurance, real estate", "I": "Services", "J": "Public administration"}


def fit_shifts(divisions, y, p) -> dict[str, float]:
    divisions, y, p = np.asarray(divisions), np.asarray(y), np.asarray(p, float)
    out = {}
    for d in sorted(set(divisions)):
        m = divisions == d
        k, n = int(y[m].sum()), int(m.sum())
        obs = (k + 0.5) / (n + 1)
        w = k / (k + CREDIBILITY_K)
        out[str(d)] = float(w * (logit(obs) - logit(p[m].mean())))
    return out
