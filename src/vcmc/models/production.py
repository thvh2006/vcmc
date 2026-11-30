"""Production scorer: the objects the tools call. Built by `python -m eval.build_production`.

- FinModel: the REAL Tier-1 (GBM-monotone + Platt) plus a bootstrap ensemble for a PD interval.
- FacilityModel: SYNTHETIC Tier-1 non-financial + Tier-2, trained on the simulator, with the real financial model
  frozen as an input. Its PD is labelled SYNTHETIC everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from vcmc.data.us_features import FEATURES_US
from vcmc.models.calibration import Calibrator, logit, sigmoid


def centred_interval(point: np.ndarray, members: np.ndarray, q, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Interval = point estimate shifted by `scale` x the ensemble's spread around its own median, in log-odds.
    scale > 1 widens the interval to cover what the refits cannot see (calibrated on SYNTHETIC truth, v5).
    Bootstrap refits are biased (duplicated rows inside OOF folds), so their raw quantiles need not bracket the
    point estimate; only their SPREAD is used."""
    L = logit(members)
    med = np.median(L, axis=1)
    lo = sigmoid(logit(point) + scale * (np.quantile(L, q[0], axis=1) - med))
    hi = sigmoid(logit(point) + scale * (np.quantile(L, q[1], axis=1) - med))
    return lo, hi


@dataclass
class FinModel:
    model: object
    calibrator: Calibrator
    ensemble: list = field(default_factory=list)   # [(model, calibrator)]
    model_id: str = ""
    sector_shift: dict = field(default_factory=dict)   # SIC division -> log-odds shift (fitted on val)

    def _shift(self, X: pd.DataFrame) -> np.ndarray:
        shifts = getattr(self, "sector_shift", {}) or {}
        if "sic_division" not in X or not shifts:
            return np.zeros(len(X))
        return X["sic_division"].map(shifts).fillna(0.0).to_numpy(float)

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        p = self.calibrator.transform(self.model.predict_proba(X[FEATURES_US])[:, 1])
        s = self._shift(X)
        return sigmoid(logit(p) + s) if s.any() else p

    def predict_interval(self, X: pd.DataFrame, q=(0.1, 0.9)) -> tuple[np.ndarray, np.ndarray]:
        if not self.ensemble:
            p = self.predict_pd(X)
            return p, p
        P = np.column_stack([c.transform(m.predict_proba(X[FEATURES_US])[:, 1]) for m, c in self.ensemble])
        return centred_interval(self.predict_pd(X), P, q)   # spread is unchanged by a constant shift


@dataclass
class FacilityModel:
    two_tier: object                                 # TwoTierModel with fin_model = FinModel
    ensemble: list = field(default_factory=list)     # [TwoTierModel] refits on bootstrap samples
    model_id: str = ""
    synthetic: bool = True
    interval_scale: float = 1.0                      # v5: calibrated so the interval covers the true PD ~80%

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.two_tier.predict(df)

    def predict_interval(self, df: pd.DataFrame, q=(0.1, 0.9)) -> tuple[np.ndarray, np.ndarray]:
        if not self.ensemble:
            p = self.predict(df)["pd_facility"].to_numpy()
            return p, p
        P = self.member_pds(df)
        return centred_interval(self.predict(df)["pd_facility"].to_numpy(), P, q, getattr(self, "interval_scale", 1.0))

    def member_pds(self, df: pd.DataFrame) -> np.ndarray:
        return np.column_stack([m.predict(df)["pd_facility"].to_numpy() for m in self.ensemble])


@dataclass
class ProductionBundle:
    fin: FinModel
    facility: FacilityModel
    thresholds: dict
    meta: dict
