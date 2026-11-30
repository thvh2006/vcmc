"""PD calibration methods (plan §18.5). Fit on val, evaluate on test. Never fit on the set you evaluate.

- none:        raw model score
- platt:       logistic regression of y on logit(score)
- isotonic:    isotonic regression of y on score
- prior_shift: Bayes adjustment, logit(p') = logit(p) + logit(pi_target) - logit(pi_train). No fitting on labels
               beyond the target rate.
- scaled_pd:   p' = p * pi_target / mean(p). Negative control: fixes the mean, distorts the shape (Tasche).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


@dataclass
class Calibrator:
    method: str
    train_rate: float
    target_rate: float | None = None
    params: dict = field(default_factory=dict)
    _model: object = None

    def fit(self, p_val, y_val) -> Calibrator:
        p_val, y_val = np.asarray(p_val, float), np.asarray(y_val, int)
        if self.target_rate is None:
            self.target_rate = float(y_val.mean())
        if self.method == "platt":
            m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_val).reshape(-1, 1), y_val)
            self._model = m
            self.params = {"a": float(m.intercept_[0]), "b": float(m.coef_[0, 0])}
        elif self.method == "isotonic":
            self._model = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(p_val, y_val)
        elif self.method == "scaled_pd":
            self.params = {"k": self.target_rate / max(float(p_val.mean()), EPS)}
        elif self.method == "prior_shift":
            self.params = {"shift": float(logit(self.target_rate) - logit(self.train_rate))}
        elif self.method != "none":
            raise KeyError(self.method)
        return self

    def transform(self, p):
        p = np.asarray(p, float)
        if self.method == "none":
            return p
        if self.method == "platt":
            return self._model.predict_proba(logit(p).reshape(-1, 1))[:, 1]
        if self.method == "isotonic":
            return self._model.predict(p)
        if self.method == "scaled_pd":
            return np.clip(p * self.params["k"], EPS, 1 - EPS)
        return sigmoid(logit(p) + self.params["shift"])


def calibration_slope_intercept(y, p) -> tuple[float, float]:
    """Logistic recalibration on the evaluation set: slope 1, intercept 0 = perfectly calibrated."""
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), np.asarray(y, int))
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def reliability_table(y, p, bins: int = 10) -> list[dict]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p)
    rows = []
    for idx in np.array_split(order, bins):
        rows.append({"n": int(len(idx)), "mean_pd": float(p[idx].mean()), "observed_dr": float(y[idx].mean())})
    return rows
