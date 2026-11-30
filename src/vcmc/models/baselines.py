"""Baseline ladder, steps 1-4 of plan §18.3 (WoE scorecard and leaf-encoding challenger come later).

GBM backend: sklearn HistGradientBoosting (shallow GBM, native NaN handling, monotone constraints).
XGBoost needs libomp on macOS and is not installed here; swapping it in is a later, optional step.
"""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from vcmc.data.catalog import monotone_constraints
from vcmc.data.preprocess import FinancialPreprocessor
from vcmc.data.us_features import FEATURES_US


def gbm_backend() -> str:
    return "sklearn_hgb"


def _pre(cfg: dict, linear: bool, dataset: str) -> FinancialPreprocessor:
    p = cfg["preprocess"]
    feats = None if dataset == "polish" else FEATURES_US
    return FinancialPreprocessor(
        features=feats, derive="polish" if dataset == "polish" else "none",
        winsor_lower=p["winsor_lower"], winsor_upper=p["winsor_upper"],
        missing_flag_min_rate=p["missing_flag_min_rate"], max_missing_rate=p["max_missing_rate"],
        impute=linear, scale=linear, add_flags=linear,
    )


class _MonotoneHGB(HistGradientBoostingClassifier):
    """HGB that maps catalog monotone constraints onto whatever columns it is fit on."""

    _dataset = "polish"

    def fit(self, X, y, sample_weight=None):
        cons = monotone_constraints(self._dataset)
        self.monotonic_cst = {c: s for c, s in cons.items() if c in X.columns} or None
        return super().fit(X, y, sample_weight)


class _MonotoneHGBUS(_MonotoneHGB):
    _dataset = "us"


def _gbm(cfg: dict, seed: int, monotone: bool, dataset: str = "polish"):
    g = cfg["models"]["gbm"]
    mono_cls = _MonotoneHGBUS if dataset == "us" else _MonotoneHGB
    cls = mono_cls if monotone else HistGradientBoostingClassifier
    return cls(max_depth=g["max_depth"], learning_rate=g["learning_rate"], max_iter=g["max_iter"],
               l2_regularization=g["l2_regularization"], min_samples_leaf=g["min_samples_leaf"],
               early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, random_state=seed)


def build(name: str, cfg: dict, seed: int, dataset: str = "polish") -> Pipeline:
    if name == "lr":
        clf = LogisticRegression(C=1.0, max_iter=5000)
        return Pipeline([("pre", _pre(cfg, True, dataset)), ("clf", clf)])
    if name == "lr_balanced":
        clf = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")
        return Pipeline([("pre", _pre(cfg, True, dataset)), ("clf", clf)])
    if name == "gbm":
        return Pipeline([("pre", _pre(cfg, False, dataset)), ("clf", _gbm(cfg, seed, False, dataset))])
    if name == "gbm_monotone":
        return Pipeline([("pre", _pre(cfg, False, dataset)), ("clf", _gbm(cfg, seed, True, dataset))])
    raise KeyError(name)


MODEL_NAMES = ["lr", "lr_balanced", "gbm", "gbm_monotone"]
