"""Leakage screen: a single feature that nearly separates the classes is treated as suspected leakage."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def univariate_auc(X: pd.DataFrame, y) -> pd.Series:
    y = np.asarray(y)
    out = {}
    for c in X.columns:
        v = X[c].astype(float).replace([np.inf, -np.inf], np.nan)
        v = v.fillna(v.median() if v.notna().any() else 0.0)
        if v.nunique() < 2:
            out[c] = 0.5
            continue
        a = roc_auc_score(y, v)
        out[c] = max(a, 1 - a)
    return pd.Series(out).sort_values(ascending=False)


def screen(X: pd.DataFrame, y, threshold: float) -> dict[str, float]:
    """Return {feature: auc} for features above threshold. Empty dict = pass."""
    a = univariate_auc(X, y)
    return a[a > threshold].round(4).to_dict()
