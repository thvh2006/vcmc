"""Financial feature preprocessing. Every learned parameter is fit on train only (plan §17.1.2)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from vcmc.data.polish import FEATURES


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Pure function: adds catalog-derived features. Does not mutate input."""
    out = df.copy()
    x10 = out["X10"]
    out["neg_equity"] = (x10 <= 0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["roe"] = np.where(x10 > 0, out["X1"] / x10, np.nan)
    return out


class FinancialPreprocessor(BaseEstimator, TransformerMixin):
    """inf -> NaN, derived features, winsorize, missing flags, optional impute + scale.

    Tree models use impute=False, scale=False (they split on NaN natively).
    """

    def __init__(
        self,
        features: Optional[list] = None,
        winsor_lower: float = 0.01,
        winsor_upper: float = 0.99,
        missing_flag_min_rate: float = 0.01,
        max_missing_rate: float = 0.40,
        impute: bool = True,
        scale: bool = True,
        add_flags: bool = True,
        derive: str = "polish",
    ):
        self.features = features
        self.winsor_lower = winsor_lower
        self.winsor_upper = winsor_upper
        self.missing_flag_min_rate = missing_flag_min_rate
        self.max_missing_rate = max_missing_rate
        self.impute = impute
        self.scale = scale
        self.add_flags = add_flags
        self.derive = derive  # "polish" adds ROE / neg_equity from X1, X10; "none" = features precomputed

    def _base(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.derive == "polish":
            X = add_derived(X)
        cols = self.features or (FEATURES + ["roe", "neg_equity"])
        X = X[cols].astype(float)
        return X.replace([np.inf, -np.inf], np.nan)

    def fit(self, X: pd.DataFrame, y=None):
        B = self._base(X)
        miss = B.isna().mean()
        self.dropped_ = sorted(miss[miss > self.max_missing_rate].index.tolist())
        self.cols_ = [c for c in B.columns if c not in self.dropped_]
        B = B[self.cols_]
        self.lo_ = B.quantile(self.winsor_lower)
        self.hi_ = B.quantile(self.winsor_upper)
        self.flag_cols_ = (
            [c for c in self.cols_ if miss[c] >= self.missing_flag_min_rate] if self.add_flags else []
        )
        C = B.clip(self.lo_, self.hi_, axis=1)
        self.median_ = C.median()
        F = C.fillna(self.median_)
        self.mean_ = F.mean()
        self.std_ = F.std(ddof=0).replace(0, 1.0)
        self.feature_names_out_ = self.cols_ + [f"{c}__missing" for c in self.flag_cols_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        B = self._base(X)[self.cols_]
        flags = B[self.flag_cols_].isna().astype(float).add_suffix("__missing")
        C = B.clip(self.lo_, self.hi_, axis=1)
        if self.impute:
            C = C.fillna(self.median_)
        if self.scale:
            C = (C - self.mean_) / self.std_
        return pd.concat([C, flags], axis=1)[self.feature_names_out_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)

    def params(self) -> dict:
        """Serializable fitted parameters, stored in the model artifact."""
        return {
            "dropped": self.dropped_,
            "missing_flags": self.flag_cols_,
            "winsor_lo": self.lo_.round(8).to_dict(),
            "winsor_hi": self.hi_.round(8).to_dict(),
        }
