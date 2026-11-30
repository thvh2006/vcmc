"""Splits. Polish data has no calendar time or company ID -> this is NOT out-of-time validation.

Exact-duplicate feature rows are kept in the same fold (group = dup_group).
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def holdout_split(
    df: pd.DataFrame, test_size: float, seed: int, target: str = "bankrupt", group: str = "dup_group"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_splits = int(round(1 / test_size))
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(sgk.split(df, df[target], df[group]))
    return df.iloc[dev_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def repeated_cv(
    df: pd.DataFrame, folds: int, repeats: int, seed: int, target: str = "bankrupt", group: str = "dup_group"
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    for r in range(repeats):
        sgk = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + r)
        for tr, va in sgk.split(df, df[target], df[group]):
            yield r, tr, va
