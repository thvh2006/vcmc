"""Data contract: schema + plausibility checks. Fails loudly if the input drifts from what we built on."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from vcmc.data.polish import FEATURES, TARGET


@dataclass
class ContractReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def check_polish(df: pd.DataFrame) -> ContractReport:
    r = ContractReport()
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        r.errors.append(f"missing columns: {missing_cols}")
        return r
    if not set(df[TARGET].unique()) <= {0, 1}:
        r.errors.append("target not binary")
    for c in FEATURES:
        if not pd.api.types.is_numeric_dtype(df[c]):
            r.errors.append(f"{c} not numeric")
    X = df[FEATURES]
    n_inf = int(np.isinf(X.to_numpy(dtype=float)).sum())
    if n_inf:
        r.warnings.append(f"{n_inf} infinite values")
    # X29 = log(total assets): must be finite and in a plausible range
    x29 = df["X29"].dropna()
    if len(x29) and (x29.min() < -5 or x29.max() > 15):
        r.warnings.append(f"X29 (log total assets) range [{x29.min():.2f}, {x29.max():.2f}] looks odd")
    # X2 = total liabilities / total assets: negative is impossible
    neg_x2 = int((df["X2"] < 0).sum())
    if neg_x2:
        r.warnings.append(f"X2 (liabilities/assets) < 0 in {neg_x2} rows")
    dup = int(df.duplicated(subset=FEATURES).sum())
    conflicting = (
        int(df.groupby("dup_group")[TARGET].nunique().gt(1).sum()) if "dup_group" in df else 0
    )
    r.stats = {
        "n_rows": int(len(df)),
        "n_bad": int(df[TARGET].sum()),
        "bad_rate": float(df[TARGET].mean()),
        "n_duplicate_feature_rows": dup,
        "n_duplicate_groups_with_conflicting_labels": conflicting,
        "missing_rate_by_col": X.isna().mean().round(4).to_dict(),
    }
    if conflicting:
        r.warnings.append(f"{conflicting} duplicate groups carry conflicting labels")
    return r
