"""Repair of the US dataset's thousands-separator errors (point-in-time safe).

Diagnosis (2026-11-30): about a quarter of the cells in each accounting column are exactly 1000x too small and carry
a fractional part ("701,854" read as 701.854). Example, one company's total assets: 740,998 -> 701.854 -> 710,199.

Repair rule per cell, processing each company in fiscal-year order and using ONLY the same statement or the
company's already-repaired PAST values (never later years, which would leak future information):
  - a cell with no fractional part is trusted as-is;
  - a cell with a fractional part has two candidates, v and 1000*v. Pick the one closer (in log10) to
      (a) the same item's repaired value in the previous fiscal year, if there is one; otherwise
      (b) the median scale of the trusted (integer-valued) size items in the same statement;
    if neither reference exists, leave the cell unchanged.
Negative values use their absolute size for the comparison; zero is left alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ITEMS = ["current_assets", "total_assets", "cogs", "lt_debt", "dep_amort", "ebit", "ebitda", "gross_profit",
         "inventory", "current_liabilities", "net_income", "retained_earnings", "receivables", "revenue",
         "market_value", "total_liabilities", "operating_expenses"]
SIZE_ANCHORS = ["total_assets", "total_liabilities", "current_assets", "current_liabilities", "revenue"]


def _closer(v: float, ref: float) -> float:
    a, b = abs(v), abs(v) * 1000
    if a == 0 or ref <= 0:
        return v
    return v * 1000 if abs(np.log10(b / ref)) < abs(np.log10(a / ref)) else v


def repair_panel(df: pd.DataFrame, id_col: str = "company_id", time_col: str = "fyear") -> tuple[pd.DataFrame, dict]:
    out = df.sort_values([id_col, time_col]).copy()
    vals = out[ITEMS].to_numpy(float)
    ids = out[id_col].to_numpy()
    years = out[time_col].to_numpy()
    frac = np.abs(vals - np.round(vals)) > 1e-9
    changed = np.zeros_like(vals, dtype=bool)
    via_prev = via_row = 0
    prev_row, prev_id, prev_year = None, None, None
    anchor_idx = [ITEMS.index(c) for c in SIZE_ANCHORS]
    for i in range(len(out)):
        consecutive = prev_id == ids[i] and prev_year == years[i] - 1
        trusted = [abs(vals[i, j]) for j in anchor_idx if not frac[i, j] and vals[i, j] != 0]
        row_ref = float(np.median(trusted)) if trusted else None
        for j in range(len(ITEMS)):
            if not frac[i, j] or vals[i, j] == 0:
                continue
            v = vals[i, j]
            if consecutive and prev_row is not None and prev_row[j] != 0:
                new = _closer(v, abs(prev_row[j]))
                via_prev += new != v
            elif row_ref is not None and j in anchor_idx:
                new = _closer(v, row_ref)
                via_row += new != v
            else:
                new = v
            if new != v:
                vals[i, j] = new
                changed[i, j] = True
        prev_row, prev_id, prev_year = vals[i].copy(), ids[i], years[i]
    out[ITEMS] = vals
    stats = {"cells_changed": int(changed.sum()), "cells_total": int(changed.size),
             "share_cells_changed": float(changed.mean()), "rows_touched": float(changed.any(axis=1).mean()),
             "changed_via_previous_year": int(via_prev), "changed_via_same_statement": int(via_row),
             "by_item": {c: float(changed[:, j].mean()) for j, c in enumerate(ITEMS)}}
    return out.reindex(df.index), stats


def normalize_market_value(df: pd.DataFrame, center: float = 0.0, window: tuple = (-2.0, 1.5)) -> tuple:
    """Put market_value on the same unit as the other items (USD thousand), using the same statement only.

    Diagnosis (2026-11-30): log10(market_value / total_assets) is tri-modal with modes about 3 decades apart
    (~ -3, ~ 0, ~ +3): market value recorded in millions for some rows, and total assets 1000x too small in others.
    For each row, the reference scale is the median of the trusted (integer-valued) size items in the SAME statement.
    Among scales {1, 1000, 1/1000} we pick the one that puts log10(MV * s / ref) inside the plausible window and
    closest to `center`. Rows without a trusted reference are left unchanged. No labels, no other years are used.
    """
    out = df.copy()
    anchors = out[SIZE_ANCHORS].to_numpy(float)
    trusted = np.where((np.abs(anchors - np.round(anchors)) < 1e-9) & (anchors > 0), anchors, np.nan)
    ref = np.nanmedian(trusted, axis=1)
    mv = out["market_value"].to_numpy(float)
    best = np.ones(len(out))
    with np.errstate(divide="ignore", invalid="ignore"):
        cands = np.stack([np.log10(mv * s / ref) for s in (1.0, 1000.0, 0.001)], axis=1)
    scales = np.array([1.0, 1000.0, 0.001])
    inside = (cands >= window[0]) & (cands <= window[1])
    dist = np.where(inside, np.abs(cands - center), np.inf)
    ok = np.isfinite(dist).any(axis=1) & np.isfinite(ref) & (mv > 0)
    pick = np.argmin(np.where(np.isfinite(dist), dist, 1e9), axis=1)
    best[ok] = scales[pick[ok]]
    out["market_value"] = mv * best
    stats = {"rows_scaled_x1000": int((best == 1000.0).sum()), "rows_scaled_div1000": int((best == 0.001).sum()),
             "rows_unchanged": int((best == 1.0).sum()), "share_changed": float((best != 1.0).mean())}
    return out, stats
