"""Point-in-time ratio features for the US panel.

Rules:
- A row's features use only that company's statements for the same or EARLIER fiscal years.
- Lag features use the prior row only if it is exactly fyear - 1 (gaps -> NaN, flagged by has_prev_fy).
- Division by zero or by a non-positive denominator where the sign has no meaning -> NaN.
Building features before the time split is safe because nothing looks forward in time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vcmc.data.us import ID, TIME


def _div(a, b, positive_den: bool = True):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = (b > 0) if positive_den else (b != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, a / np.where(ok, b, 1.0), np.nan)


def _slog(x):
    x = np.asarray(x, float)
    return np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values([ID, TIME]).copy()
    ta, tl, rev = d.total_assets, d.total_liabilities, d.revenue
    book_eq = ta - tl
    f = pd.DataFrame(index=d.index)
    # size
    f["log_total_assets"] = _slog(ta)
    f["log_revenue"] = _slog(rev)
    f["log_market_value"] = _slog(d.market_value)
    # structure / leverage
    f["liab_to_assets"] = _div(tl, ta)
    f["lt_debt_to_assets"] = _div(d.lt_debt, ta)
    f["cur_liab_to_liab"] = _div(d.current_liabilities, tl)
    f["mv_equity_to_liab"] = _div(d.market_value, tl)          # Altman X4
    f["re_to_assets"] = _div(d.retained_earnings, ta)          # Altman X2
    f["neg_book_equity"] = (book_eq <= 0).astype(float)
    # liquidity
    f["current_ratio"] = _div(d.current_assets, d.current_liabilities)
    f["quick_ratio"] = _div(d.current_assets - d.inventory, d.current_liabilities)
    f["wc_to_assets"] = _div(d.current_assets - d.current_liabilities, ta)   # Altman X1
    # profitability
    f["roa"] = _div(d.net_income, ta)
    f["ebit_to_assets"] = _div(d.ebit, ta)                     # Altman X3
    f["ebitda_to_liab"] = _div(d.ebitda, tl)
    f["roe"] = _div(d.net_income, book_eq)                     # NaN when book equity <= 0
    f["gross_margin"] = _div(d.gross_profit, rev)
    f["ebitda_margin"] = _div(d.ebitda, rev)
    f["net_margin"] = _div(d.net_income, rev)
    f["opex_to_revenue"] = _div(d.operating_expenses, rev)
    # efficiency
    f["asset_turnover"] = _div(rev, ta)                        # Altman X5
    f["inventory_to_revenue"] = _div(d.inventory, rev)
    f["receivables_to_revenue"] = _div(d.receivables, rev)
    f["dep_amort_to_assets"] = _div(d.dep_amort, ta)
    # history and growth (strictly backward-looking)
    g = d.groupby(ID, sort=False)
    prev_fy = g[TIME].shift(1)
    has_prev = (prev_fy == d[TIME] - 1)
    f["has_prev_fy"] = has_prev.astype(float)
    f["years_of_history"] = g.cumcount().astype(float)

    def lag(col):
        return g[col].shift(1).where(has_prev)

    f["revenue_growth"] = _div(rev - lag("revenue"), lag("revenue"))
    f["assets_growth"] = _div(ta - lag("total_assets"), lag("total_assets"))
    f["mv_growth"] = _div(d.market_value - lag("market_value"), lag("market_value"))
    f["d_roa"] = f["roa"] - _div(lag("net_income"), lag("total_assets"))
    f["d_liab_to_assets"] = f["liab_to_assets"] - _div(lag("total_liabilities"), lag("total_assets"))
    f = f.replace([np.inf, -np.inf], np.nan)
    return f.reindex(df.index)


# Excluded from the model: years_of_history and has_prev_fy. Positives are, by construction of the label,
# the LAST row of a series, so row-position features pick up the labelling rule (univariate AUC 0.65).
EXCLUDED = {"years_of_history": "label-construction artifact", "has_prev_fy": "label-construction artifact"}

FEATURES_US = [
    "log_total_assets", "log_revenue", "log_market_value",
    "liab_to_assets", "lt_debt_to_assets", "cur_liab_to_liab", "mv_equity_to_liab", "re_to_assets",
    "neg_book_equity", "current_ratio", "quick_ratio", "wc_to_assets",
    "roa", "ebit_to_assets", "ebitda_to_liab", "roe", "gross_margin", "ebitda_margin", "net_margin",
    "opex_to_revenue", "asset_turnover", "inventory_to_revenue", "receivables_to_revenue", "dep_amort_to_assets",
    "revenue_growth", "assets_growth", "mv_growth", "d_roa", "d_liab_to_assets",
]
