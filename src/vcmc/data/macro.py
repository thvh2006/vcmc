"""v6 macro / market-stress features (docs/v6_macro_and_stress.md).

- oil_shock_mining: change in log annual-average WTI oil price (year t vs t-1) for Mining rows, 0 otherwise.
- market_mv_growth: median mv_growth over all firms in fiscal year t (a market-wide stress gauge).
- sector_mv_growth: median mv_growth over firms in the same SIC division and year (falls back to the market median
  when the cell is small).
All use only year-t (or earlier) information. Run `python -m vcmc.data.macro` to download and verify the oil file.
"""
from __future__ import annotations

import hashlib
import urllib.request

import numpy as np
import pandas as pd

from vcmc.config import ROOT, load_config

MACRO_FEATURES = ["market_mv_growth", "sector_mv_growth", "oil_shock_mining"]
MACRO_SIGNS = {"market_mv_growth": -1, "sector_mv_growth": -1, "oil_shock_mining": -1}
MINING = "B"


def oil_path(cfg: dict | None = None):
    cfg = cfg or load_config()
    return ROOT / cfg["data"]["raw_dir"] / cfg["macro"]["oil"]["file"]


def download(cfg: dict | None = None, force: bool = False):
    cfg = cfg or load_config()
    p = oil_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    if force or not p.exists():
        urllib.request.urlretrieve(cfg["macro"]["oil"]["url"], p)
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != cfg["macro"]["oil"]["sha256"]:
        raise ValueError(f"oil price file checksum mismatch: {got}")
    return p


def oil_annual(cfg: dict | None = None) -> pd.Series:
    """Annual-average WTI price, indexed by calendar year."""
    d = pd.read_csv(download(cfg), parse_dates=["Date"])
    return d.groupby(d["Date"].dt.year)["Price"].mean()


def add_macro_features(df: pd.DataFrame, cfg: dict | None = None, year_col: str = "fyear",
                       sector_col: str = "Division") -> pd.DataFrame:
    """Return a copy of df with the three macro columns. Needs `mv_growth`, the year and the SIC division."""
    cfg = cfg or load_config()
    out = df.copy()
    yr = out[year_col]
    market = out.groupby(year_col)["mv_growth"].median()
    out["market_mv_growth"] = yr.map(market).to_numpy(float)
    g = out.groupby([sector_col, year_col])["mv_growth"]
    med, n = g.transform("median"), g.transform("count")
    small = n < cfg["macro"]["sector_min_firms"]
    out["sector_mv_growth"] = np.where(small, out["market_mv_growth"], med)
    oil = oil_annual(cfg)
    d_oil = np.log(oil).diff()
    out["oil_shock_mining"] = np.where(out[sector_col].astype(str) == MINING, yr.map(d_oil).to_numpy(float), 0.0)
    return out


if __name__ == "__main__":
    print("downloaded + verified:", download())
    print(oil_annual().loc[2005:2018].round(1).to_dict())
