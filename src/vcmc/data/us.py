"""Loader for the US public-companies bankruptcy dataset (Lombardo et al. 2022, CC BY 4.0).

Run `python -m vcmc.data.us` to download and verify.

Label note (found in week 2): the CSV's `status_label` is constant per company. Every fiscal year of a company
that eventually filed Chapter 7/11 is marked "failed". The repo README describes a one-year-ahead label,
so we derive one: `bankrupt_next_fy` = 1 on the last observed fiscal year of a failed company, else 0.
Assumption: a failed company's last row is the fiscal year before its filing. If years are missing at the
end of a series, the true horizon for that row is longer than one year.
"""
from __future__ import annotations

import hashlib
import urllib.request

import numpy as np
import pandas as pd

from vcmc.config import ROOT, load_config

TARGET = "bankrupt_next_fy"
ID, TIME = "company_id", "fyear"


def path(cfg: dict | None = None):
    cfg = cfg or load_config()
    return ROOT / cfg["data"]["raw_dir"] / cfg["us"]["file"]


def download(cfg: dict | None = None, force: bool = False):
    cfg = cfg or load_config()
    p = path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    if force or not p.exists():
        urllib.request.urlretrieve(cfg["us"]["url"], p)
    verify(cfg)
    return p


def verify(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    got = hashlib.sha256(path(cfg).read_bytes()).hexdigest()
    if got != cfg["us"]["sha256"]:
        raise ValueError(f"US dataset checksum mismatch: {got}")


def derive_label(df: pd.DataFrame) -> pd.Series:
    ever = df["status_label"].eq("failed")
    last = df.groupby(ID)[TIME].transform("max")
    return (ever & (df[TIME] == last)).astype(int)


def load(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    p = path(cfg)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run `python -m vcmc.data.us`")
    raw = pd.read_csv(p)
    df = raw.rename(columns={"company_name": ID, **cfg["us"]["columns"]})
    df[TIME] = df[TIME].astype(int)
    if not np.allclose(df["revenue"], df["net_sales"]):
        raise ValueError("revenue and net_sales differ; revisit the column mapping")
    df = df.drop(columns=["net_sales"])
    df["_acct_violation_raw"] = accounting_violations(df).any(axis=1)
    if cfg["us"].get("repair_thousands_separator", False):
        from vcmc.data.repair import repair_panel
        df, _ = repair_panel(df, ID, TIME)
    if cfg["us"].get("normalize_market_value", False):
        from vcmc.data.repair import normalize_market_value
        df, _ = normalize_market_value(df)
    df[TARGET] = derive_label(df)
    # status_label is a company-level hindsight flag: keep it out of any feature set.
    df = df.rename(columns={"status_label": "_ever_failed_hindsight"})
    df["_acct_violation"] = accounting_violations(df).any(axis=1)   # after repair; data-quality flag, never a feature
    return df.sort_values([ID, TIME]).reset_index(drop=True)


def accounting_violations(df: pd.DataFrame) -> pd.DataFrame:
    """Accounting identities that must hold in a clean balance sheet. ~40% of rows break at least one, mostly from
    shifted decimal points in single cells (e.g. 740,998 -> 701.85 between years). Flagged, not repaired (v3 work)."""
    return pd.DataFrame({
        "total_liab_lt_current_liab": df.total_liabilities < df.current_liabilities * 0.999,
        "current_assets_gt_total_assets": df.current_assets > df.total_assets * 1.001,
        "total_liab_lt_lt_debt": df.total_liabilities < df.lt_debt * 0.999,
        "inventory_gt_current_assets": df.inventory > df.current_assets * 1.001,
        "receivables_gt_current_assets": df.receivables > df.current_assets * 1.001,
    })


def oot_split(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for name, (a, b) in cfg["us"]["oot"].items():
        out[name] = df[df[TIME].between(a, b)].reset_index(drop=True)
    return out


if __name__ == "__main__":
    print("downloaded + verified:", download())
