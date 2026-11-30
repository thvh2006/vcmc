"""Loader for the UCI Polish Companies Bankruptcy dataset (CC BY 4.0).

Run `python -m vcmc.data.polish` to download and verify checksums.
"""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from vcmc.config import ROOT, load_config

N_ATTR = 64
FEATURES = [f"X{i}" for i in range(1, N_ATTR + 1)]
TARGET = "bankrupt"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return ROOT / cfg["data"]["raw_dir"]


def download(cfg: dict | None = None, force: bool = False) -> Path:
    """Download the zip, verify its checksum, extract, verify each file."""
    cfg = cfg or load_config()
    pc = cfg["data"]["polish"]
    out = raw_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    z = out / "polish.zip"
    if force or not z.exists():
        urllib.request.urlretrieve(pc["url"], z)
    got = _sha256(z)
    if got != pc["zip_sha256"]:
        raise ValueError(f"zip checksum mismatch: {got}")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(out)
    verify(cfg)
    return out


def verify(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    for name, meta in cfg["data"]["polish"]["files"].items():
        p = raw_dir(cfg) / name
        got = _sha256(p)
        if got != meta["sha256"]:
            raise ValueError(f"{name}: checksum mismatch {got}")


def parse_arff(text: str) -> pd.DataFrame:
    """Minimal ARFF reader for this dataset (numeric attrs, '?' = missing, class {0,1})."""
    lines = text.splitlines()
    attrs, start = [], None
    for i, line in enumerate(lines):
        s = line.strip()
        low = s.lower()
        if low.startswith("@attribute"):
            attrs.append(s.split()[1])
        elif low == "@data":
            start = i + 1
            break
    if start is None:
        raise ValueError("no @data section")
    body = "\n".join(lines[start:])
    df = pd.read_csv(io.StringIO(body), header=None, na_values="?", comment="%")
    if df.shape[1] != len(attrs):
        raise ValueError(f"expected {len(attrs)} columns, got {df.shape[1]}")
    # Attr1..Attr64 -> X1..X64 (UCI naming), class -> bankrupt
    df.columns = [f"X{a[4:]}" if a.startswith("Attr") else (TARGET if a == "class" else a) for a in attrs]
    if TARGET in df:
        df[TARGET] = df[TARGET].astype(int)
    return df


def load(name: str | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """Load one horizon file. Adds `row_id` and `dup_group` (exact-duplicate feature rows)."""
    cfg = cfg or load_config()
    name = name or cfg["data"]["polish"]["primary_file"]
    path = raw_dir(cfg) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m vcmc.data.polish`")
    df = parse_arff(path.read_text(encoding="utf-8", errors="replace"))
    df.insert(0, "row_id", np.arange(len(df)))
    df["dup_group"] = duplicate_groups(df[FEATURES])
    return df


def duplicate_groups(X: pd.DataFrame) -> np.ndarray:
    """Group id per row; rows with identical feature vectors share a group.

    The data has no company ID, so exact duplicates are the only identity signal we have.
    Keeping them in the same fold stops trivial train/test leakage.
    """
    key = pd.util.hash_pandas_object(X.round(8).fillna(-1e300), index=False)
    return pd.factorize(key)[0]


if __name__ == "__main__":
    print("downloaded + verified:", download())
