from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import yaml

HERE = Path(__file__).parent
CATALOGS = {"polish": HERE / "feature_catalog.yaml", "us": HERE / "feature_catalog_us.yaml"}
CODE = {"polish": [HERE / "preprocess.py"], "us": [HERE / "preprocess.py", HERE / "us_features.py", HERE / "repair.py"]}
CATALOG_PATH = CATALOGS["polish"]


@lru_cache(maxsize=4)
def load_catalog(dataset: str = "polish") -> dict:
    with open(CATALOGS[dataset], encoding="utf-8") as f:
        return yaml.safe_load(f)


def kept_features(dataset: str = "polish") -> list[str]:
    return [f["name"] for f in load_catalog(dataset)["features"] if f["status"] == "kept"]


def expected_signs(dataset: str = "polish") -> dict[str, int]:
    return {f["name"]: int(f["expected_sign"]) for f in load_catalog(dataset)["features"]}


def monotone_constraints(dataset: str = "polish") -> dict[str, int]:
    return {f["name"]: int(f["expected_sign"]) for f in load_catalog(dataset)["features"] if f["monotone"]}


def feature_set_hash(dataset: str = "polish") -> str:
    """Hash of catalog + feature code. Model artifacts store this; a mismatch on load must fail."""
    h = hashlib.sha256(CATALOGS[dataset].read_bytes())
    for p in CODE[dataset]:
        h.update(p.read_bytes())
    return f"{load_catalog(dataset)['version']}-{h.hexdigest()[:12]}"
