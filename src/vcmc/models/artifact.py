"""Model artifacts: pickled model + JSON metadata. Loading fails if the feature set changed (plan §4b.3)."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import sklearn

from vcmc.data.catalog import feature_set_hash


class FeatureSetMismatch(RuntimeError):
    pass


def save(obj, meta: dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "sklearn": sklearn.__version__}
    with open(directory / "model.pkl", "wb") as f:
        pickle.dump(obj, f)
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
    return directory


def load(directory: Path, dataset: str = "us"):
    meta = json.loads((directory / "meta.json").read_text())
    current = feature_set_hash(dataset)
    if meta.get("feature_set") != current:
        raise FeatureSetMismatch(f"artifact built on {meta.get('feature_set')}, code is {current}")
    with open(directory / "model.pkl", "rb") as f:  # trusted: written by this project only
        return pickle.load(f), meta
