import numpy as np
import pandas as pd
import pytest

from vcmc.config import load_config
from vcmc.data import polish


@pytest.fixture(scope="session")
def cfg():
    return load_config()


def make_synth(n=1200, bad_rate=0.08, seed=0) -> pd.DataFrame:
    """Small Polish-shaped frame with a weak real signal in X1/X2, for fast data-free tests."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, polish.N_ATTR)), columns=polish.FEATURES)
    z = -1.2 * X["X1"] + 1.0 * X["X2"]
    y = (rng.random(n) < 1 / (1 + np.exp(-(np.log(bad_rate / (1 - bad_rate)) + z)))).astype(int)
    X.loc[rng.random(n) < 0.3, "X37"] = np.nan
    X.loc[rng.random(n) < 0.5, "X21"] = np.nan  # above max_missing_rate? no: 0.5 > 0.4 -> dropped
    df = X.assign(bankrupt=y)
    df.insert(0, "row_id", np.arange(n))
    df["dup_group"] = polish.duplicate_groups(df[polish.FEATURES])
    return df


@pytest.fixture
def synth():
    return make_synth()


@pytest.fixture(scope="session")
def real(cfg):
    try:
        return polish.load(cfg=cfg)
    except FileNotFoundError:
        pytest.skip("raw data not downloaded (python -m vcmc.data.polish)")
