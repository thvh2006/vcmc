import numpy as np
import pandas as pd
import pytest

from vcmc.data import contract, polish
from vcmc.data.catalog import feature_set_hash, kept_features, load_catalog

ARFF = """@relation t
@attribute Attr1 numeric
@attribute Attr2 numeric
@attribute class {0,1}
@data
0.1,?,0
-0.2,0.5,1
"""


def test_parse_arff_missing_and_types():
    df = polish.parse_arff(ARFF)
    assert list(df.columns) == ["X1", "X2", "bankrupt"]
    assert np.isnan(df.loc[0, "X2"])
    assert df["bankrupt"].dtype.kind == "i"


def test_parse_arff_rejects_no_data():
    with pytest.raises(ValueError):
        polish.parse_arff("@relation x\n@attribute a numeric\n")


def test_duplicate_groups_share_id():
    X = pd.DataFrame({"a": [1.0, 1.0, 2.0, np.nan, np.nan], "b": [0, 0, 0, 1, 1]})
    g = polish.duplicate_groups(X)
    assert g[0] == g[1] and g[3] == g[4] and g[0] != g[2]


def test_catalog_covers_all_raw_features():
    names = kept_features()
    assert set(polish.FEATURES) <= set(names)
    assert {"roe", "neg_equity"} <= set(names)
    for f in load_catalog()["features"]:
        assert f["expected_sign"] in (-1, 0, 1)
        assert not (f["monotone"] and f["expected_sign"] == 0), f["name"]


def test_feature_set_hash_stable():
    assert feature_set_hash() == feature_set_hash()
    assert feature_set_hash().startswith("feature_set_v1-")


def test_contract_flags_missing_column(synth):
    r = contract.check_polish(synth.drop(columns=["X5"]))
    assert not r.ok


def test_real_data_matches_uci_counts(real):
    # UCI: 5thYear (1-year horizon) = 5910 statements, 410 bankrupt
    r = contract.check_polish(real)
    assert r.ok, r.errors
    assert r.stats["n_rows"] == 5910 and r.stats["n_bad"] == 410


def test_checksums(cfg, real):
    polish.verify(cfg)
