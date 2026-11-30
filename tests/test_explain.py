import json

import numpy as np
import pandas as pd
import pytest

from vcmc.data.us_features import FEATURES_US
from vcmc.models import artifact
from vcmc.models.baselines import build
from vcmc.models.calibration import Calibrator, logit
from vcmc.models.explain import (
    calibrate_contributions,
    contributions,
    group_reason_codes,
    reason_code_facts,
    reason_codes,
)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES_US))), columns=FEATURES_US)
    X.loc[rng.random(n) < 0.1, "revenue_growth"] = np.nan
    y = (rng.random(n) < 1 / (1 + np.exp(-(-3 - 1.5 * X["roa"] + 1.0 * X["liab_to_assets"])))).astype(int)
    return X, y


@pytest.mark.parametrize("name", ["gbm_monotone", "lr"])
def test_contributions_are_additive(name, data, cfg):
    X, y = data
    m = build(name, cfg, 0, "us").fit(X, y)
    c, base = contributions(m, X.iloc[:200])
    raw = logit(m.predict_proba(X.iloc[:200])[:, 1])
    assert np.allclose(base + c.sum(1), raw, atol=1e-6)


def test_platt_scaled_contributions_match_calibrated_logit(data, cfg):
    X, y = data
    m = build("gbm_monotone", cfg, 0, "us").fit(X, y)
    p = m.predict_proba(X)[:, 1]
    cal = Calibrator("platt", float(y.mean())).fit(p, y)
    c, base = contributions(m, X.iloc[:100])
    cc, cb = calibrate_contributions(c, base, cal.params)
    assert np.allclose(cb + cc.sum(1), logit(cal.transform(p[:100])), atol=1e-6)


def test_reason_codes_find_planted_drivers(data, cfg):
    X, y = data
    m = build("gbm_monotone", cfg, 0, "us").fit(X, y)
    c, _ = contributions(m, X)
    i = int(np.argmax(m.predict_proba(X)[:, 1]))
    codes = reason_codes(c.iloc[i], X.iloc[i], k=3)
    assert {"roa", "liab_to_assets"} & {r["feature"] for r in codes}
    assert all(r["direction"] == "increases_risk" for r in codes if r["contribution_logit"] > 0)


def test_group_codes_sum_member_contributions(data, cfg):
    X, y = data
    m = build("gbm_monotone", cfg, 0, "us").fit(X, y)
    c, _ = contributions(m, X.iloc[:50])
    g = group_reason_codes(c.iloc[0], X.iloc[0], k=10)
    assert np.isclose(sum(r["contribution_logit"] for r in g), c.iloc[0].sum())
    assert [r["rank"] for r in g] == list(range(1, len(g) + 1))


def test_reason_code_facts_shape():
    codes = [{"rank": 1, "feature": "roa", "direction": "increases_risk", "contribution_logit": 0.5, "value": -0.1}]
    facts = reason_code_facts(codes, "m_v1")
    assert {f["id"] for f in facts} == {"driver_1_name", "driver_1_direction", "driver_1_contribution_logit",
                                        "driver_1_value"}
    assert all(f["source_tool"] == "explain_case" and f["tool_version"] == "m_v1" for f in facts)


def test_artifact_roundtrip_and_feature_set_guard(tmp_path, data, cfg):
    from vcmc.data.catalog import feature_set_hash
    X, y = data
    m = build("lr", cfg, 0, "us").fit(X, y)
    artifact.save(m, {"feature_set": feature_set_hash("us")}, tmp_path)
    loaded, meta = artifact.load(tmp_path)
    assert np.allclose(loaded.predict_proba(X[:5]), m.predict_proba(X[:5]))
    meta["feature_set"] = "feature_set_us_v0-deadbeef"
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(artifact.FeatureSetMismatch):
        artifact.load(tmp_path)
