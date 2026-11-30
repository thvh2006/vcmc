import numpy as np
import pandas as pd
import pytest

from vcmc.data import us
from vcmc.data.catalog import kept_features, monotone_constraints
from vcmc.data.us_features import FEATURES_US, _div, build_features
from vcmc.models.baselines import build


def toy_panel():
    rows = []
    for cid, years, failed in [("A", [2000, 2001, 2002], True), ("B", [2000, 2002, 2003], False)]:
        for i, y in enumerate(years):
            rows.append({us.ID: cid, us.TIME: y, "status_label": "failed" if failed else "alive",
                         "current_assets": 50 + i, "total_assets": 100 + 10 * i, "cogs": 60, "lt_debt": 20,
                         "dep_amort": 5, "ebit": 10 - 5 * i, "ebitda": 15, "gross_profit": 30, "inventory": 10,
                         "current_liabilities": 25, "net_income": 5 - 4 * i, "retained_earnings": 40,
                         "receivables": 15, "revenue": 90 + 5 * i, "market_value": 120,
                         "total_liabilities": 60 + 20 * i, "operating_expenses": 70})
    return pd.DataFrame(rows)


def test_label_only_on_last_row_of_failed_company():
    d = toy_panel()
    y = us.derive_label(d)
    assert y.tolist() == [0, 0, 1, 0, 0, 0]


def test_lag_requires_consecutive_year():
    f = build_features(toy_panel())
    assert np.isnan(f.loc[0, "revenue_growth"])                    # first row
    assert np.isclose(f.loc[1, "revenue_growth"], 95 / 90 - 1)
    assert np.isnan(f.loc[4, "revenue_growth"])                    # B: 2000 -> 2002 gap
    assert not np.isnan(f.loc[5, "revenue_growth"])                # B: 2002 -> 2003


def test_features_do_not_look_forward():
    """Future canary: changing a later year must not change earlier features."""
    d = toy_panel()
    base = build_features(d)
    d2 = d.copy()
    d2.loc[2, ["revenue", "net_income", "total_assets", "market_value"]] = [1e9, -1e9, 1e9, 1.0]
    after = build_features(d2)
    pd.testing.assert_frame_equal(base.loc[[0, 1, 3, 4, 5]], after.loc[[0, 1, 3, 4, 5]])


def test_safe_division():
    out = _div([1, 1, 1], [2, 0, -1])
    assert out[0] == 0.5 and np.isnan(out[1]) and np.isnan(out[2])


def test_hindsight_label_is_not_a_feature():
    assert not any("ever_failed" in f or "status" in f for f in FEATURES_US)
    assert "years_of_history" not in FEATURES_US and "has_prev_fy" not in FEATURES_US


def test_us_catalog_matches_code():
    assert kept_features("us") == FEATURES_US
    assert set(monotone_constraints("us")) <= set(FEATURES_US)


def test_us_monotone_model(cfg):
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES_US))), columns=FEATURES_US)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-3 - 1.5 * X["roa"])))).astype(int)
    m = build("gbm_monotone", cfg, 0, "us").fit(X, y)
    row = X.iloc[[0] * 15].copy()
    row["roa"] = np.linspace(-3, 3, 15)
    assert np.all(np.diff(m.predict_proba(row)[:, 1]) <= 1e-12)


@pytest.fixture(scope="module")
def real_us(cfg):
    try:
        return us.load(cfg)
    except FileNotFoundError:
        pytest.skip("US data not downloaded (python -m vcmc.data.us)")


def test_real_us_counts_and_label(real_us, cfg):
    us.verify(cfg)
    assert len(real_us) == 78682
    assert real_us[us.TARGET].sum() == 609
    assert real_us.groupby(us.ID)[us.TARGET].sum().le(1).all()
    assert "net_sales" not in real_us


def test_real_us_oot_split_disjoint_years(real_us, cfg):
    s = us.oot_split(real_us, cfg)
    assert s["train"][us.TIME].max() < s["val"][us.TIME].min() <= s["val"][us.TIME].max() < s["test"][us.TIME].min()
    assert sum(len(v) for v in s.values()) == len(real_us)


def test_accounting_identity_flag_is_reported_not_a_feature(real_us):
    assert "_acct_violation" in real_us and "_acct_violation" not in FEATURES_US
    rate = real_us["_acct_violation"].mean()
    assert 0.3 < rate < 0.5          # documented: ~40% of rows; if this changes, update data/README.md
