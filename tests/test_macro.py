import numpy as np
import pandas as pd

from vcmc.config import load_config
from vcmc.data.macro import add_macro_features, oil_annual


def _panel():
    rows = []
    for year in (2014, 2015, 2016):
        for i in range(40):
            rows.append({"fyear": year, "Division": "B" if i < 35 else "D", "mv_growth": 0.01 * i - (year - 2014)})
    return pd.DataFrame(rows)


def test_oil_file_matches_known_history():
    oil = oil_annual(load_config())
    assert 90 < oil[2014] < 100 and 40 < oil[2015] < 55   # the 2015 oil collapse


def test_oil_shock_only_for_mining_and_negative_in_2015():
    m = add_macro_features(_panel(), load_config())
    assert (m.loc[m.Division != "B", "oil_shock_mining"] == 0).all()
    assert (m.loc[(m.Division == "B") & (m.fyear == 2015), "oil_shock_mining"] < -0.5).all()


def test_market_feature_uses_same_year_only():
    cfg = load_config()
    a = add_macro_features(_panel(), cfg)
    p = _panel()
    p.loc[p.fyear == 2016, "mv_growth"] = 99.0          # change only the future year
    b = add_macro_features(p, cfg)
    early = a.fyear < 2016
    assert np.allclose(a.loc[early, "market_mv_growth"], b.loc[early, "market_mv_growth"])
    assert np.allclose(a.loc[early, "sector_mv_growth"], b.loc[early, "sector_mv_growth"])


def test_small_sector_falls_back_to_market_median():
    m = add_macro_features(_panel(), load_config())
    d = m[m.Division == "D"]                              # 5 firms per year < 30
    assert np.allclose(d["sector_mv_growth"], d["market_mv_growth"])
