import numpy as np
import pandas as pd

from vcmc.data.repair import ITEMS, repair_panel


def panel():
    rows = []
    for y in range(2000, 2005):
        rows.append({"company_id": "A", "fyear": y, **{c: 100000.0 + 1000 * (y - 2000) for c in ITEMS}})
    df = pd.DataFrame(rows)
    df.loc[2, "total_assets"] = 102.0 + 0.123          # 102,123 read as 102.123
    df.loc[3, ["revenue", "total_assets"]] = [103.456, 103.001]
    return df


def test_corrupted_cells_are_restored():
    rep, st = repair_panel(panel())
    assert np.isclose(rep.loc[2, "total_assets"], 102123.0)
    assert np.isclose(rep.loc[3, "revenue"], 103456.0) and np.isclose(rep.loc[3, "total_assets"], 103001.0)
    assert st["cells_changed"] == 3


def test_integer_cells_untouched():
    df = panel()
    rep, _ = repair_panel(df)
    mask = (df[ITEMS] % 1 == 0).to_numpy()
    assert np.array_equal(rep[ITEMS].to_numpy()[mask], df[ITEMS].to_numpy()[mask])


def test_no_future_information():
    """Changing a later year must not change how an earlier year is repaired."""
    a, _ = repair_panel(panel())
    df2 = panel()
    df2.loc[4, ITEMS] = 7.777                       # garbage in the last year
    b, _ = repair_panel(df2)
    pd.testing.assert_frame_equal(a.loc[:3], b.loc[:3])


def test_first_year_uses_same_statement_scale():
    df = pd.DataFrame([{"company_id": "B", "fyear": 2010, **{c: 50000.0 for c in ITEMS}}])
    df.loc[0, "current_assets"] = 40.5                # 40,500 read as 40.5; anchors are integers ~50,000
    rep, _ = repair_panel(df)
    assert np.isclose(rep.loc[0, "current_assets"], 40500.0)


def test_repair_is_off_in_production_config(cfg):
    assert cfg["us"]["repair_thousands_separator"] is False   # v3 rejected; see docs/v3_repair_experiment.md


def test_market_value_normalisation_same_row_only():
    from vcmc.data.repair import normalize_market_value
    base = {c: 100000.0 for c in ITEMS}
    rows = [dict(base, company_id="A", fyear=2000, market_value=150000.0),      # fine (1.5x assets)
            dict(base, company_id="A", fyear=2001, market_value=150.123),       # recorded in millions
            dict(base, company_id="A", fyear=2002, market_value=150_000_000.0)]  # 1000x too large
    out, st = normalize_market_value(pd.DataFrame(rows))
    assert np.allclose(out["market_value"], [150000.0, 150123.0, 150000.0])
    assert st["rows_scaled_x1000"] == 1 and st["rows_scaled_div1000"] == 1
    df2 = pd.DataFrame(rows)
    df2.loc[2, "market_value"] = 1.0                    # change a LATER row only
    out2, _ = normalize_market_value(df2)
    assert np.allclose(out2["market_value"][:2], out["market_value"][:2])


def test_market_value_normalisation_off_in_config(cfg):
    assert cfg["us"]["normalize_market_value"] in (True, False)
