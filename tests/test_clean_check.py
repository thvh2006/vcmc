import pandas as pd

from eval.clean_subset_eval import suspect_flags
from vcmc.data import us
from vcmc.data.repair import ITEMS


def _frame():
    rows = []
    for cid, year, viol in [("A", 2000, False), ("A", 2001, True), ("A", 2002, False),
                            ("B", 2000, False), ("B", 2001, False)]:
        r = {c: 1000.0 for c in ITEMS}
        r.update({us.ID: cid, us.TIME: year, "_acct_violation": viol})
        rows.append(r)
    return pd.DataFrame(rows)


def test_clean_requires_clean_prior_year():
    df = _frame()
    sus, clean = suspect_flags(df, "violation_only")
    assert list(sus) == [False, True, False, False, False]
    # A-2002 is itself fine but its prior year is suspect, so its lagged features are not clean
    assert list(clean) == [True, False, False, True, True]


def test_preregistered_flags_fractional_cells():
    df = _frame()
    df.loc[3, ITEMS[0] if ITEMS[0] != "market_value" else ITEMS[1]] = 701.854
    sus, _ = suspect_flags(df, "preregistered")
    assert sus[3] and not sus[4]


def test_market_value_decimals_are_not_suspect():
    df = _frame()
    df["market_value"] = 1234.5678
    sus, _ = suspect_flags(df, "preregistered")
    assert sus.sum() == 1   # only the identity violation
