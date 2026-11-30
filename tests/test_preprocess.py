import numpy as np
import pandas as pd

from vcmc.data import polish
from vcmc.data.preprocess import FinancialPreprocessor, add_derived

F = polish.FEATURES


def test_add_derived_edge_cases():
    df = pd.DataFrame({c: [0.0] * 4 for c in F})
    df["X1"] = [0.1, 0.1, 0.1, 0.1]
    df["X10"] = [0.5, 0.0, -0.2, np.nan]
    out = add_derived(df)
    assert np.isclose(out.loc[0, "roe"], 0.2)
    assert out["roe"].iloc[1:].isna().all()          # zero / negative / missing equity -> NaN
    assert out["neg_equity"].tolist() == [0, 1, 1, 0]
    assert "roe" not in df.columns                    # pure: input untouched


def test_inf_becomes_nan_and_flags(synth):
    d = synth.copy()
    d.loc[:5, "X4"] = np.inf
    p = FinancialPreprocessor(impute=False, scale=False).fit(d[F])
    out = p.transform(d[F])
    assert not np.isinf(out.to_numpy()).any()
    assert "X37__missing" in out.columns


def test_drops_high_missing(synth):
    p = FinancialPreprocessor().fit(synth[F])
    assert "X21" in p.dropped_ and "X21" not in p.transform(synth[F]).columns


def test_linear_output_has_no_nan(synth):
    out = FinancialPreprocessor(impute=True, scale=True).fit_transform(synth[F])
    assert not out.isna().any().any()


def test_winsorize_bounds_from_train(synth):
    p = FinancialPreprocessor(impute=False, scale=False, add_flags=False).fit(synth[F])
    extreme = synth[F].copy()
    extreme["X1"] = 1e9
    assert (p.transform(extreme)["X1"] == p.hi_["X1"]).all()


def test_fit_on_train_only(synth):
    """Transforming different data must not change learned parameters (plan §17.8)."""
    tr, va = synth.iloc[:800], synth.iloc[800:]
    p = FinancialPreprocessor().fit(tr[F])
    before = p.params()
    p.transform(va[F] * 100)
    assert p.params() == before
    p2 = FinancialPreprocessor().fit(pd.concat([tr, va * 100])[F])
    assert p2.params() != before


def test_reproducible_feature_matrix(synth):
    a = FinancialPreprocessor().fit_transform(synth[F])
    b = FinancialPreprocessor().fit_transform(synth[F])
    h = lambda x: pd.util.hash_pandas_object(x, index=False).sum()  # noqa: E731
    assert h(a) == h(b)
