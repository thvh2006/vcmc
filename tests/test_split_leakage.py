import numpy as np

from tests.conftest import make_synth
from vcmc.data import leakage, polish
from vcmc.data.preprocess import FinancialPreprocessor
from vcmc.data.split import holdout_split, repeated_cv
from vcmc.eval.metrics import auc
from vcmc.models.baselines import build

F = polish.FEATURES


def test_duplicate_groups_never_cross_split():
    df = make_synth()
    df = df.loc[np.r_[np.arange(len(df)), np.arange(50)]].reset_index(drop=True)  # inject exact dups
    df["dup_group"] = polish.duplicate_groups(df[F])
    dev, test = holdout_split(df, 0.2, seed=1)
    assert not set(dev.dup_group) & set(test.dup_group)
    for _, tr, va in repeated_cv(dev, 5, 2, seed=1):
        assert not set(dev.dup_group.iloc[tr]) & set(dev.dup_group.iloc[va])


def test_holdout_is_stratified(synth):
    dev, test = holdout_split(synth, 0.2, seed=3)
    assert abs(dev.bankrupt.mean() - test.bankrupt.mean()) < 0.02


def test_leakage_canary_is_caught(synth, cfg):
    """A feature carrying the label must trip the screen (plan §17.8)."""
    rng = np.random.default_rng(0)
    d = synth.copy()
    d["X64"] = d["bankrupt"] + rng.normal(0, 0.05, len(d))
    X = FinancialPreprocessor(impute=False, scale=False, add_flags=False).fit_transform(d[F])
    flagged = leakage.screen(X, d.bankrupt, cfg["leakage"]["univariate_auc_alarm"])
    assert "X64" in flagged


def test_clean_synthetic_passes_screen(synth, cfg):
    X = FinancialPreprocessor(impute=False, scale=False, add_flags=False).fit_transform(synth[F])
    assert leakage.screen(X, synth.bankrupt, cfg["leakage"]["univariate_auc_alarm"]) == {}


def test_canary_inflates_model_auc(synth, cfg):
    """End-to-end: the model AUC must jump when a canary is present, proving the eval would notice."""
    dev, test = holdout_split(synth, 0.25, seed=0)
    base = auc(test.bankrupt, build("lr", cfg, 0).fit(dev[F], dev.bankrupt).predict_proba(test[F])[:, 1])
    rng = np.random.default_rng(1)
    for d in (dev, test):
        d["X64"] = d["bankrupt"] + rng.normal(0, 0.05, len(d))
    leak = auc(test.bankrupt, build("lr", cfg, 0).fit(dev[F], dev.bankrupt).predict_proba(test[F])[:, 1])
    assert leak > max(base + 0.1, cfg["eval"]["sanity_auc_high"])


def test_real_data_passes_screen(real, cfg):
    X = FinancialPreprocessor(impute=False, scale=False, add_flags=False).fit_transform(real[F])
    assert leakage.screen(X, real.bankrupt, cfg["leakage"]["univariate_auc_alarm"]) == {}
