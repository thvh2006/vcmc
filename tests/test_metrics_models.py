import numpy as np
import pytest

from vcmc.data import polish
from vcmc.eval import metrics
from vcmc.models.baselines import MODEL_NAMES, build

F = polish.FEATURES


def test_metric_basics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    assert metrics.auc(y, p) == 1.0 and metrics.gini(y, p) == 1.0 and metrics.ks(y, p) == 1.0
    assert metrics.brier(y, p) == pytest.approx(0.025)


def test_ece_zero_when_calibrated():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.3, 200_000)
    y = (rng.random(len(p)) < p).astype(int)
    assert metrics.ece(y, p) < 0.005


def test_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.uniform(0, 0.7, 500), 0, 1)
    lo, hi = metrics.bootstrap_ci(y, p, metrics.auc, n=300, seed=1)
    assert lo <= metrics.auc(y, p) <= hi


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=20_000)
    assert metrics.psi(a, rng.normal(size=20_000)) < 0.01
    assert metrics.psi(a, rng.normal(1.0, size=20_000)) > 0.25


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_fit_and_are_deterministic(name, synth, cfg):
    p1 = build(name, cfg, 0).fit(synth[F], synth.bankrupt).predict_proba(synth[F])[:, 1]
    p2 = build(name, cfg, 0).fit(synth[F], synth.bankrupt).predict_proba(synth[F])[:, 1]
    assert np.allclose(p1, p2)
    assert ((p1 > 0) & (p1 < 1)).all()
    assert metrics.auc(synth.bankrupt, p1) > 0.7   # recovers the planted X1/X2 signal


def test_monotone_constraint_respected(synth, cfg):
    m = build("gbm_monotone", cfg, 0).fit(synth[F], synth.bankrupt)
    row = synth[F].iloc[[0] * 21].copy()
    row["X1"] = np.linspace(-3, 3, 21)  # X1 = ROA, expected sign -1
    p = m.predict_proba(row)[:, 1]
    assert np.all(np.diff(p) <= 1e-12)
