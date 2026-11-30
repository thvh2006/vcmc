import numpy as np
import pytest

from vcmc.models.calibration import Calibrator, calibration_slope_intercept, logit, sigmoid


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    z = rng.normal(-4, 1.2, 60_000)
    p_true = sigmoid(z)
    y = (rng.random(len(z)) < p_true).astype(int)
    return p_true, y


def test_prior_shift_formula():
    c = Calibrator("prior_shift", train_rate=0.04, target_rate=0.01).fit([0.1, 0.2], [0, 1])
    p = 0.04
    assert np.isclose(c.transform([p])[0], 0.01)   # a score at the train base rate maps to the target rate


def test_platt_is_identity_on_calibrated_scores(data):
    p, y = data
    c = Calibrator("platt", train_rate=float(y.mean())).fit(p, y)
    assert abs(c.params["b"] - 1) < 0.1 and abs(c.params["a"]) < 0.4


def test_platt_fixes_overconfident_scores(data):
    p, y = data
    over = sigmoid(2 * logit(p))                      # too extreme
    slope_before, _ = calibration_slope_intercept(y, over)
    c = Calibrator("platt", train_rate=float(y.mean())).fit(over[:30_000], y[:30_000])
    slope_after, _ = calibration_slope_intercept(y[30_000:], c.transform(over[30_000:]))
    assert slope_before < 0.6 and abs(slope_after - 1) < 0.1


def test_scaled_pd_matches_mean(data):
    p, y = data
    c = Calibrator("scaled_pd", train_rate=0.0, target_rate=0.05).fit(p, y)
    assert np.isclose(c.transform(p).mean(), 0.05, rtol=1e-3)


def test_isotonic_monotone(data):
    p, y = data
    c = Calibrator("isotonic", 0.0).fit(p, y)
    grid = np.linspace(p.min(), p.max(), 200)
    assert np.all(np.diff(c.transform(grid)) >= 0)


def test_target_rate_defaults_to_val_rate(data):
    p, y = data
    c = Calibrator("prior_shift", train_rate=0.02).fit(p, y)
    assert np.isclose(c.target_rate, y.mean())


def test_unknown_method():
    with pytest.raises(KeyError):
        Calibrator("magic", 0.1).fit([0.1], [0])
