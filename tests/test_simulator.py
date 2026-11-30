import numpy as np
import pandas as pd
import pytest

from vcmc.data.us_features import FEATURES_US
from vcmc.eval.metrics import auc
from vcmc.models.two_tier import TwoTierModel
from vcmc.simulator.world import FACILITY_FEATURES, NONFIN_FEATURES, simulate


@pytest.fixture(scope="module")
def pool():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(3000, len(FEATURES_US))), columns=FEATURES_US)


def test_deterministic_and_labelled_synthetic(cfg, pool):
    a = simulate(cfg, pool, n=2000, seed=1)
    b = simulate(cfg, pool, n=2000, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert a.attrs["SYNTHETIC"] is True


def test_true_pd_hits_target_rate(cfg, pool):
    w = simulate(cfg, pool, n=5000, seed=2)
    assert np.isclose(w["_truth_pd"].mean(), cfg["simulator"]["target_bad_rate"], atol=1e-6)


def test_truth_columns_are_not_features(cfg, pool):
    for col in NONFIN_FEATURES + FACILITY_FEATURES + FEATURES_US:
        assert not col.startswith("_truth_")


def test_new_to_bank_has_no_amount_to_debt(cfg, pool):
    w = simulate(cfg, pool, n=3000, seed=3)
    new = w.is_new_to_bank == 1
    assert w.loc[new, "log_amount_to_existing_debt"].isna().all()
    assert w.loc[~new, "log_amount_to_existing_debt"].notna().all()
    assert (w.loc[new, "n_prior_facilities"] == 0).all()


def test_latent_drives_nonfin_signals(cfg, pool):
    w = simulate(cfg, pool, n=20000, seed=4)
    assert np.corrcoef(w["_truth_z"], w["tax_enforcement_36m"])[0, 1] > 0.1
    assert np.corrcoef(w["_truth_z"], w["business_outlook_score"])[0, 1] < -0.3


@pytest.fixture(scope="module")
def fitted(cfg, pool):
    w = simulate(cfg, pool, n=8000, seed=5)
    tr, te = w.iloc[:6000].reset_index(drop=True), w.iloc[6000:].reset_index(drop=True)
    oof = TwoTierModel(cfg, seed=0, folds=3).fit(tr)
    leak = TwoTierModel(cfg, seed=0, folds=3, stacking="in_sample").fit(tr)
    return tr, te, oof, leak


def test_tier2_beats_single_tier1(fitted):
    _, te, m, _ = fitted
    p = m.predict(te)
    assert ((p.pd_facility > 0) & (p.pd_facility < 1)).all()
    a2 = auc(te["default"], p.pd_facility)
    assert a2 > auc(te["default"], p.pd_nonfin) and a2 > auc(te["default"], p.pd_fin) - 0.01


def test_oof_logits_differ_from_in_sample(fitted):
    tr, _, m, leak = fitted
    assert not np.allclose(m.oof_.values, leak.oof_.values)


def test_in_sample_stacking_overstates_train_fit(fitted):
    """Leakage signature: Tier 2 trusts in-sample Tier-1 logits more (bigger weights)."""
    _, _, m, leak = fitted
    co, cl = m.tier2_coefficients(), leak.tier2_coefficients()
    assert cl["fin_logit"] + cl["nonfin_logit"] > co["fin_logit"] + co["nonfin_logit"]


def test_bad_stacking_mode_rejected(cfg):
    with pytest.raises(ValueError):
        TwoTierModel(cfg, stacking="whatever").fit(simulate(cfg, pd.DataFrame(
            np.zeros((500, len(FEATURES_US))), columns=FEATURES_US), n=500, seed=0))
