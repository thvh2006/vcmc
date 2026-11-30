import json

import pytest

from vcmc.audit.log import AuditLog
from vcmc.decision.bands import APPROVE, DECLINE, REFER, BandParams, band, params_from_config
from vcmc.decision.overrides import Override, OverrideRejected, validate
from vcmc.decision.rules import apply_rules, hard_stops

P = BandParams(net_margin=0.025, lgd=0.45, approve_ratio=0.5)


def test_breakeven_formula():
    assert P.pd_star == pytest.approx(0.025 / 0.475)
    assert P.approve_below == pytest.approx(0.5 * 0.025 / 0.475)


def test_breakeven_is_zero_expected_profit():
    pd_ = P.pd_star
    assert (1 - pd_) * P.net_margin - pd_ * P.lgd == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("pd_,lo,hi,expected", [
    (0.005, 0.003, 0.008, APPROVE),
    (0.03, 0.02, 0.04, REFER),          # between thresholds
    (0.05, 0.04, 0.07, REFER),          # interval crosses PD*
    (0.09, 0.06, 0.12, DECLINE),        # even pd_low above PD*
    (0.02, 0.01, 0.06, REFER),          # point would approve, interval says unsure
])
def test_bands(pd_, lo, hi, expected):
    assert band(pd_, P, lo, hi)["band"] == expected


def test_band_monotone_in_pd():
    order = {APPROVE: 0, REFER: 1, DECLINE: 2}
    bands = [order[band(p / 1000, P)["band"]] for p in range(0, 300)]
    assert bands == sorted(bands)


def test_band_input_validation():
    with pytest.raises(ValueError):
        band(1.5, P)
    with pytest.raises(ValueError):
        band(0.05, P, 0.06, 0.07)


def test_scenarios_from_config(cfg):
    c, b = params_from_config(cfg, "conservative"), params_from_config(cfg, "balanced")
    assert b.pd_star > c.pd_star


TH = {"fin_weak_pd": 0.01, "large_log_amount": 9.0}


def test_strict_rule_tightens_only_approve(cfg):
    case = {"log_amount": 10.0, "is_new_to_bank": 0, "n_prior_facilities": 0}
    assert apply_rules(APPROVE, case, 0.02, TH, cfg)["final_band"] == REFER
    assert apply_rules(APPROVE, case, 0.005, TH, cfg)["final_band"] == APPROVE    # not weak
    assert apply_rules(DECLINE, case, 0.02, TH, cfg)["final_band"] == DECLINE     # never loosens


def test_fin_pd_alone_never_declines(cfg):
    case = {"log_amount": 12.0, "is_new_to_bank": 1, "n_prior_facilities": 5}
    assert apply_rules(APPROVE, case, 0.99, TH, cfg)["final_band"] == REFER


def test_hard_stops(cfg):
    assert hard_stops({"tax_enforcement_36m": 1}, cfg) == ["hard_stop:tax_enforcement_36m"]
    assert hard_stops({"debt_group": 3}, cfg) == ["hard_stop:debt_group"]
    assert hard_stops({"debt_group": 2, "tax_arrears_36m": 0}, cfg) == []
    assert apply_rules(APPROVE, {"related_party_bad_count": 2}, 0.0, TH, cfg)["final_band"] == REFER


def ov(f, t, code="GROUP_SUPPORT", user="analyst1"):
    return Override("c1", f, t, user, code)


def test_override_matrix(cfg):
    validate(ov(DECLINE, REFER), cfg, [])
    validate(ov(REFER, APPROVE), cfg, [])
    validate(ov(APPROVE, DECLINE), cfg, [])
    with pytest.raises(OverrideRejected):
        validate(ov(DECLINE, APPROVE), cfg, [])              # never straight to approve


def test_hard_stop_blocks_loosening_but_not_tightening(cfg):
    with pytest.raises(OverrideRejected):
        validate(ov(REFER, APPROVE), cfg, ["hard_stop:tax_enforcement_36m"])
    validate(ov(REFER, DECLINE), cfg, ["hard_stop:tax_enforcement_36m"])


def test_override_needs_user_and_known_reason(cfg):
    with pytest.raises(OverrideRejected):
        validate(ov(REFER, APPROVE, user=" "), cfg, [])
    with pytest.raises(OverrideRejected):
        validate(ov(REFER, APPROVE, code="BECAUSE"), cfg, [])


def test_audit_chain_detects_tampering(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    log.append("score", {"pd": 0.01}, "c1")
    log.append("override", {"to": "refer"}, "c1")
    log.append("score", {"pd": 0.02}, "c2")
    assert log.verify() == (True, "ok")
    assert len(log.for_case("c1")) == 2
    lines = (tmp_path / "a.jsonl").read_text().splitlines()
    rec = json.loads(lines[1])
    rec["payload"]["to"] = "approve"
    lines[1] = json.dumps(rec)
    (tmp_path / "a.jsonl").write_text("\n".join(lines) + "\n")
    ok, msg = log.verify()
    assert not ok and "1" in msg


def test_audit_detects_deleted_record(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    for i in range(3):
        log.append("e", {"i": i})
    lines = (tmp_path / "a.jsonl").read_text().splitlines()
    (tmp_path / "a.jsonl").write_text("\n".join([lines[0], lines[2]]) + "\n")
    assert not log.verify()[0]


def test_decline_ratio_default_is_current_rule():
    from vcmc.decision.bands import band
    a = BandParams(0.025, 0.45, 0.5)
    b = BandParams(0.025, 0.45, 0.5, 1.0)
    for pd_, lo, hi in [(0.06, 0.055, 0.07), (0.04, 0.02, 0.06), (0.01, 0.005, 0.02)]:
        assert band(pd_, a, lo, hi)["band"] == band(pd_, b, lo, hi)["band"]


def test_lower_decline_ratio_declines_earlier():
    from vcmc.decision.bands import band
    strict = BandParams(0.025, 0.45, 0.5, 0.5)
    assert band(0.04, P, 0.035, 0.05)["band"] == "refer"
    assert band(0.04, strict, 0.035, 0.05)["band"] == "decline"


def test_interval_scale_widens_symmetrically_in_logodds():
    import numpy as np

    from vcmc.models.calibration import logit
    from vcmc.models.production import centred_interval
    point = np.array([0.05])
    members = np.array([[0.03, 0.04, 0.05, 0.06, 0.08]])
    lo1, hi1 = centred_interval(point, members, (0.1, 0.9))
    lo2, hi2 = centred_interval(point, members, (0.1, 0.9), scale=2.0)
    assert lo2[0] < lo1[0] < point[0] < hi1[0] < hi2[0]
    assert np.isclose(logit(hi2)[0] - logit(point)[0], 2 * (logit(hi1)[0] - logit(point)[0]))


def test_export_and_verify_text_roundtrip(tmp_path):
    from vcmc.audit.log import verify_text
    log = AuditLog(tmp_path / "a.jsonl")
    for i in range(3):
        log.append("e", {"i": i}, "c1")
    ok, msg, n, head = verify_text(log.export_text())
    assert ok and n == 3 and head == log.head()
    tampered = log.export_text().replace('"i": 1', '"i": 7')
    assert not verify_text(tampered)[0]
    truncated = "\n".join(log.export_text().splitlines()[1:])
    assert not verify_text(truncated)[0]


def test_verify_text_rejects_garbage():
    from vcmc.audit.log import verify_text
    assert not verify_text("not json")[0]
    assert not verify_text('{"a": 1}')[0]
    assert verify_text("")[:3] == (True, "ok", 0)
