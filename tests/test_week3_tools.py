import glob
import json

import pytest

from vcmc.tools.debt_classification import classify_debt_group
from vcmc.tools.facts import Fact, format_value
from vcmc.tools.provisioning import estimate_provision


@pytest.mark.parametrize("dpd,collectible,group", [
    (0, True, 1), (9, True, 1), (9, False, 2), (10, True, 2), (90, True, 2), (91, True, 3), (180, True, 3),
    (181, True, 4), (360, True, 4), (361, True, 5), (2000, True, 5),
])
def test_dpd_boundaries(dpd, collectible, group):
    assert classify_debt_group(days_past_due=dpd, assessed_fully_collectible=collectible).fact("debt_group").value \
        == group


@pytest.mark.parametrize("event,count,after,group", [
    ("term_adjusted", 1, 0, 2), ("extended", 1, 0, 3), ("term_adjusted", 1, 30, 4), ("extended", 1, 91, 5),
    ("term_adjusted", 2, 0, 4), ("term_adjusted", 2, 5, 5), ("extended", 3, 0, 5),
])
def test_rescheduling(event, count, after, group):
    r = classify_debt_group(schedule_event=event, event_count=count, days_past_due_after_event=after)
    assert r.fact("debt_group").value == group


def test_worst_rule_wins_and_cic_adjusts_up_only():
    r = classify_debt_group(days_past_due=95, schedule_event="term_adjusted", event_count=1)
    assert r.fact("debt_group").value == 3
    assert classify_debt_group(days_past_due=0, cic_group=4).fact("debt_group").value == 4
    r = classify_debt_group(days_past_due=200, cic_group=2)
    assert r.fact("debt_group").value == 4 and "TT31_2024:D8.K3" not in r.citations


def test_citations_point_to_article_10():
    r = classify_debt_group(days_past_due=120)
    assert "TT31_2024:D10.K1.c" in r.citations
    assert r.fact("debt_group_is_bad_debt").value == "yes"


def test_debt_input_validation():
    with pytest.raises(ValueError):
        classify_debt_group(days_past_due=-1)
    with pytest.raises(ValueError):
        classify_debt_group(schedule_event="magic", event_count=1)
    with pytest.raises(ValueError):
        classify_debt_group(cic_group=7)


def test_provision_hand_computed():
    # group 3: (1000 - 200*1.00 - 400*0.50) * 20% = 120 ; general 0.75% * 1000 = 7.5
    r = estimate_provision([{"principal": 1000, "group": 3, "collateral": [
        {"type": "deposit_vnd_same_bank", "value": 200}, {"type": "real_estate", "value": 400}]}])
    assert r.fact("provision_specific").value == pytest.approx(120)
    assert r.fact("provision_general").value == pytest.approx(7.5)
    assert {"ND86_2024:D4.K2.c", "ND86_2024:D6.K2.a", "ND86_2024:D6.K2.h", "ND86_2024:D7.K1"} <= set(r.citations)


def test_provision_collateral_exceeding_principal_is_zero_and_group5_no_general():
    r = estimate_provision([{"principal": 100, "group": 5, "collateral": [{"type": "gov_bond", "value": 500}]}])
    assert r.fact("provision_specific").value == 0
    assert r.fact("provision_general").value == 0          # general provision covers groups 1-4 only


def test_ineligible_collateral_counts_zero():
    r = estimate_provision([{"principal": 100, "group": 4, "collateral": [
        {"type": "real_estate", "value": 100, "eligible": False}]}])
    assert r.fact("provision_specific").value == pytest.approx(50)
    assert "ND86_2024:D4.K5" in r.citations


def test_provision_rejects_bad_input():
    with pytest.raises(ValueError):
        estimate_provision([])
    with pytest.raises(ValueError):
        estimate_provision([{"principal": 1, "group": 6}])
    with pytest.raises(ValueError):
        estimate_provision([{"principal": 1, "group": 1, "collateral": [{"type": "unicorn", "value": 1}]}])


def test_format_rules():
    assert format_value(0.012345, "probability") == "1.23%"
    assert format_value(1234.5, "money_usd_k") == "USD 1,234k"   # banker's rounding of .5 by Python format
    assert format_value(float("nan"), "ratio") == "n/a"
    with pytest.raises(ValueError):
        Fact("x", 1, "furlongs", "t", "v")


@pytest.fixture(scope="module")
def bundle():
    from vcmc.config import ROOT
    if not (ROOT / "artifacts" / "production" / "bundle.pkl").exists():
        pytest.skip("production bundle not built (python -m eval.build_production)")
    from vcmc.tools.core import load_bundle
    return load_bundle()


def cases():
    return [json.load(open(p)) for p in sorted(glob.glob("data/sample_cases/*.json"))]


def test_score_case_deterministic_and_complete(bundle, cfg):
    from vcmc.tools.core import score_case
    for c in cases():
        a, b = score_case(c, cfg, bundle), score_case(c, cfg, bundle)
        assert [f.as_dict() for f in a.facts] == [f.as_dict() for f in b.facts]
        f = {x.id: x.value for x in a.facts}
        assert f["pd_facility_low"] <= f["pd_facility"] <= f["pd_facility_high"]
        assert f["pd_fin_low"] <= f["pd_fin"] <= f["pd_fin_high"]
        assert f["decision_band"] in ("approve", "refer", "decline")
        assert all(x.synthetic for x in a.facts if x.id.startswith(("pd_facility", "pd_nonfin")))


def test_sample_case_paths(bundle, cfg):
    from vcmc.tools.core import score_case
    by = {c["case_id"]: score_case(c, cfg, bundle) for c in cases()}
    assert "hard_stop:tax_enforcement_36m" in by["borrower_delta"].details["rules"]["hard_stops"]
    assert "hard_stop:debt_group" in by["borrower_zeta"].details["rules"]["hard_stops"]
    assert by["borrower_zeta"].fact("decision_band").value != "approve"
    assert by["borrower_eta"].fact("decision_band").value == "decline"      # at least one declined demo case


def test_score_case_rejects_incomplete(bundle, cfg):
    from vcmc.tools.core import score_case
    c = cases()[0]
    del c["financials"]["current"]["revenue"]
    with pytest.raises(ValueError):
        score_case(c, cfg, bundle)


def test_what_if_is_read_only(bundle, cfg):
    from vcmc.tools.core import what_if
    c = cases()[2]
    before = json.dumps(c, sort_keys=True)
    out = what_if(c, {"facility.amount": c["facility"]["amount"] * 0.25}, cfg, bundle)
    assert json.dumps(c, sort_keys=True) == before
    assert set(out) == {"pd_facility", "decision_band", "pd_fin"}
