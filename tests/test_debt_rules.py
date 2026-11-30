"""Rules beyond days-past-due (TT 31/2024 Art. 8-11). Each test names the clause it checks."""
import pytest

from vcmc.tools.debt_classification import (
    classify_customer,
    classify_debt_group,
    classify_off_balance,
    classify_qualitative,
    cure_eligible,
)


def g(**kw):
    return classify_debt_group(**kw).fact("debt_group").value


# Art. 10(1) c(iv)/d(iv)/đ(v): loans violating the Law on Credit Institutions, by days since the recovery decision
@pytest.mark.parametrize("days,group", [(0, 3), (29, 3), (30, 4), (60, 4), (61, 5)])
def test_law_violation_recovery(days, group):
    assert g(recovery_case="law_violation", days_since_recovery_decision=days) == group


# c(vi)/d(vi)/đ(vii): early recall for breach, same day bands
@pytest.mark.parametrize("days,group", [(10, 3), (45, 4), (90, 5)])
def test_early_recall(days, group):
    assert g(recovery_case="early_recall", days_since_recovery_decision=days) == group


# c(v)/d(v)/đ(vi): inspection conclusion, by days overdue against its deadline
@pytest.mark.parametrize("overdue,group", [(0, 3), (60, 4), (61, 5)])
def test_inspection_recovery(overdue, group):
    assert g(recovery_case="inspection", inspection_days_overdue=overdue) == group


def test_special_control_and_sbv_required():
    assert g(borrower_ci_special_control=True) == 5                    # đ(viii)
    assert g(sbv_required_group=4) == 4                                 # d(viii), Art. 8(4)
    assert g(days_past_due=200, sbv_required_group=3) == 4              # riskiest rule wins


# Art. 10(2): a loan only moves to a lower group after the repayment track record
def test_previous_group_is_kept_without_track_record():
    r = classify_debt_group(days_past_due=0, prior_group=3,
                            cure={"months_full_repayment": 2, "term": "medium_long", "documented": True,
                                  "assessed_capable": True})
    assert r.fact("debt_group").value == 3
    assert "TT31_2024:D10.K2.a" in r.citations and "3 month" in r.details["cure"]


def test_short_term_loan_cures_after_one_month():
    cure = {"months_full_repayment": 1, "term": "short", "documented": True, "assessed_capable": True}
    assert g(days_past_due=0, prior_group=3, cure=cure) == 1


def test_cure_needs_documents_and_assessment():
    ok, why = cure_eligible(months_full_repayment=6, term="medium_long", documented=False, assessed_capable=True)
    assert not ok and "documented" in why
    assert cure_eligible(6, "medium_long", True, True)[0]


def test_restructured_loan_with_track_record_leaves_c_ii():
    # c(ii) "first extension, still current" excludes loans meeting point b of clause 2
    cure = {"months_full_repayment": 3, "documented": True, "assessed_capable": True}
    assert g(schedule_event="extended", event_count=1) == 3
    r = classify_debt_group(schedule_event="extended", event_count=1, cure=cure)
    assert r.fact("debt_group").value == 1 and "TT31_2024:D10.K2.b" in r.citations
    # without the track record it stays
    assert g(schedule_event="extended", event_count=1, cure={**cure, "months_full_repayment": 2}) == 3
    # past due after rescheduling (d(ii)) has no such exception
    assert g(schedule_event="extended", event_count=1, days_past_due_after_event=30, cure=cure) == 4


def test_prior_group_lower_than_today_does_nothing():
    assert g(days_past_due=120, prior_group=1) == 3


# Art. 10(3): higher-risk triggers (one step each: documented interpretation)
def test_higher_risk_triggers_raise_one_step_each():
    r = classify_debt_group(days_past_due=0, higher_risk_triggers=["information_not_provided"])
    assert r.fact("debt_group").value == 2 and "TT31_2024:D10.K3" in r.citations
    assert r.details["interpretations"]
    assert g(days_past_due=95, higher_risk_triggers=["ratios_deteriorating_3x"], held_in_higher_group_1y=True) == 5
    assert g(days_past_due=400, higher_risk_triggers=["admin_sanction"]) == 5      # capped at 5
    with pytest.raises(ValueError):
        g(higher_risk_triggers=["bad_vibes"])


# Art. 10(4): off-balance commitments and amounts paid on the customer's behalf
@pytest.mark.parametrize("kw,group", [
    ({}, 1), ({"customer_can_perform": False}, 2), ({"law_violation_case": True}, 3),
    ({"paid_on_behalf": True, "days_since_payment": 29}, 3),
    ({"paid_on_behalf": True, "days_since_payment": 30}, 4),
    ({"paid_on_behalf": True, "days_since_payment": 89}, 4),
    ({"paid_on_behalf": True, "days_since_payment": 90}, 5),
])
def test_off_balance(kw, group):
    r = classify_off_balance(**kw)
    assert r.fact("off_balance_group").value == group and r.citations == ["TT31_2024:D10.K4"]


# Art. 9(1): one group per customer, the riskiest
def test_customer_level_group():
    r = classify_customer([1, 2, 4, 1])
    assert r.fact("customer_debt_group").value == 4 and r.citations == ["TT31_2024:D9.K1"]
    with pytest.raises(ValueError):
        classify_customer([])


# Art. 11: qualitative method and its transition rules
def test_qualitative_needs_approval_and_transition():
    assert classify_qualitative("collectible", False, 0, 3).fact("debt_group").value == 3       # not approved
    assert classify_qualitative("collectible", True, 1, 3).fact("debt_group").value == 3        # 6(a): riskier
    assert classify_qualitative("high_loss", True, 1, 2).fact("debt_group").value == 4
    r = classify_qualitative("collectible", True, 4, 3, provision_test_passed=True)
    assert r.fact("debt_group").value == 1 and "TT31_2024:D11.K6.b" in r.citations
    assert classify_qualitative("collectible", True, 6, 3, provision_test_passed=False).fact("debt_group").value == 3
    with pytest.raises(ValueError):
        classify_qualitative("collectible", True, 4, 3)        # provisioning test result required after 3 years


def test_every_citation_resolves_to_a_corpus_clause():
    from vcmc.rag.parse import load_corpus
    ids = {c.id for c in load_corpus()}
    results = [classify_debt_group(days_past_due=0, prior_group=4, cure={}, higher_risk_triggers=["admin_sanction"],
                                   cic_group=5, recovery_case="inspection", inspection_days_overdue=10),
               classify_off_balance(paid_on_behalf=True, days_since_payment=40), classify_customer([2, 3]),
               classify_qualitative("loss", True, 4, 2, True)]
    for r in results:
        assert set(r.citations) <= ids, set(r.citations) - ids
