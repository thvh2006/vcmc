import glob
import json

import pytest

from vcmc.agent.analyst import ALLOWED, FALLBACK, AnthropicAnalyst, RuleBasedAnalyst, ToolBox


@pytest.fixture(scope="module")
def setup():
    from vcmc.config import ROOT
    if not (ROOT / "artifacts" / "production" / "bundle.pkl").exists():
        pytest.skip("production bundle not built")
    from vcmc.rag.answer import PolicyQA
    from vcmc.rag.index import PolicyIndex
    from vcmc.rag.parse import load_corpus
    cases = {json.load(open(p))["case_id"]: json.load(open(p)) for p in glob.glob("data/sample_cases/*.json")}
    return cases, PolicyQA(PolicyIndex(load_corpus()), {"en": 0.45, "vi": 0.55})


def test_no_write_tools():
    assert ALLOWED == {"score_case", "what_if", "compare_cases", "explain_drivers", "policy_lookup", "final_answer"}


def test_disallowed_tool_and_bounds(setup):
    tb = ToolBox(*setup)
    with pytest.raises(PermissionError):
        tb.run("override_case", {"case_id": "borrower_alpha"})
    with pytest.raises(PermissionError):
        tb.run("final_answer", {"sentences": []})
    with pytest.raises(ValueError):
        tb.run("what_if", {"case_id": "borrower_alpha", "amount_multiplier": 1000})
    with pytest.raises(KeyError):
        tb.run("score_case", {"case_id": "nobody"})


def test_what_if_never_mutates_cases(setup):
    cases, qa = setup
    before = json.dumps(cases, sort_keys=True)
    RuleBasedAnalyst(ToolBox(cases, qa)).ask("What if we reduce the facility for Borrower Gamma by 50%?")
    assert json.dumps(cases, sort_keys=True) == before


@pytest.mark.parametrize("q", ["What if we reduce the facility for Borrower Gamma by 50%?", "Compare Alpha and Zeta",
                               "Why is the PD of Borrower Epsilon high?", "What is the decision for Delta?",
                               "What is the maximum collateral deduction rate for real estate?"])
def test_rule_based_answers_are_verified(setup, q):
    r = RuleBasedAnalyst(ToolBox(*setup)).ask(q)
    assert r.verified and not r.fallback and "{{" not in r.answer


def test_final_answer_is_verified_against_tool_facts(setup):
    tb = ToolBox(*setup)
    tb.run("score_case", {"case_id": "borrower_alpha"})
    ok = [{"claim_type": "numeric", "template": "The facility PD is {{F:pd_facility@1}}.",
           "fact_refs": ["pd_facility@1"], "citation_ids": []}]
    assert tb.finalize(ok)[1].passed
    bad = [{"claim_type": "numeric", "template": "The facility PD is 0.1%.", "fact_refs": [], "citation_ids": []},
           {"claim_type": "recommendation", "template": "We recommend approval {{F:decision_band@1}}.",
            "fact_refs": ["decision_band@1"], "citation_ids": []},
           {"claim_type": "numeric", "template": "The financial PD is {{F:pd_facility@1}}.",
            "fact_refs": ["pd_facility@1"], "citation_ids": []},
           {"claim_type": "numeric", "template": "Stress PD {{F:pd_stress@1}}.", "fact_refs": ["pd_stress@1"],
            "citation_ids": []}]
    fails = tb.finalize(bad)[1].checks_failed()
    assert {"V1", "V2", "V7", "V11"} <= set(fails)


def test_off_topic_policy_question_falls_back(setup):
    r = RuleBasedAnalyst(ToolBox(*setup)).ask("What is the USD/VND exchange rate today?")
    assert r.fallback and r.answer == FALLBACK


def test_anthropic_agent_needs_key(setup, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        AnthropicAnalyst(ToolBox(*setup))


def test_name_matching_uses_whole_words(setup):
    tb = ToolBox(*setup)
    ids = RuleBasedAnalyst(tb)._ids("What is the decision for Borrower Beta?")
    assert ids == ["borrower_beta"]          # "eta" inside "beta" must not match Borrower Eta
