import copy
import glob
import json
import random

import pytest

from vcmc.audit.log import AuditLog
from vcmc.memo.llm import MockGoodLLM, MockLyingLLM
from vcmc.memo.redteam import OPERATORS, mutate
from vcmc.memo.render import render_memo
from vcmc.memo.schema import Memo, Sentence
from vcmc.memo.template import template_memo
from vcmc.memo.verifier import verify
from vcmc.tools.facts import Fact


@pytest.fixture(scope="module")
def built():
    from vcmc.config import ROOT
    if not (ROOT / "artifacts" / "production" / "bundle.pkl").exists():
        pytest.skip("production bundle not built")
    from vcmc.memo.pipeline import build_ledger
    cases = [json.load(open(p)) for p in sorted(glob.glob("data/sample_cases/*.json"))]
    return [(c, *build_ledger(c)) for c in cases]


def test_template_passes_for_every_case(built):
    for c, L, _ in built:
        rep = verify(template_memo(L), L)
        assert rep.passed, (c["case_id"], rep.feedback())


def test_property_template_passes_under_random_fact_values(built):
    """Property test (plan §19.4): any ledger values -> the template memo still passes."""
    rng = random.Random(0)
    _, L0, _ = built[0]
    for _ in range(40):
        L = copy.deepcopy(L0)
        for k, f in list(L.facts.items()):
            if f.unit == "probability":
                L.facts[k] = Fact(k, rng.random(), f.unit, f.source_tool, f.tool_version, f.description, f.synthetic)
            elif f.unit == "money_usd_k":
                L.facts[k] = Fact(k, rng.uniform(0, 1e7), f.unit, f.source_tool, f.tool_version, f.description)
        for k, choices in {"decision_band": ["approve", "refer", "decline"], "risk_level": ["low", "moderate", "high"],
                           "pd_vs_breakeven": ["above", "below"]}.items():
            f = L.facts[k]
            L.facts[k] = Fact(k, rng.choice(choices), f.unit, f.source_tool, f.tool_version, f.description)
        assert verify(template_memo(L), L).passed


@pytest.mark.parametrize("op", [o for o, (e, _) in OPERATORS.items() if e])
def test_every_covered_operator_is_caught_by_its_check(built, op):
    caught = 0
    for c, L, _ in built:
        bad = mutate(template_memo(L), L, op, seed=1)
        if bad is None:
            continue
        rep = verify(bad, L)
        assert not rep.passed, (op, c["case_id"])
        caught += OPERATORS[op][0] in rep.checks_failed()
    assert caught > 0


def test_wrong_citation_now_caught_by_v12(built):
    """Former known gap: a valid citation attached to the wrong claim. V12 (topic relevance) closes it."""
    _, L, _ = built[0]
    bad = mutate(template_memo(L), L, "wrong_citation", seed=0)
    assert bad is not None and "V12" in verify(bad, L).checks_failed()


def test_mock_good_never_false_rejected(built):
    for _, L, _ in built:
        for seed in range(5):
            assert verify(Memo.from_json(MockGoodLLM(seed).write(L)), L).passed


def test_pipeline_never_releases_unverified(built, tmp_path):
    from vcmc.memo.pipeline import run_memo
    log = AuditLog(tmp_path / "a.jsonl")
    for c, L, extra in built[:3]:
        for seed in range(5):
            res = run_memo(c, writer=MockLyingLLM(p=1.0, seed=seed), audit=log, prebuilt=(L, extra))
            assert verify(res.memo, L).passed
            assert len(res.attempts) <= 3
            if res.fallback_used:
                assert "rejected by the verifier" in res.rendered
    assert log.verify()[0]
    events = {r["event"] for r in log.records()}
    assert {"ledger_built", "memo_attempt", "memo_released"} <= events


def test_renderer_tags_synthetic_and_lists_sources(built):
    _, L, _ = built[0]
    txt = render_memo(template_memo(L), L)
    assert "(SYNTHETIC)" in txt and "## Sources" in txt and "{{" not in txt


def test_verifier_unit_cases(built):
    _, L, _ = built[0]
    m = template_memo(L)
    def with_extra(s):  # noqa: E306
        mm = copy.deepcopy(m)
        mm.sections[4].sentences.append(s)
        return verify(mm, L).checks_failed()
    assert "V2" in with_extra(Sentence("t", "numeric", "Leverage is 3x {{F:pd_fin}}.", ["pd_fin"], []))
    assert "V1" in with_extra(Sentence("t", "numeric", "PD {{F:pd_fin}}.", [], []))         # undeclared ref
    assert "V9" in with_extra(Sentence("t", "qualitative", "The sponsor is strong.", [], []))
    assert "V7" in with_extra(Sentence("t", "recommendation", "Approve it {{F:decision_band}}.", ["decision_band"],
                                       []))
    assert "V10" in with_extra(Sentence("t", "numeric", "See pd_fin_low {{F:pd_fin}}.", ["pd_fin"], []))


def test_anthropic_writer_needs_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    from vcmc.memo.llm import AnthropicLLM
    with pytest.raises(RuntimeError):
        AnthropicLLM()
