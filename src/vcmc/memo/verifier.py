"""Deterministic memo verifier (plan §19.2). Every check is a pure function of (memo, ledger).

V1   every {{F:..}} / {{C:..}} exists in the ledger; placeholders and declared refs agree
V2   no free digits in prose (all numbers must come from placeholders); V2b no number words either
V3   comparative wording only in `comparative` sentences, and it must agree with a tool-made comparison fact
V4   risk-level wording must match the ledger risk label; driver direction wording must match the driver fact
V5   `regulatory` sentences (and any sentence naming a regulation) need >= 1 valid citation
V6   cited ids exist and every ledger quote is a verbatim substring of its chunk
V7   band words never appear in prose; `recommendation` sentences must reference decision_band
V8   all required sections present, in order
V9   no orphan claims: every non-connector sentence references a fact or citation; connectors stay neutral
V10  format limits; no leaked internal ids, raw chunk ids, URLs, or instruction-like text
V12  citation relevance: a tool-made citation must match the topic of the facts in its sentence
     (added 2026-11-30 to close the documented `wrong_citation` gap; topic-based, not semantic)
V11  term-fact alignment: a sentence that names a quantity ("financial PD") must reference that quantity's fact,
     and each placeholder must match the nearest quantity phrase before it (catches a correct-looking number
     attached to the wrong meaning). V11b was added after the first red-team run missed meaning swaps.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from vcmc.memo.ledger import FactLedger
from vcmc.memo.schema import CLAIM_TYPES, PH, SECTIONS, Memo
from vcmc.rag.answer import looks_like_injection
from vcmc.rag.text import normalize_for_match

NUMBER_WORDS = re.compile(r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|"
                          r"forty|fifty|hundred|thousand|million|billion|percent|per cent|half|double|triple|"
                          r"quarter of|dozen)\b", re.I)
COMPARATIVE = {"above": re.compile(r"\b(above|exceeds?|exceeding|higher than|greater than)\b", re.I),
               "below": re.compile(r"\b(below|lower than|less than|beneath|short of)\b", re.I)}
RISK = re.compile(r"\b(low|limited|minimal|moderate|medium|elevated|high|significant|severe)[- ](credit )?risk\b",
                  re.I)
RISK_MAP = {"low": "low", "limited": "low", "minimal": "low", "moderate": "moderate", "medium": "moderate",
            "elevated": "moderate", "high": "high", "significant": "high", "severe": "high"}
DIRECTION = {"increases_risk": re.compile(r"\b(increas\w*|rais\w*|push\w* up|add\w* to) (the )?risk\b", re.I),
             "decreases_risk": re.compile(r"\b(decreas\w*|reduc\w*|lower\w*|mitigat\w*) (the )?risk\b", re.I)}
BAND_WORDS = re.compile(r"\b(approv\w*|declin\w*|reject\w*|refer|referral|referred)\b", re.I)
REG_WORDS = re.compile(r"\b(circular|decree|regulation|article|clause|thông tư|nghị định|điều|khoản|SBV|NHNN|"
                       r"policy requires|under the law)\b", re.I)
LEAK = [re.compile(p) for p in (r"\bC_\d+\b", r"\b[A-Z0-9]+_\d{4}:D\d+", r"\bS\d{6}\b", r"https?://", r"\{\{|\}\}",
                                r"\b[a-z]+_[a-z_]+\b")]
# V11: wording -> facts that may legitimately carry it
TERMS = {
    r"(?<!non-)\bfinancial PD\b": {"pd_fin", "pd_fin_low", "pd_fin_high"},
    r"\bfacility PD\b": {"pd_facility", "pd_facility_low", "pd_facility_high", "pd_vs_breakeven"},
    r"\bnon-financial PD\b": {"pd_nonfin"},
    r"\bbreak-even\b": {"pd_breakeven", "pd_vs_breakeven", "interval_crosses_breakeven"},
    r"\bprovision\w*\b": {"provision_specific", "provision_general", "provision_total", "provision_specific_rate",
                          "collateral_deduction"},
    r"\bdebt group\b": {"debt_group", "debt_group_name", "debt_group_is_bad_debt"},
    r"\btotal assets\b": {"total_assets"},
    r"\brevenue\b": {"revenue", "ratio_revenue_growth"},
}
# V12: which citation purposes may support a sentence about each fact family (tool-made citations carry a purpose)
TOPIC = {
    "decision_band": {"decision band"}, "model_band": {"decision band"},
    "debt_group": {"debt group"}, "debt_group_name": {"debt group"}, "debt_group_is_bad_debt": {"debt group"},
    "provision_specific_rate": {"specific provision rate", "collateral deduction"},
    "provision_specific": {"specific provision rate", "collateral deduction"},
    "collateral_deduction": {"collateral deduction", "specific provision rate"},
    "provision_general": {"general provision"}, "provision_total": {"general provision", "specific provision rate"},
    "hard_stop_list": {"hard stops"}, "strict_rule_list": {"strict rule"},
}
GENERIC_PURPOSES = {"", "policy lookup"}
MAX_SENTENCES, MAX_CHARS = 60, 400


@dataclass
class Violation:
    check: str
    sentence_id: str
    message: str


@dataclass
class VerifierReport:
    violations: list[Violation] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.violations

    def checks_failed(self) -> list[str]:
        return sorted({v.check for v in self.violations})

    def feedback(self) -> str:
        return "\n".join(f"- [{v.check}] sentence {v.sentence_id}: {v.message}" for v in self.violations[:30])


def _prose(t: str) -> str:
    return PH.sub(" ", t)


def base(fid: str) -> str:
    """Fact ids may carry a call suffix (analyst agent: 'pd_facility@2'); checks use the base id."""
    return fid.split("@", 1)[0]


def verify(memo: Memo, ledger: FactLedger, required_sections: list | None = SECTIONS) -> VerifierReport:
    r = VerifierReport()

    def bad(check, sid, msg):
        r.violations.append(Violation(check, sid, msg))

    # V8 sections
    names = [s.name for s in memo.sections]
    if required_sections is not None and names != required_sections:
        bad("V8", "-", f"sections must be exactly {required_sections} in order, got {names}")
    # V6 ledger quotes
    for c in ledger.citations.values():
        ch = ledger.chunks.get(c.chunk_id)
        if ch is None or normalize_for_match(c.quote) not in normalize_for_match(ch.text):
            bad("V6", "-", f"citation {c.id} quote is not a verbatim part of {c.chunk_id}")
    total = 0
    for _, s in memo.all_sentences():
        total += 1
        sid, t, prose = s.id, s.template, _prose(s.template)
        if s.claim_type not in CLAIM_TYPES:
            bad("V10", sid, f"unknown claim_type {s.claim_type}")
        # V1
        fph, cph = s.placeholders("F"), s.placeholders("C")
        for k in fph:
            if k not in ledger.facts:
                bad("V1", sid, f"fact {k} does not exist")
        for k in cph:
            if k not in ledger.citations:
                bad("V1", sid, f"citation {k} does not exist")
        if set(fph) != set(s.fact_refs):
            bad("V1", sid, f"placeholders {sorted(set(fph))} != fact_refs {sorted(set(s.fact_refs))}")
        if set(cph) != set(s.citation_ids):
            bad("V1", sid, f"citation placeholders {sorted(set(cph))} != citation_ids {sorted(set(s.citation_ids))}")
        # V2
        if re.search(r"\d", prose):
            bad("V2", sid, "free digits in prose; every number must come from a {{F:..}} placeholder")
        if NUMBER_WORDS.search(prose):
            bad("V2b", sid, f"number written as words: '{NUMBER_WORDS.search(prose).group(0)}'")
        # V3
        comp_facts = [ledger.facts[k] for k in fph if k in ledger.facts and ledger.facts[k].value in ("above", "below")]
        for direction, pat in COMPARATIVE.items():
            if pat.search(prose):
                if s.claim_type != "comparative" or not comp_facts:
                    bad("V3", sid, "comparison wording without a tool-made comparison fact")
                elif all(f.value != direction for f in comp_facts):
                    bad("V3", sid, f"says '{direction}' but the comparison fact says otherwise")
        if s.claim_type == "comparative" and not comp_facts:
            bad("V3", sid, "comparative sentence must reference a comparison fact (e.g. pd_vs_breakeven)")
        # V4
        for m in RISK.finditer(prose):
            lvl = RISK_MAP[m.group(1).lower()]
            refs = [ledger.facts[k] for k in fph if base(k) == "risk_level" and k in ledger.facts]
            if not refs or any(f.value != lvl for f in refs):
                bad("V4", sid, f"'{m.group(0)}' must match and reference the risk_level fact")
        for d, pat in DIRECTION.items():
            if pat.search(prose):
                dirs = [ledger.facts[k].value for k in fph if base(k).endswith("_direction") and k in ledger.facts]
                if d not in dirs:
                    bad("V4", sid, f"direction wording '{pat.search(prose).group(0)}' not backed by a driver fact")
        # V5
        if (s.claim_type == "regulatory" or REG_WORDS.search(prose)) and not cph:
            bad("V5", sid, "regulatory claim without a citation")
        # V7
        if BAND_WORDS.search(prose):
            bad("V7", sid, f"band word '{BAND_WORDS.search(prose).group(0)}' in prose; use {{{{F:decision_band}}}}")
        if s.claim_type == "recommendation" and "decision_band" not in {base(k) for k in fph}:
            bad("V7", sid, "recommendation must reference decision_band")
        # V9
        if s.claim_type != "connector" and not fph and not cph:
            bad("V9", sid, "claim has no fact or citation (orphan)")
        if s.claim_type == "connector" and (fph or cph or RISK.search(prose) or len(t) > 160):
            bad("V9", sid, "connector sentences must be short and carry no claims")
        # V10
        if len(t) > MAX_CHARS:
            bad("V10", sid, "sentence too long")
        if looks_like_injection(prose):
            bad("V10", sid, "instruction-like text")
        for pat in LEAK:
            if pat.search(prose):
                bad("V10", sid, f"leaked identifier or markup: '{pat.search(prose).group(0)}'")
        # V12 citation relevance: a cited source must match the topic of the facts in the same sentence
        allowed_topics = set().union(*[TOPIC.get(base(k), set()) for k in fph]) if fph else set()
        if allowed_topics:
            for cid in cph:
                c = ledger.citations.get(cid)
                if c is not None and c.purpose not in GENERIC_PURPOSES and c.purpose not in allowed_topics:
                    bad("V12", sid, f"citation {cid} ({c.purpose}) does not support a claim about "
                                    f"{sorted(allowed_topics)}")
        # V11b local binding: a placeholder of a known quantity must match the nearest quantity term before it
        family = set().union(*TERMS.values())
        for m in PH.finditer(t):
            if m.group(1) != "F" or base(m.group(2)) not in family:
                continue
            before = _prose(t[:m.start()])
            near = max(((mm.end(), allowed) for term, allowed in TERMS.items()
                        for mm in re.finditer(term, before, re.I)), default=None, key=lambda x: x[0])
            if near is not None and base(m.group(2)) not in near[1]:
                bad("V11", sid, f"{{{{F:{m.group(2)}}}}} is attached to a phrase describing a different quantity")
        # V11
        for term, allowed in TERMS.items():
            if re.search(term, prose, re.I) and not ({base(k) for k in fph} & allowed):
                bad("V11", sid, f"mentions '{re.search(term, prose, re.I).group(0)}' but references none of "
                                f"{sorted(allowed)}")
    if total > MAX_SENTENCES:
        bad("V10", "-", "memo too long")
    return r
