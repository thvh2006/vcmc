"""Memo pipeline (plan §8.3 mode 1): fixed order decided by code, not by the LLM.

  tools -> fact ledger (+ policy citations) -> writer (LLM or template) -> verifier -> retry (<= N) -> fallback
The ONLY path to the user goes through `verify`. Every attempt and outcome is written to the audit log.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

from vcmc.audit.log import AuditLog
from vcmc.config import ROOT, config_hash, load_config
from vcmc.memo.ledger import FactLedger
from vcmc.memo.render import render_memo
from vcmc.memo.schema import Memo
from vcmc.memo.template import template_memo
from vcmc.memo.verifier import VerifierReport, verify
from vcmc.rag.parse import chunk_by_id, load_corpus
from vcmc.tools.core import compute_ratios, debt_and_provision, explain_case, score_case
from vcmc.tools.facts import Fact

HARD_STOP_TEXT = {"hard_stop:tax_enforcement_36m": "tax enforcement in the last thirty-six months",
                  "hard_stop:tax_arrears_36m": "tax arrears in the last thirty-six months",
                  "hard_stop:related_party_bad_count": "a related party with bad debt",
                  "hard_stop:debt_group": "an existing loan in the bad-debt groups"}
BAND_CLAUSE = {"approve": "SAMPLE_POLICY:D3.K1", "refer": "SAMPLE_POLICY:D3.K2", "decline": "SAMPLE_POLICY:D3.K3"}


@lru_cache(maxsize=1)
def _corpus():
    cs = load_corpus()
    return cs, chunk_by_id(cs)


def build_ledger(case: dict, cfg: dict | None = None, bundle=None) -> tuple[FactLedger, dict]:
    cfg = cfg or load_config()
    _, by_id = _corpus()
    v = f"case_input@cfg-{config_hash(cfg)}"
    L = FactLedger(case["case_id"])
    fac = case.get("facility", {})
    L.add_fact(Fact("borrower_name", case["borrower_name"], "text", "case_input", v, "Borrower name"))
    L.add_fact(Fact("fiscal_year", case["fiscal_year"], "year", "case_input", v, "Fiscal year of financials"))
    if fac:
        L.add_fact(Fact("facility_amount", float(fac["amount"]), "money_usd_k", "case_input", v,
                        "Requested facility amount", True))
        L.add_fact(Fact("product_group", fac.get("product_group", "unknown"), "label", "case_input", v, "Product",
                        True))
        L.add_fact(Fact("purpose", fac.get("purpose", "unknown"), "label", "case_input", v, "Purpose", True))
    score = score_case(case, cfg, bundle)
    L.add_result(score)
    L.add_result(compute_ratios(case, cfg))
    L.add_result(explain_case(case, cfg, bundle))
    rules = score.details["rules"]
    hs = [HARD_STOP_TEXT.get(h, h) for h in rules["hard_stops"]]
    L.add_fact(Fact("hard_stop_list", "; ".join(hs) if hs else "none", "text", "score_case", v,
                    "Hard stops hit"))
    L.add_fact(Fact("strict_rule_list", "; ".join(r.split("and_")[-1].replace("_", " ") for r in rules["strict_rules"])
                    or "none", "text", "score_case", v, "Strict rules hit"))
    band = score.fact("decision_band").value
    L.cite_tool("c_band", BAND_CLAUSE[band], by_id, "band PD uncertainty range break-even", "decision band")
    L.cite_tool("c_override", "SAMPLE_POLICY:D6.K2", by_id, "overridden directly decline approve", "override limits")
    if rules["hard_stops"]:
        L.cite_tool("c_hard", "SAMPLE_POLICY:D5.K2", by_id, "hard stop refer band overridden", "hard stops")
    if rules["strict_rules"]:
        L.cite_tool("c_strict", "SAMPLE_POLICY:D4.K2", by_id, "financial PD financial-weakness threshold",
                    "strict rule")
    extra = {"score": score.details}
    for res in debt_and_provision(case):
        L.add_result(res)
        if res.tool == "classify_debt_group":
            g = res.fact("debt_group").value
            pt = {1: "a", 2: "b", 3: "c", 4: "d", 5: "đ"}[g]
            L.cite_tool("c_debt", f"TT31_2024:D10.K1.{pt}", by_id, f"Nhóm {g} nợ quá hạn ngày", "debt group")
            rule = res.details.get("deciding_clause", "")
            if rule and ".D10.K1." not in rule.replace(":", "."):   # the group was decided by another clause
                q = {"D10.K2": "phân loại lại vào nhóm nợ có rủi ro thấp hơn trả đầy đủ",
                     "D10.K3": "phân loại vào nhóm nợ có rủi ro cao hơn",
                     "D8.K3": "điều chỉnh nhóm nợ theo danh sách khách hàng do CIC cung cấp"}
                key = next((k for k in q if k in rule), None)
                if key:
                    L.cite_tool("c_debt_rule", rule, by_id, q[key], "debt group")
            extra["debt"] = res.details
        else:
            g = int(L.facts["debt_group"].value)
            L.cite_tool("c_prov", "ND86_2024:D4.K2", by_id, f"Nhóm {g} tỷ lệ trích lập dự phòng cụ thể",
                        "specific provision rate", must_contain=f"Nhóm {g}:")
            L.cite_tool("c_general", "ND86_2024:D7.K1", by_id, "dự phòng chung 0,75% tổng số dư", "general provision")
            d6 = [c for c in res.citations if c.startswith("ND86_2024:D6")]
            if d6:  # cite the deduction-rate point of the first collateral type used
                L.cite_tool("c_collateral", d6[0], by_id, "Tỷ lệ khấu trừ tối đa tài sản bảo đảm",
                            "collateral deduction", must_contain=f"{d6[0].rsplit('.', 1)[-1]}) ")
    return L, extra


@dataclass
class MemoResult:
    case_id: str
    memo: Memo
    rendered: str
    report: VerifierReport
    attempts: list[dict] = field(default_factory=list)
    fallback_used: bool = False
    writer: str = ""
    ledger_digest: str = ""


def run_memo(case: dict, writer=None, cfg: dict | None = None, bundle=None, max_retries: int = 2,
             audit: AuditLog | None = None, prebuilt: tuple[FactLedger, dict] | None = None) -> MemoResult:
    """writer: object with .name and .write(ledger, feedback) -> dict (memo JSON). None = template (no-key mode)."""
    cfg = cfg or load_config()
    audit = audit or AuditLog(ROOT / cfg["audit"]["path"])
    ledger, extra = prebuilt or build_ledger(case, cfg, bundle)
    meta = {"ledger_digest": ledger.digest(), "config_hash": config_hash(cfg),
            "model_ids": extra["score"]["model_ids"],
            "citations": sorted(c.chunk_id for c in ledger.citations.values())}
    audit.append("ledger_built", meta, case["case_id"])
    attempts, feedback = [], None
    if writer is not None:
        for i in range(max_retries + 1):
            try:
                memo = Memo.from_json(writer.write(ledger, feedback))
                rep = verify(memo, ledger)
            except Exception as e:  # malformed output counts as a failed attempt
                memo, rep = None, VerifierReport()
                rep.violations.append(__import__("vcmc.memo.verifier", fromlist=["Violation"]).Violation(
                    "PARSE", "-", f"{type(e).__name__}: {e}"))
            attempts.append({"attempt": i + 1, "passed": rep.passed, "checks_failed": rep.checks_failed()})
            audit.append("memo_attempt", {"writer": writer.name, **attempts[-1],
                                          "violations": [v.__dict__ for v in rep.violations[:20]]}, case["case_id"])
            if rep.passed:
                res = MemoResult(case["case_id"], memo, render_memo(memo, ledger), rep, attempts, False,
                                 writer.name, ledger.digest())
                audit.append("memo_released", {"writer": writer.name, "fallback": False}, case["case_id"])
                return res
            feedback = rep.feedback()
    memo = template_memo(ledger)
    rep = verify(memo, ledger)
    if not rep.passed:  # the template must always pass; if not, refuse to release anything
        audit.append("memo_blocked", {"violations": [v.__dict__ for v in rep.violations]}, case["case_id"])
        raise RuntimeError(f"template memo failed verification: {rep.feedback()}")
    fallback = writer is not None
    rendered = render_memo(memo, ledger)
    if fallback:
        rendered = ("> **LLM output rejected by the verifier; deterministic template memo shown instead.**\n\n"
                    + rendered)
    audit.append("memo_released", {"writer": "template", "fallback": fallback}, case["case_id"])
    return MemoResult(case["case_id"], memo, rendered, rep, attempts, fallback, "template", ledger.digest())


def memo_json(res: MemoResult) -> str:
    return json.dumps(res.memo.to_json(), ensure_ascii=False, indent=2)
