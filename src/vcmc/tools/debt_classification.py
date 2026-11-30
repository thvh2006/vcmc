"""Debt classification under Circular 31/2024/TT-NHNN (checked against its amendment, Circular 37/2025).

Implemented (every result carries clause-level citations):
- Art. 10(1) quantitative groups:
  - days past due, rescheduling, interest relief;
  - recovery cases: loans violating the Law on Credit Institutions, inspection conclusions, early recall
    for breach (c(iv)-(vi), d(iv)-(vi), đ(v)-(vii));
  - borrower a credit institution under special control (đ(viii));
  - a group required by the State Bank (Art. 8(4); c(viii), d(viii), đ(x)).
- Art. 10(2) moving to a LOWER group. A loan keeps its previous (higher) group until the repayment track record
  is met: 3 months for medium/long-term loans, 1 month for short-term, documented, and assessed as able to repay.
- Art. 10(3) moving to a HIGHER group, for:
  - ratios deteriorating over 3 consecutive assessments;
  - information not provided;
  - held in group 2-4 for these reasons for 1 year or more;
  - administrative sanction.
  The text says "a higher-risk group" without a size, so each trigger raises the group by ONE step (the minimum
  reading). This is an interpretation and needs legal review.
- Art. 10(4) off-balance-sheet commitments and payments made on a customer's behalf (`classify_off_balance`).
- Art. 9(1) one group per customer, the riskiest across all of its loans (`classify_customer`).
- Art. 8(3) CIC adjustment (upward only).
- Art. 11 qualitative method, only with State Bank approval; transition rules of cl. 6 (`classify_qualitative`).

Not implemented: the Covid-19 interest-relief cure (Art. 10(2)(c), a historical programme) and the
product-specific rules of Art. 9(2)-(16) (syndication, entrustment, sold/purchased debt, discounting,
factoring, letters of credit, repos, certificates of deposit).

Circular 37/2025 amends Arts 5(5), 7(2), 11(4) (State Bank approval deadline 30 -> 20 days), 14 and 17. Nothing
used here is affected. A legal reviewer must sign off before any non-demo use.
"""
from __future__ import annotations

from vcmc.tools.facts import Fact, ToolResult

DOC = "TT31_2024"
VERSION = "classify_debt_group-2.0"
NAMES = {1: "Group 1 (Standard)", 2: "Group 2 (Special mention)", 3: "Group 3 (Substandard)",
         4: "Group 4 (Doubtful)", 5: "Group 5 (Loss)"}
POINT = {1: "a", 2: "b", 3: "c", 4: "d", 5: "đ"}
RECOVERY = ("none", "law_violation", "inspection", "early_recall")
TRIGGERS = ("ratios_deteriorating_3x", "information_not_provided", "admin_sanction")


def _k1(g: int) -> str:
    return f"{DOC}:D10.K1.{POINT[g]}"


def _check_group(name: str, g) -> int:
    if g is None or not 1 <= int(g) <= 5:
        raise ValueError(f"{name} must be 1..5")
    return int(g)


def cure_eligible(months_full_repayment: float = 0, term: str = "medium_long", documented: bool = False,
                  assessed_capable: bool = False) -> tuple[bool, str]:
    """Art. 10(2)(a)/(b): conditions to move a loan to a lower-risk group."""
    if term not in ("short", "medium_long"):
        raise ValueError("term must be short | medium_long")
    need = 1 if term == "short" else 3
    missing = []
    if months_full_repayment < need:
        missing.append(f"needs {need} month(s) of full repayment, has {months_full_repayment:g}")
    if not documented:
        missing.append("repayment not documented")
    if not assessed_capable:
        missing.append("bank has not assessed the customer as able to repay the rest on time")
    return (not missing), "; ".join(missing) or "all conditions met"


def classify_debt_group(days_past_due: int = 0, assessed_fully_collectible: bool = True,
                        schedule_event: str = "none", event_count: int = 0, days_past_due_after_event: int = 0,
                        interest_waived_inability: bool = False, cic_group: int | None = None,
                        recovery_case: str = "none", days_since_recovery_decision: int = 0,
                        inspection_days_overdue: int = 0, borrower_ci_special_control: bool = False,
                        sbv_required_group: int | None = None, higher_risk_triggers: list | tuple = (),
                        held_in_higher_group_1y: bool = False, prior_group: int | None = None,
                        cure: dict | None = None) -> ToolResult:
    if min(days_past_due, days_past_due_after_event, event_count, days_since_recovery_decision,
           inspection_days_overdue) < 0:
        raise ValueError("negative input")
    if schedule_event not in ("none", "term_adjusted", "extended"):
        raise ValueError("schedule_event must be none | term_adjusted | extended")
    if recovery_case not in RECOVERY:
        raise ValueError(f"recovery_case must be one of {RECOVERY}")
    bad = [t for t in higher_risk_triggers if t not in TRIGGERS]
    if bad:
        raise ValueError(f"unknown higher_risk_triggers {bad}; allowed {TRIGGERS}")
    hits: list[tuple[int, str, str]] = []          # (group, rule, citation)
    dpd = days_past_due
    # --- 1. days past due, rescheduling, interest relief (Art. 10(1)) ---
    if dpd == 0 and assessed_fully_collectible:
        hits.append((1, "a(i) current and assessed collectible", _k1(1)))
    elif 0 < dpd < 10 and assessed_fully_collectible:
        hits.append((1, "a(ii) < 10 days past due and assessed collectible", _k1(1)))
    elif dpd <= 90:
        hits.append((2, "b(i) past due up to 90 days (not covered by a(ii))", _k1(2)))
    if 91 <= dpd <= 180:
        hits.append((3, "c(i) 91-180 days past due", _k1(3)))
    if 181 <= dpd <= 360:
        hits.append((4, "d(i) 181-360 days past due", _k1(4)))
    if dpd > 360:
        hits.append((5, "đ(i) more than 360 days past due", _k1(5)))
    if schedule_event != "none" and event_count >= 1:
        after = days_past_due_after_event
        if event_count >= 3:
            hits.append((5, "đ(iv) rescheduled a third time or more", _k1(5)))
        elif event_count == 2:
            hits.append((4, "d(iii) rescheduled a second time, still current", _k1(4)) if after == 0
                        else (5, "đ(iii) rescheduled a second time and past due", _k1(5)))
        elif after == 0:
            hits.append((2, "b(ii) first term adjustment, still current", _k1(2)) if schedule_event == "term_adjusted"
                        else (3, "c(ii) first extension, still current", _k1(3)))
        elif after <= 90:
            hits.append((4, "d(ii) first rescheduling, past due up to 90 days", _k1(4)))
        else:
            hits.append((5, "đ(ii) first rescheduling, past due 91 days or more", _k1(5)))
    if interest_waived_inability:
        hits.append((3, "c(iii) interest waived/reduced because the customer cannot pay", _k1(3)))
    # b(ii), c(ii), d(iii) and đ(iv) exclude "loans under point b of clause 2": a rescheduled loan with a full
    # repayment track record leaves those groups (Art. 10(2)(b))
    resched_current = ("b(ii)", "c(ii)", "d(iii)", "đ(iv)")
    if schedule_event != "none" and event_count >= 1 and cure is not None:
        ok, why = cure_eligible(**cure)
        if ok and any(r.startswith(resched_current) for _, r, _ in hits):
            hits = [h for h in hits if not h[1].startswith(resched_current)]
            if not hits or max(gg for gg, _, _ in hits) == 1:
                hits.append((1, "a(i) current after restructuring", _k1(1)))
            hits.append((max(gg for gg, _, _ in hits), f"2(b) restructured loan with track record ({why})",
                         f"{DOC}:D10.K2.b"))
    base = max(g for g, _, _ in hits)

    # --- 2. moving to a lower group needs a track record (Art. 10(2)) ---
    cure_note = None
    if prior_group is not None:
        prior = _check_group("prior_group", prior_group)
        if prior > base:
            clause = f"{DOC}:D10.K2.b" if (schedule_event != "none" and event_count >= 1) else f"{DOC}:D10.K2.a"
            ok, why = cure_eligible(**(cure or {}))
            if ok:
                cure_note = f"moved down from group {prior}: {why}"
                hits.append((base, f"2 lower-group conditions met ({why})", clause))
            else:
                cure_note = f"stays in group {prior}: {why}"
                hits.append((prior, f"2 previous group {prior} kept until conditions are met ({why})", clause))

    # --- 3. recovery cases and other Art. 10(1) triggers ---
    d = days_since_recovery_decision
    if recovery_case in ("law_violation", "early_recall"):
        pts = {"law_violation": ("iv", "iv", "v"), "early_recall": ("vi", "vi", "vii")}[recovery_case]
        label = {"law_violation": "loan violating the Law on Credit Institutions (Arts 134-136)",
                 "early_recall": "early recall for breach of agreement"}[recovery_case]
        if d < 30:
            hits.append((3, f"c({pts[0]}) {label}, not recovered, < 30 days since recovery decision", _k1(3)))
        elif d <= 60:
            hits.append((4, f"d({pts[1]}) {label}, not recovered, 30-60 days since recovery decision", _k1(4)))
        else:
            hits.append((5, f"đ({pts[2]}) {label}, not recovered, > 60 days since recovery decision", _k1(5)))
    elif recovery_case == "inspection":
        o = inspection_days_overdue
        if o == 0:
            hits.append((3, "c(v) to be recovered under an inspection conclusion, within its deadline", _k1(3)))
        elif o <= 60:
            hits.append((4, "d(v) inspection-conclusion recovery overdue up to 60 days", _k1(4)))
        else:
            hits.append((5, "đ(vi) inspection-conclusion recovery overdue more than 60 days", _k1(5)))
    if borrower_ci_special_control:
        hits.append((5, "đ(viii) borrower is a credit institution under special control", _k1(5)))
    if sbv_required_group is not None:
        g = _check_group("sbv_required_group", sbv_required_group)
        if g >= 3:
            hits.append((g, f"{POINT[g]}(viii/x) group required by the State Bank (Art. 8(4))", _k1(g)))

    group = max(g for g, _, _ in hits)

    # --- 4. moving to a higher group (Art. 10(3)); minimum reading: one step per trigger ---
    raised = []
    if higher_risk_triggers:
        raised.append("+1 for " + ", ".join(sorted(set(higher_risk_triggers))))
    if held_in_higher_group_1y and 2 <= group <= 4:
        raised.append("+1 held in group 2-4 under Art. 10(3)(a)/(b) for 1 year or more without qualifying lower")
    if raised:
        new = min(5, group + len(raised))
        hits.append((new, "3 higher-risk group: " + "; ".join(raised) + " (one step each: interpretation)",
                     f"{DOC}:D10.K3"))
        group = new

    # --- 5. CIC adjustment (Art. 8(3)), upward only ---
    cic_applied = False
    if cic_group is not None:
        c = _check_group("cic_group", cic_group)
        if c > group:
            group, cic_applied = c, True
            hits.append((c, "CIC list puts the customer in a riskier group (Art. 8(3))", f"{DOC}:D8.K3"))

    deciding = [h for h in hits if h[0] == group]
    citations = sorted({cit for _, _, cit in hits if cit != _k1(1) or group == 1} | {_k1(group)})
    facts = [
        Fact("debt_group", group, "count", "classify_debt_group", VERSION, "Debt group 1-5 (TT 31/2024 Art. 10)"),
        Fact("debt_group_name", NAMES[group], "text", "classify_debt_group", VERSION, "Debt group name"),
        Fact("debt_group_is_bad_debt", "yes" if group >= 3 else "no", "label", "classify_debt_group", VERSION,
             "Groups 3-5"),
        Fact("days_past_due", dpd, "days", "classify_debt_group", VERSION, "Days past due on the reporting date"),
    ]
    return ToolResult("classify_debt_group", facts, citations,
                      {"rule_hits": [(g, r) for g, r, _ in hits], "deciding_rule": "; ".join(r for _, r, _ in deciding),
                       "deciding_clause": deciding[-1][2], "cic_adjusted": cic_applied, "cure": cure_note,
                       "method": "quantitative (Art. 10)",
                       "interpretations": ["Art. 10(3): one group step per trigger"] if raised else [],
                       "checked_against": "Circular 37/2025 (Arts 8, 9, 10 not amended; Art. 11(4) deadline only)"})


def classify_off_balance(customer_can_perform: bool = True, law_violation_case: bool = False,
                         paid_on_behalf: bool = False, days_since_payment: int = 0) -> ToolResult:
    """Art. 10(4): off-balance-sheet commitments (a) and amounts the bank paid on the customer's behalf (b).
    Commitments the customer cannot meet go to group 2 'or higher'; group 2 is used (minimum reading)."""
    if days_since_payment < 0:
        raise ValueError("negative input")
    if law_violation_case:
        commit, rule = 3, "a(iii) commitment linked to a c(iv) violation case: group 3 or higher"
    elif not customer_can_perform:
        commit, rule = 2, "a(ii) customer assessed unable to perform: group 2 or higher (minimum used)"
    else:
        commit, rule = 1, "a(i) customer assessed able to perform"
    group, rules = commit, [rule]
    if paid_on_behalf:
        dd = days_since_payment
        paid = 3 if dd < 30 else 4 if dd < 90 else 5
        rules.append(f"b(ii) paid on the customer's behalf, {dd} days overdue from the payment date -> group {paid}")
        if paid < commit:
            rules.append(f"b: not lower than the commitment's group {commit}")
        group = max(paid, commit)
    facts = [Fact("off_balance_group", group, "count", "classify_off_balance", VERSION,
                  "Group of the off-balance commitment or the amount paid on the customer's behalf")]
    return ToolResult("classify_off_balance", facts, [f"{DOC}:D10.K4"], {"rules": rules})


def classify_customer(groups: list[int]) -> ToolResult:
    """Art. 9(1): every loan and commitment of a customer at one bank is placed in the customer's riskiest group."""
    if not groups:
        raise ValueError("need at least one group")
    gs = [_check_group("group", g) for g in groups]
    g = max(gs)
    facts = [Fact("customer_debt_group", g, "count", "classify_customer", VERSION,
                  "Customer-level group: riskiest across all loans and commitments (Art. 9(1))")]
    return ToolResult("classify_customer", facts, [f"{DOC}:D9.K1"], {"loan_groups": gs})


QUAL = {"collectible": 1, "signs_of_weakness": 2, "not_collectible_when_due": 3, "high_loss": 4, "loss": 5}


def classify_qualitative(assessment: str, sbv_approved: bool, years_since_approval: float,
                         quantitative_group: int, provision_test_passed: bool | None = None) -> ToolResult:
    """Art. 11: qualitative method, only with State Bank approval (cl. 1).
    - years 0-3: run both methods, take the riskier (cl. 6(a));
    - years 3-5: run both; the qualitative result is used only if total specific provisions under it are not
      lower than under the quantitative method (cl. 6(b)(ii)-(iii));
    - after 5 years: qualitative, as long as that provisioning test holds (cl. 6(c)); otherwise quantitative."""
    if assessment not in QUAL:
        raise ValueError(f"assessment must be one of {list(QUAL)}")
    q = _check_group("quantitative_group", quantitative_group)
    qual = QUAL[assessment]
    if not sbv_approved:
        g, rule, cit = q, "qualitative method not approved by the State Bank: quantitative group applies", \
            f"{DOC}:D11.K1.{POINT[qual]}"
    elif years_since_approval < 3:
        g, rule, cit = max(q, qual), "first 3 years: both methods, riskier group applies", f"{DOC}:D11.K6.a"
    elif provision_test_passed is None:
        raise ValueError("after 3 years the provisioning test result (provision_test_passed) is required")
    elif years_since_approval < 5:
        g = qual if provision_test_passed else q
        rule = ("years 3-5: qualitative group used, provisions not lower than quantitative" if provision_test_passed
                else "years 3-5: provisioning test failed, quantitative group used")
        cit = f"{DOC}:D11.K6.b"
    else:
        g = qual if provision_test_passed else q
        rule = ("after 5 years: qualitative method" if provision_test_passed
                else "provisioning test failed: back to the quantitative method")
        cit = f"{DOC}:D11.K6.c"
    facts = [Fact("debt_group", g, "count", "classify_qualitative", VERSION, "Debt group 1-5 (TT 31/2024 Art. 11)"),
             Fact("debt_group_name", NAMES[g], "text", "classify_qualitative", VERSION, "Debt group name")]
    return ToolResult("classify_qualitative", facts, sorted({cit, f"{DOC}:D11.K1.{POINT[qual]}"}),
                      {"rule": rule, "qualitative_group": qual, "quantitative_group": q,
                       "method": "qualitative (Art. 11)"})
