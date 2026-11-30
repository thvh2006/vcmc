"""Quantitative debt classification, TT 31/2024/TT-NHNN Article 10 clause 1 (+ Art. 8 clause 3 CIC adjustment).

Scope: on-balance-sheet loans, quantitative method only. Not implemented: qualitative method (Art. 11), off-balance
commitments (Art. 10 clause 4), downgrades for violations / inspection conclusions (Art. 10 c(iv)-(vi) etc.),
upgrades (Art. 10 clause 2), and the "higher risk" triggers of Art. 10 clause 3.
Checked 2026-11-30 against Circular 37/2025/TT-NHNN (the only amendment found): it amends Articles 5(5), 7(2), 11(4),
14 and 17 and leaves Articles 8 and 10 unchanged, so the rules below are current as of that date. A legal reviewer
should still sign off before any non-demo use.
"""
from __future__ import annotations

from vcmc.tools.facts import Fact, ToolResult

DOC = "TT31_2024"
VERSION = "classify_debt_group-1.0"
NAMES = {1: "Group 1 (Standard)", 2: "Group 2 (Special mention)", 3: "Group 3 (Substandard)",
         4: "Group 4 (Doubtful)", 5: "Group 5 (Loss)"}
POINT = {1: "a", 2: "b", 3: "c", 4: "d", 5: "đ"}


def classify_debt_group(days_past_due: int = 0, assessed_fully_collectible: bool = True,
                        schedule_event: str = "none", event_count: int = 0, days_past_due_after_event: int = 0,
                        interest_waived_inability: bool = False, cic_group: int | None = None) -> ToolResult:
    if days_past_due < 0 or days_past_due_after_event < 0 or event_count < 0:
        raise ValueError("negative input")
    if schedule_event not in ("none", "term_adjusted", "extended"):
        raise ValueError("schedule_event must be none | term_adjusted | extended")
    hits: list[tuple[int, str]] = []
    dpd = days_past_due
    # Group 1 / 2 by days past due
    if dpd == 0 and assessed_fully_collectible:
        hits.append((1, "a(i) current and assessed collectible"))
    elif 0 < dpd < 10 and assessed_fully_collectible:
        hits.append((1, "a(ii) < 10 days past due and assessed collectible"))
    elif dpd <= 90:
        hits.append((2, "b(i) past due up to 90 days (not covered by a(ii))"))
    if 91 <= dpd <= 180:
        hits.append((3, "c(i) 91-180 days past due"))
    if 181 <= dpd <= 360:
        hits.append((4, "d(i) 181-360 days past due"))
    if dpd > 360:
        hits.append((5, "đ(i) more than 360 days past due"))
    # Schedule events (rescheduling)
    if schedule_event != "none" and event_count >= 1:
        after = days_past_due_after_event
        if event_count >= 3:
            hits.append((5, "đ(iv) rescheduled a third time or more"))
        elif event_count == 2:
            hits.append((4, "d(iii) rescheduled a second time, still current") if after == 0
                        else (5, "đ(iii) rescheduled a second time and past due"))
        else:
            if after == 0:
                hits.append((2, "b(ii) first term adjustment, still current") if schedule_event == "term_adjusted"
                            else (3, "c(ii) first extension, still current"))
            elif after <= 90:
                hits.append((4, "d(ii) first rescheduling, past due up to 90 days"))
            else:
                hits.append((5, "đ(ii) first rescheduling, past due 91 days or more"))
    if interest_waived_inability:
        hits.append((3, "c(iii) interest waived/reduced because the customer cannot pay"))
    group = max(g for g, _ in hits)
    citations = sorted({f"{DOC}:D10.K1.{POINT[g]}" for g, _ in hits})
    cic_applied = False
    if cic_group is not None:
        if not 1 <= int(cic_group) <= 5:
            raise ValueError("cic_group must be 1..5")
        if int(cic_group) > group:
            group, cic_applied = int(cic_group), True
            citations.append(f"{DOC}:D8.K3")
    rule = "; ".join(r for g, r in hits if g == max(g2 for g2, _ in hits))
    facts = [
        Fact("debt_group", group, "count", "classify_debt_group", VERSION, "Debt group 1-5 (TT 31/2024 Art. 10)"),
        Fact("debt_group_name", NAMES[group], "text", "classify_debt_group", VERSION, "Debt group name"),
        Fact("debt_group_is_bad_debt", "yes" if group >= 3 else "no", "label", "classify_debt_group", VERSION,
             "Groups 3-5"),
        Fact("days_past_due", dpd, "days", "classify_debt_group", VERSION, "Days past due on the reporting date"),
    ]
    return ToolResult("classify_debt_group", facts, citations,
                      {"rule_hits": hits, "deciding_rule": rule, "cic_adjusted": cic_applied,
                       "checked_against": "Circular 37/2025 (Arts 8, 10 not amended)"})
