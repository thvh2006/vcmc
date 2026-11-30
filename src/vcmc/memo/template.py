"""Deterministic template memo (no-key mode and the fallback). Built only from ledger facts and citations, so it
passes the verifier by construction (property-tested)."""
from __future__ import annotations

from vcmc.memo.ledger import FactLedger
from vcmc.memo.schema import PH as _PH
from vcmc.memo.schema import SECTIONS, Memo, Section, Sentence


def _s(sid: str, ct: str, t: str) -> Sentence:
    refs = [m.group(2) for m in _PH.finditer(t) if m.group(1) == "F"]
    cits = [m.group(2) for m in _PH.finditer(t) if m.group(1) == "C"]
    return Sentence(sid, ct, t, list(dict.fromkeys(refs)), list(dict.fromkeys(cits)))


def template_memo(L: FactLedger) -> Memo:
    F, C = L.facts, L.citations
    sec = {k: [] for k in SECTIONS}
    b = sec["borrower_summary"]
    if "facility_amount" in F:
        b.append(_s("b1", "numeric", "{{F:borrower_name}} requests {{F:facility_amount}} for {{F:purpose}} as a "
                                     "{{F:product_group}} facility."))
    b.append(_s("b2", "numeric", "Financials for fiscal year {{F:fiscal_year}} show total assets of "
                                 "{{F:total_assets}} and revenue of {{F:revenue}}."))
    b.append(_s("b3", "numeric", "Liabilities to assets stand at {{F:ratio_liab_to_assets}}, the current ratio at "
                                 "{{F:ratio_current_ratio}} and return on assets at {{F:ratio_roa}}."))
    p = sec["pd_and_drivers"]
    p.append(_s("p1", "numeric", "The financial PD (bankruptcy proxy, real-data model) is {{F:pd_fin}}, with a model "
                                 "range of {{F:pd_fin_low}} to {{F:pd_fin_high}}."))
    p.append(_s("p2", "numeric", "The facility PD from the stacked facility model is {{F:pd_facility}}, with a "
                                 "model range of {{F:pd_facility_low}} to {{F:pd_facility_high}}."))
    p.append(_s("p3", "numeric", "The non-financial PD is {{F:pd_nonfin}}."))
    for i in (1, 2, 3):
        if f"driver_{i}_group" in F:
            p.append(_s(f"p{3 + i}", "qualitative",
                        f"Driver group {{{{F:driver_{i}_group}}}}: {{{{F:driver_{i}_direction}}}}, led by "
                        f"{{{{F:driver_{i}_feature}}}} with a log-odds contribution of "
                        f"{{{{F:driver_{i}_contribution}}}}."))
    d = sec["decision_band"]
    d.append(_s("d1", "numeric", "The break-even PD implied by margin and loss given default is "
                                 "{{F:pd_breakeven}}; the threshold for the lowest-risk band is "
                                 "{{F:pd_approve_threshold}}."))
    d.append(_s("d2", "comparative", "The facility PD is {{F:pd_vs_breakeven}} the break-even PD."))
    d.append(_s("d3", "numeric", "Whether the PD range crosses the break-even point: "
                                 "{{F:interval_crosses_breakeven}}."))
    d.append(_s("d4", "recommendation", "Model band {{F:model_band}}; recommended decision band after rules "
                                        "{{F:decision_band}} {{C:c_band}}."))
    d.append(_s("d5", "qualitative", "Overall risk label: {{F:risk_level}}."))
    pc = sec["policy_checks"]
    if "c_debt" in C:
        rule = " and {{C:c_debt_rule}}" if "c_debt_rule" in C else ""
        pc.append(_s("c1", "regulatory", f"Under {{{{C:c_debt}}}}{rule}, the existing exposure is classified as "
                                         "{{F:debt_group_name}}."))
    if "c_prov" in C:
        coll = " {{C:c_collateral}}" if "c_collateral" in C else ""
        pc.append(_s("c2", "regulatory", "The specific provision rate for that group is "
                                         "{{F:provision_specific_rate}} {{C:c_prov}}, giving a specific provision of "
                                         "{{F:provision_specific}} after a collateral deduction of "
                                         f"{{{{F:collateral_deduction}}}}{coll}."))
        pc.append(_s("c3", "regulatory", "The general provision is {{F:provision_general}} {{C:c_general}}, for a "
                                         "total provision of {{F:provision_total}}."))
    if "c_hard" in C:
        pc.append(_s("c4", "regulatory", "Hard stops found: {{F:hard_stop_list}} {{C:c_hard}}."))
    else:
        pc.append(_s("c4", "numeric", "Hard stops found: {{F:n_hard_stops}}."))
    if "c_strict" in C:
        pc.append(_s("c5", "regulatory", "Strict rules applied: {{F:strict_rule_list}} {{C:c_strict}}."))
    pc.append(_s("c6", "regulatory", "Overrides may not move a case straight from the worst band to the best band "
                                     "{{C:c_override}}."))
    r = sec["risks"]
    r.append(_s("r1", "numeric", "Financial weakness flag: {{F:fin_weak_flag}}; strict rules hit: "
                                 "{{F:n_strict_rules}}; hard stops hit: {{F:n_hard_stops}}."))
    sec["conditions"].append(_s("k1", "recommendation", "Any commitment follows the {{F:decision_band}} path, and "
                                                        "human review and sign-off are required in every band "
                                                        "{{C:c_band}}."))
    o = sec["open_items"]
    if "c_debt" in C and C["c_debt"].doc_status == "superseded":
        o.append(_s("o1", "regulatory", "The cited circular {{C:c_debt}} was later amended and the amendment is not "
                                        "in the corpus, so a person must check the classification."))
    o.append(_s("o2", "connector", "Facility, non-financial and debt-status inputs are synthetic demonstration "
                                   "data."))
    return Memo([Section(k, sec[k]) for k in SECTIONS])
