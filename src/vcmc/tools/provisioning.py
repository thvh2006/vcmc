"""Specific and general provisions, Decree 86/2024/NĐ-CP Art. 4 (specific), Art. 6 (max collateral deduction
rates), Art. 7 (general 0.75%). Credit institutions other than microfinance institutions.

Simplifications: collateral deduction uses the MAXIMUM rate of Art. 6 clause 2 (a bank may set lower rates); the
collateral value itself (Art. 5) is taken as given; the zero-value conditions of Art. 4 clause 5 are a caller input.
"""
from __future__ import annotations

from vcmc.tools.facts import Fact, ToolResult

DOC = "ND86_2024"
VERSION = "estimate_provision-1.0"
SPECIFIC_RATE = {1: 0.0, 2: 0.05, 3: 0.20, 4: 0.50, 5: 1.00}          # Art. 4 clause 2
POINT_K2 = {1: "a", 2: "b", 3: "c", 4: "d", 5: "đ"}
GENERAL_RATE = 0.0075                                                   # Art. 7 clause 1
# Art. 6 clause 2: maximum deduction rates
DEDUCTION = {
    "deposit_vnd_same_bank": (1.00, "a"), "gov_bond": (0.95, "b"), "gold_bar": (0.95, "b"),
    "deposit_fx_same_bank": (0.95, "b"),
    "local_gov_or_guaranteed_bond_lt1y": (0.95, "c"), "local_gov_or_guaranteed_bond_1to5y": (0.85, "c"),
    "local_gov_or_guaranteed_bond_gt5y": (0.80, "c"),
    "listed_security_credit_institution": (0.70, "d"), "listed_security_corporate": (0.65, "đ"),
    "unlisted_security_listed_ci": (0.50, "e"), "unlisted_security_unlisted_ci": (0.30, "e"),
    "unlisted_security_listed_corporate": (0.30, "g"), "unlisted_security_unlisted_corporate": (0.10, "g"),
    "real_estate": (0.50, "h"), "other": (0.30, "i"),
}


def estimate_provision(exposures: list[dict]) -> ToolResult:
    """exposures: [{principal, group, collateral: [{type, value, eligible=True}]}], amounts in USD thousand."""
    if not exposures:
        raise ValueError("no exposures")
    cites = {f"{DOC}:D4.K1", f"{DOC}:D7.K1"}
    total_spec, total_ci, base_general, rows = 0.0, 0.0, 0.0, []
    for e in exposures:
        a, g = float(e["principal"]), int(e["group"])
        if a < 0 or g not in SPECIFIC_RATE:
            raise ValueError("bad exposure")
        ci = 0.0
        for c in e.get("collateral", []):
            if c["type"] not in DEDUCTION:
                raise ValueError(f"unknown collateral type {c['type']}")
            rate, pt = DEDUCTION[c["type"]]
            if c.get("eligible", True):
                ci += float(c["value"]) * rate
                cites.add(f"{DOC}:D6.K2.{pt}")
            else:
                cites.add(f"{DOC}:D4.K5")
        r = SPECIFIC_RATE[g]
        cites.add(f"{DOC}:D4.K2.{POINT_K2[g]}")
        ri = max(0.0, a - ci) * r
        total_spec += ri
        total_ci += ci
        if g <= 4:
            base_general += a
        rows.append({"principal": a, "group": g, "deduction": ci, "rate": r, "specific": ri})
    general = base_general * GENERAL_RATE
    T = "estimate_provision"
    facts = [
        Fact("provision_specific", total_spec, "money_usd_k", T, VERSION, "Specific provision (Decree 86 Art. 4)"),
        Fact("provision_general", general, "money_usd_k", T, VERSION, "General provision 0.75% (Decree 86 Art. 7)"),
        Fact("provision_total", total_spec + general, "money_usd_k", T, VERSION, "Specific + general provision"),
        Fact("collateral_deduction", total_ci, "money_usd_k", T, VERSION, "Collateral deduction value Ci"),
        Fact("provision_specific_rate", rows[0]["rate"], "percent_rate", T, VERSION,
             "Specific provision rate for the (first) exposure's group"),
    ]
    return ToolResult(T, facts, sorted(cites), {"rows": rows})
