# Legal review checklist: debt classification and provisioning

For a qualified reviewer. Code: `src/vcmc/tools/debt_classification.py` (v2.0), `src/vcmc/tools/provisioning.py`. Tests: `tests/test_debt_rules.py`, `tests/test_week3_tools.py`. Sources: Circular 31/2024/TT-NHNN as amended by Circular 37/2025/TT-NHNN; Decree 86/2024/ND-CP (texts in `data/policy/`, from the Official Gazette).

**Status: not legally reviewed.** Every rule below was implemented from the text by a non-lawyer. Please mark each row ✅ / ❌ / comment.

## A. Circular 31/2024, Art. 10(1): quantitative groups

| # | Rule as implemented | Clause | Review |
|---|---|---|---|
| A1 | Current and assessed collectible → G1; < 10 days past due and assessed collectible → G1 | 10(1)(a)(i)-(ii) | |
| A2 | Up to 90 days past due (not A1) → G2; 91–180 → G3; 181–360 → G4; > 360 → G5 | 10(1)(b)(i), (c)(i), (d)(i), (đ)(i) | |
| A3 | First term adjustment, current → G2; first extension, current → G3; first rescheduling past due ≤ 90 days → G4, ≥ 91 → G5 | (b)(ii), (c)(ii), (d)(ii), (đ)(ii) | |
| A4 | Second rescheduling, current → G4; past due → G5; third or more → G5 | (d)(iii), (đ)(iii), (đ)(iv) | |
| A5 | Interest waived or reduced because the customer cannot pay → G3 | (c)(iii) | |
| A6 | Loan violating Law on Credit Institutions Arts 134–136, not recovered: < 30 days since the recovery decision → G3; 30–60 → G4; > 60 → G5 | (c)(iv), (d)(iv), (đ)(v) | |
| A7 | To be recovered under an inspection conclusion: within the deadline → G3; overdue ≤ 60 days → G4; > 60 → G5 | (c)(v), (d)(v), (đ)(vi) | |
| A8 | Early recall for breach, not recovered: < 30 days → G3; 30–60 → G4; > 60 → G5 | (c)(vi), (d)(vi), (đ)(vii) | |
| A9 | Borrower is a credit institution under special control → G5 | (đ)(viii) | |
| A10 | Group required by the State Bank → at least that group | (c)(viii), (d)(viii), (đ)(x); Art. 8(4) | |
| A11 | Several rules apply → the riskiest group wins | Art. 10(1) read with Art. 9(1) | |

## B. Art. 10(2): moving to a lower group

| # | Rule as implemented | Clause | Review |
|---|---|---|---|
| B1 | A previously past-due loan keeps its previous (higher) group until **all** of these hold: full repayment for ≥ 3 months (medium/long-term) or ≥ 1 month (short-term); documented; bank has assessed the customer as able to repay the rest on time | 10(2)(a) | |
| B2 | A restructured loan meeting the same three conditions leaves the "restructured, still current" groups b(ii), c(ii), d(iii), đ(iv) | 10(2)(b) and the "except point b of clause 2" wording in those points | |
| B3 | Restructured loans that are **past due** after rescheduling (d(ii), đ(ii), đ(iii)) have no such exception | 10(1) | |
| B4 | **Interpretation:** when the conditions are met, the tool returns the group implied by today's facts (often G1). The text says "a lower-risk group (including group 1)" and leaves the choice to the bank | 10(2) | |
| B5 | Not implemented: the Covid-19 interest-relief cure | 10(2)(c) | |

## C. Art. 10(3): moving to a higher group

| # | Rule as implemented | Clause | Review |
|---|---|---|---|
| C1 | Triggers: profitability, liquidity, leverage or cash-flow ratios deteriorating over 3 consecutive assessments; customer not providing information; administrative sanction for the credit granting | 10(3)(a), (b), (d) | |
| C2 | Held in group 2–4 under (a)/(b) for ≥ 1 year without qualifying for a lower group → raised again | 10(3)(c) | |
| C3 | **Interpretation:** the text says "a higher-risk group" without saying how much higher. The tool raises **one step per trigger** (minimum reading), capped at G5 | 10(3) | |

## D. Other articles

| # | Rule as implemented | Clause | Review |
|---|---|---|---|
| D1 | CIC list group higher than the bank's own → adjust **up** to it; never down | Art. 8(3) | |
| D2 | One group per customer at one bank: the riskiest across all its loans and commitments | Art. 9(1) | |
| D3 | Off-balance commitment: able to perform → G1; unable → G2 ("or higher"; **minimum used**); linked to a c(iv) violation → G3 ("or higher"; minimum used) | 10(4)(a) | |
| D4 | Amount paid on the customer's behalf: overdue < 30 days → G3; 30 to < 90 → G4; ≥ 90 → G5; days counted from the payment date; never lower than the commitment's group under a(ii)/a(iii) | 10(4)(b) | |
| D5 | Qualitative method only with State Bank approval. First 3 years: both methods, riskier wins. Years 3–5: qualitative only if total specific provisions are not lower than under the quantitative method. After that, qualitative while that test holds, otherwise quantitative | Art. 11(1), 11(6)(a)–(c) | |
| D6 | Circular 37/2025 changes Art. 11(4) (approval deadline 30 → 20 days) and Arts 5(5), 7(2), 14, 17. **None changes the rules above** | Circular 37/2025 Arts 1–5 | |
| D7 | Not implemented: product-specific rules (syndication, entrustment, sold/purchased debt, discounting, factoring, letters of credit, repos, certificates of deposit) | Art. 9(2)–(16) | |

## E. Decree 86/2024: provisioning (`provisioning.py`)

| # | Rule as implemented | Clause | Review |
|---|---|---|---|
| E1 | Specific provision rates by group: G1 0%, G2 5%, G3 20%, G4 50%, G5 100% | Art. 4(2) | |
| E2 | Specific provision = (principal − collateral deduction) × rate, floored at 0 | Art. 4 | |
| E3 | Collateral deduction uses the **maximum** rate per collateral type (banks may use lower rates) | Art. 6(2) | |
| E4 | General provision 0.75% of groups 1–4 balances; not on group 5 | Art. 7(1) | |

## Sign-off

Reviewer: ____________  Date: ____________  Result: ☐ approved ☐ approved with changes ☐ not approved
