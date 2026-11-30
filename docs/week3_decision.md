# Week 3: decision layer and deterministic tools

Numbers: `reports/week3_bands.json` · Chart: `reports/figures/band_sensitivity.png` · Code: `src/vcmc/decision/`, `src/vcmc/tools/`, `src/vcmc/audit/`, `eval/build_production.py`

> Decision parameters (margin, LGD, thresholds) are **illustrative assumptions** in `config.yaml`, not bank policy. Facility PD is **SYNTHETIC**.

## 1. Bands from cost logic (not copied cut-offs)

Per unit of exposure, a performing loan earns the net margin m and a defaulted one loses LGD. Expected profit is ≥ 0 exactly when PD ≤ **PD\* = m / (m + LGD)**.

| Band | Condition |
|---|---|
| DECLINE | PD_low ≥ PD\* (even the optimistic PD is unprofitable) |
| APPROVE | PD_high < approve_ratio × PD\* |
| REFER | everything else, **including any case whose PD interval crosses PD\*** (plan §18.10) |

The PD interval comes from 30 bootstrap refits. Their spread is applied around the point estimate in log-odds; raw bootstrap quantiles were biased low and often did not bracket the point estimate (fixed and tested).

| Scenario | m | LGD | approve_ratio | PD\* | Approve below |
|---|---|---|---|---|---|
| Conservative (default) | 2.5% | 45% | 0.5 | 5.26% | 2.63% |
| Balanced | 3.5% | 40% | 0.7 | 8.05% | 5.63% |

## 2. Rules (pure functions)

- **Financial PD is a tightening signal only.** APPROVE → REFER if PD_fin ≥ the **KS-optimal cut on validation** (0.80%; flags 19% of val firms) **and** (large facility, i.e. above the 75th percentile, *or* new to bank *or* > 1 prior facility). Financial PD alone can never decline (tested).
- **Hard stops:** tax enforcement or arrears in the last 36 months, bad related parties, current debt group ≥ 3. Each forces at least REFER and **blocks any loosening override**.
- **Override matrix:** approve → refer/decline; refer → approve/decline; decline → refer only (never straight to approve). An override needs a user and a reason code from a fixed list.
- **Audit log:** append-only JSONL with a hash chain. Editing or deleting any earlier record breaks `verify()` (tested).

## 3. Band reports

**(a) SYNTHETIC test cohorts (8,101 cases), conservative scenario.** The true PD is known, so the "true band" can be checked.

| Model band | Share | Observed default rate | Mean true PD |
|---|---|---|---|
| approve | 34.6% | 1.07% | 0.90% |
| refer | 62.2% | 3.67% | 4.10% |
| decline | 3.1% | 12.9% | 13.9% |

- Default rates rise monotonically by band.
- **Severe errors** (true decline, model approve): 35 of 799 true declines (4.4%). 649 (81%) of true declines land in REFER, i.e. human review.
- The model **under-declines** (3.1% vs 9.9% under the true PD). The hidden non-financial factor makes its PDs compressed, and the intervals push uncertain cases to REFER.
- **The 80% PD interval covers the true PD only 44% of the time.** Bootstrap measures estimation noise, not the risk the model cannot see. The interval must not be read as a confidence interval for the true PD.
- Strict rules and hard stops change the band for 6.0% of cases.

**(b) REAL out-of-time 2015–2018 (12,282 firms), financial PD only, same thresholds.** Illustrative: real facility data does not exist.

| Band | Share | Observed bankruptcy rate |
|---|---|---|
| approve | 84.5% | 0.30% |
| refer | 14.2% | 3.78% |
| decline | 1.3% | 13.8% |

"Financially weak" firms (PD_fin ≥ 0.80%) are 21.6% of the test set, with a bankruptcy rate of 3.6% vs 0.25% for the rest.

**(c) Scenario comparison on the same SYNTHETIC cases:** conservative 34.6% / 62.2% / 3.1%; balanced 67.8% / 31.0% / 1.1% (approve / refer / decline). The conservative scenario sends most cases to human review. That is a cost (analyst workload), and it is visible in the sensitivity chart: the refer share falls from about 79% at m = 1% to about 30% at m = 6%.

## 4. Deterministic tools (`src/vcmc/tools/`)

| Tool | Output | Source of rules |
|---|---|---|
| `compute_ratios` | key ratios as facts | feature catalog |
| `score_case` | PD_fin (real) + interval, PD_nonfin / PD_facility (SYNTHETIC) + interval, PD\*, bands, rule hits, controlled risk label | config + models |
| `explain_case` | top-3 concept-group drivers (direction, leading ratio, contribution) | TreeSHAP × Platt slope |
| `classify_debt_group` | group 1–5, name, bad-debt flag, **clause-level citations** | **TT 31/2024 Arts 8(3), 9(1), 10(1)–(4), 11** |
| `estimate_provision` | specific and general provision, collateral deduction | **Decree 86/2024 Art. 4 cl. 1–2, Art. 6 cl. 2, Art. 7 cl. 1** |
| `what_if` | before / after for changed inputs (read-only) | `score_case` |

Every tool is a pure function: the same input gives identical facts (tested on all sample cases), and no tool writes state. Facts carry `id, value, unit, source_tool, tool_version (with config hash), synthetic flag`.

**Debt classification: review required.** Version 2.0 (2026-11-30) implements Circular 31/2024 as amended by Circular 37/2025, which leaves these articles unchanged:
- **Art. 10(1):** days past due, rescheduling, interest relief, recovery cases (Law on Credit Institutions violations, inspection conclusions, early recall), borrowers under special control, State Bank-required groups;
- **Art. 10(2):** a loan keeps its previous group until the repayment track record is met (3 months medium/long-term, 1 month short-term, documented, assessed);
- **Art. 10(3):** higher-risk triggers (one group per trigger: an interpretation);
- **Art. 10(4)** off-balance items, **Art. 9(1)** customer-level group, **Art. 8(3)** CIC adjustment, and the **Art. 11** qualitative method with its transition rules.

Not implemented: the Covid-19 cure (Art. 10(2)(c)) and the product-specific rules of Art. 9(2)–(16). The memo cites the clause that decided the group. Each rule is listed for a reviewer in [legal_review_checklist.md](legal_review_checklist.md).

**Provisioning simplification:** the collateral deduction uses the **maximum** rates of Decree 86 Art. 6 cl. 2; banks may use lower internal rates.

## 5. Sample cases (`data/sample_cases/`)

| Case | Design | Result |
|---|---|---|
| Alpha | low financial risk | approve |
| Beta | median | approve |
| Gamma | financially weak + large unsecured facility | refer (interval crosses PD\*; strict rule also fires) |
| Delta | tax enforcement | refer (the PD interval crosses the approve threshold; the hard stop also fires and blocks any loosening override) |
| Epsilon | firm that really went bankrupt the next year | refer |
| Zeta | existing loan 120 days past due | debt group 3 → **refer** (hard stop); provision USD 2,528k, checked by hand |

Financials are REAL (anonymized US firms, USD thousand). All non-financial, facility and debt-status fields are SYNTHETIC.
