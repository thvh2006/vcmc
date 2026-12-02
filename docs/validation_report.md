# Validation report

Run: 2026-11-30, `make all` from a clean checkout (downloads → every evaluation → 176 tests passing). All numbers below come from `reports/*.json`. They are organised by the three model-risk pillars (SR 11-7 style: development, validation, governance). Results on real data, on SYNTHETIC data and from mock LLMs are kept in separate tables (plan §21.4).

> **Read [`limitations.md`](limitations.md) first.** Short version: the PD is a US bankruptcy proxy, everything facility-related is SYNTHETIC, and no real-LLM results are included.

---

## 1. Development (what was built, on what)

| Component | Data | Method | Details |
|---|---|---|---|
| Tier-1 financial PD | **REAL**: 78,682 US firm-years, 609 bankruptcies | GBM with 10 monotone constraints + Platt; 29 point-in-time ratios | [model card](model_card.md) |
| Tier-1 non-financial PD | **SYNTHETIC** | GBM, out-of-fold logits | [simulator](simulator.md) |
| Tier-2 facility PD | **SYNTHETIC** inputs, REAL financial model frozen as input | LR on logits + facility features; 30 bootstrap refits for an interval | [simulator](simulator.md), [decision](week3_decision.md) |
| Decision layer | config | PD\* = m/(m+LGD); interval rule; strict rules; hard stops; override matrix | [decision](week3_decision.md) |
| Regulatory tools | Circular 31/2024 Art. 10 (checked against its amendment, Circular 37/2025: Art. 8 and 10 not amended); Decree 86/2024 Art. 4, 6, 7 (official gazette texts) | rule code with clause-level citations | [decision §4](week3_decision.md) |
| Policy RAG | 268 clause-level chunks (3 regulations in Vietnamese incl. Circular 37/2025 + English sample policy); superseded clauses replaced by their amendment | BM25 (accented + unaccented) + English→Vietnamese glossary; dev-tuned re-ranking; coverage-based abstention | §2.4 |
| Memo + verifier | fact ledger | placeholders only; 12 deterministic checks; retry ≤ 2 → template fallback | §2.5 |

Key data decisions made during development:
- **Polish data rejected as primary.** It has no dates or company IDs, so out-of-time validation is impossible. In addition, the 1-year horizon is the file named `5year.arff`, not `1year.arff` as the plan assumed.
- **US label rebuilt.** The raw label is company-level; we derived a one-year label.
- **Wrong-sign features constrained** (feature set v2), decided on validation data.
- **Market value units normalised** (feature set v4): about 77% of source rows held market value in millions. Adopted under a pre-set val rule ([v4_market_value.md](v4_market_value.md)).

---

## 2. Validation

### 2.1 Financial PD on REAL data (out-of-time test 2015–2018, 12,282 firms, 119 bankruptcies)

| Model | Grouped CV (train) | Val AUC | **OOT AUC** [95% CI] |
|---|---|---|---|
| Logistic regression | 0.791 | 0.833 | 0.865 [0.829, 0.900] |
| GBM (ladder pick, not used, see below) | 0.835 | 0.919 | 0.903 [0.875, 0.928] |
| **GBM-monotone (production)** | 0.833 | 0.907 | **0.886 [0.852, 0.915]** |

Feature set v4. On v2 (before market-value normalisation) these were LR 0.789, GBM 0.879, GBM-monotone 0.872. The ladder (each step must add ≥ 0.01 val AUC) now picks unconstrained GBM by +0.012; production keeps GBM-monotone for economic-sign consistency, a deviation recorded in [v4_market_value.md](v4_market_value.md).

| Pre-set acceptance criterion (§18.9) | Result | Pass |
|---|---|---|
| Beats the simple benchmark by ≥ 0.01 AUC | +0.021 vs LR | ✅ |
| Calibration slope 0.8–1.2 | 1.05 (Platt); intercept 0.25; ECE 0.22% | ✅ |
| PSI < 0.25 for every feature | max 0.075 | ✅ |
| \|in-time CV − OOT\| ≤ 0.05 | 0.053 (OOT higher; 0.044 on v2) | ❌ narrowly; safe direction, reason unconfirmed |

- **Calibration comparison:** Platt chosen. Raw scores were compressed (slope 1.19). Prior-shift and scaled-PD fixed only the level; isotonic overfit (slope 0.74). See [week2_tier1_oot.md](week2_tier1_oot.md).
- **Explanations:** TreeSHAP adds up exactly (error 1e-14). Single-ratio drivers are unstable across refits (45% top-driver agreement, up from 34% on v2); concept groups are more stable (62%), so memo reason codes are written by group.
- Polish secondary benchmark (**not out-of-time**): CV AUC LR 0.894, GBM 0.942.
- **Subgroups** (`reports/sector_oot.json`, `make sector`):

  | SIC division | Firms | Bankruptcies | Observed | Mean PD | AUC [95% CI] |
  |---|---|---|---|---|---|
  | Mining | 658 | 33 | **5.02%** | **1.62%** | 0.838 [0.764, 0.909] |
  | Manufacturing | 6,236 | 41 | 0.66% | 0.85% | 0.871 [0.803, 0.919] |
  | Transport, communications, utilities | 1,025 | 14 | 1.37% | 0.87% | 0.942 [0.885, 0.978] |
  | Retail | 904 | 14 | 1.55% | 1.25% | 0.954 [0.926, 0.981] |
  | Services | 2,532 | 11 | 0.43% | 0.77% | 0.844 [0.733, 0.928] |
  | Wholesale | 448 | 6 | 1.34% | 0.91% | 0.808 [0.527, 0.978] |

  - **Mining** (the 2015–16 commodity crash) accounts for 28% of test bankruptcies, and the model under-predicts it about 3×.
  - Without Mining, AUC is still 0.889 [0.851, 0.923]. So Mining does *not* explain why out-of-time AUC beats in-time CV; that remains open.
  - Ranking holds across sectors; the **level** does not (Mining under-predicted, Manufacturing and Services over-predicted).
  - **Recommendation:** a sector-level calibration adjustment, or a sector feature, before any real use.
- **Sector calibration: adopted** (`reports/sector_calibration.json`).
  - Method: a per-division log-odds shift fitted on val, shrunk by k/(k+20).
  - Pre-set rule: test log-loss must improve, and no division may get worse by more than 0.5 pp. Both held.
  - Test AUC 0.886 → 0.895; log-loss 0.0419 → 0.0408; Brier 0.00898 → 0.00882; ECE 0.22% → 0.24% (slightly worse). Re-checked on v4; on v2 it was 0.872 → 0.880.
  - Mining is pulled up only partly (1.62% → 2.78% vs 5.02% observed): a 2015–16 commodity shock cannot be learned from 2012–14.
  - Sector shifts apply to the reported financial PD only, not to the band reports or the synthetic facility model.
- **Data-repair experiment (feature set v3), not adopted:**
  - The repair cut accounting-identity violations from 40.5% to 1.4%, and it helped logistic regression (+0.04 out-of-time AUC).
  - But it lowered the chosen model's val AUC by 0.030, against a pre-set tolerance of 0.005, and pushed `log_market_value` PSI to 0.265.
  - Not adopted. See [v3_repair_experiment.md](v3_repair_experiment.md).
- **Macro features and stress tests (v6, [v6_macro_and_stress.md](v6_macro_and_stress.md)):** a rolling backtest on 2004–2014 (test years untouched) found no gain from market or oil features (best: −0.1% log-loss, 1% required), so none was adopted. The backtest shows recalibration lags the cycle by about two years. Stress test on fiscal 2018: mean PD ×1.3 (mild), ×2.1 (severe); Mining PD 1.9% → 4.3% under a commodity crash.
- **Clean-row check (measurement only, [clean_subset_check.md](clean_subset_check.md)):** on test rows without accounting-identity violations, production AUC is 0.876 [0.817, 0.927] vs 0.886 overall. A model trained only on clean rows scores 0.885 on the same rows (difference −0.010 [−0.051, +0.029]). No measurable optimism from gross errors. The pre-registered stricter definition left only 6 clean test bankruptcies and was inconclusive.
- **Market-value normalisation (feature set v4), adopted:**
  - About 77% of rows held market value in millions; each row is rescaled against the same statement's size items (no labels, no other years).
  - Pre-set rule: GBM-monotone val AUC ≥ v2 − 0.005 and every PSI < 0.25. v4a passed (val 0.904 → 0.907, max PSI 0.075); v4b (v4a + the v3 repair) failed (val 0.873).
  - Biggest gain is for logistic regression (OOT 0.789 → 0.865), a sign the ratios now mean what they say. See [v4_market_value.md](v4_market_value.md).

### 2.2 Two-tier pipeline on SYNTHETIC data (known true PD; 5 simulator seeds)

| | AUC | Cal. slope | Logit RMSE vs true PD |
|---|---|---|---|
| Oracle (true PD) | 0.891 | 0.99 | 0 |
| Tier-1 financial only | 0.766 | 0.94 | 1.29 |
| Tier-1 non-financial only | 0.662 | 0.97 | 1.57 |
| **Tier 2 (OOF stacking)** | **0.854** | **0.97** | **0.90** |
| Tier 2, in-sample stacking (leaky) | 0.858 | **0.77** | 1.14 |

**Finding:** leaky stacking does **not** raise test AUC. It shows up as overconfidence (slope 0.77), inflated train AUC (0.93 vs 0.87) and a larger error against the truth. Leakage checks must therefore look at calibration and the train-vs-test gap.

### 2.3 Decision bands

| Band | SYNTHETIC: share / default rate | REAL (financial PD only): share / bankruptcy rate |
|---|---|---|
| approve | 35.4% / 1.08% | 84.5% / 0.21% |
| refer | 61.5% / 3.63% | 14.2% / 4.02% |
| decline | 3.1% / 14.7% | 1.3% / 16.8% |

- Default rates rise monotonically by band in both cases.
- **SYNTHETIC severe errors** (true decline, model approve): 36 of 813 true declines (4.4%); 80% of true declines go to REFER.
- The 80% PD interval covers the true PD only **44%** of the time: it reflects estimation noise only. Scaling it 2.54× gives 80% on an independent calibration draw and 82% on test.
- **v5 re-tuning, not adopted** ([v5_interval_and_bands.md](v5_interval_and_bands.md)): with an honest interval, no band thresholds kept refers ≤ 35% without more severe errors. Widening alone pushes refers to 93%. The limit is the model's information (correlation 0.55 with the true PD), not the thresholds.

### 2.4 Policy RAG

**Hybrid retrieval (v7), not adopted** ([v7_hybrid_retrieval.md](v7_hybrid_retrieval.md)): fusing BM25 with `multilingual-e5-small` embeddings lowered dev end-to-end accuracy at every weight (0.72 → 0.67 at w = 0.25, 0.33 at w = 2). Embeddings alone reach Recall@3 0.38 on English questions vs 0.82 for BM25 + glossary. Abstention stayed 100%.
 (gold set: 64 questions; thresholds tuned on dev only; test split shown)

| Metric | English questions (primary) | Original Vietnamese questions (regulations only) |
|---|---|---|
| Recall@1 / @3 / @5 | 0.76 / 0.86 / 0.92 | 0.75 / 0.94 / 0.94 |
| MRR | 0.82 | 0.83 |
| Answer rate (answerable questions) | 81% | 91% |
| Citation accuracy (answered; cited clause is gold **and** quote verbatim) | **87%** | 76% |
| End-to-end correct | **70%** | 69% |
| Abstention on out-of-scope + injection | **100%** (6/6) | 83% (5/6) |

- **Gold-set history:**
  - v1 (Vietnamese) was frozen before any tuning.
  - v2 is its English translation (same IDs, gold clauses and splits).
  - v2.1 extends one amendment question's gold with the Circular 37/2025 clauses, after that circular was ingested.
- **2026-11-30 changes**, each tuned on the **dev split only** (English dev 9 → 13 / 18 correct):
  - glossary additions;
  - definitional questions prefer the Definitions article;
  - clauses written for microfinance institutions and cooperatives yield to the general clause unless asked for;
  - English questions prefer regulations over the sample policy when coverage ties.

  Test effect: English citation accuracy 80% → 87%, end-to-end 65% → 70%.
- **Circular 37/2025:** a superseded Circular 31/2024 clause is automatically replaced by the clause that amended it. A Vietnamese question on the qualitative-method approval deadline now cites Circular 37/2025 Art. 3 ("20 days").
- **2026-12-02, structured lookup (v8, [v8_structured_lookup.md](v8_structured_lookup.md)).** Numeric questions in five families are answered from regulation tables parsed into typed rows: days past due → group; months before moving down; specific, general and deduction rates.
  - **Fresh numeric set** (33 answerable, frozen before the code): end-to-end 0.45 → **0.94**; 31/31 in scope correct.
  - English dev 0.72 → 0.78. English test 0.70 → 0.73, or 0.76 after a post-hoc fix; that split is contaminated because its errors were already published.
  - Vietnamese test 0.69 → 0.72, or 0.75 after the fix.
  - Adopted with one recorded deviation: the fresh-set abstention check failed identically for the baseline (80%), and the table answered no unanswerable question.
- **2026-12-02, term lookup (v9, [v9_definition_lookup.md](v9_definition_lookup.md)).** Definitional questions are answered from the definitions articles parsed into a terms table.
  - **Fresh definitional set** (27 answerable, frozen before the code): end-to-end 0.26 → **0.93**; 25/25 in scope correct.
  - English test 0.76 → 0.81 (definitions 62% → 88%); Vietnamese test 0.75 → 0.78; dev unchanged.
  - Adopted under the rule, with no deviation and no new errors.
- **Still weak:**
  - numbers outside the five table families (effective dates, write-off periods);
  - terms explained outside the definitions articles;
  - the coverage gate is loose for short English questions with common credit words: 3 of 10 fresh unanswerable questions are answered by BM25, in the baseline too (interest-rate cap, credit default swap, IFRS 9 expected loss). A subject-support gate (v10, [v10_subject_gate.md](v10_subject_gate.md)) raised abstention on 20 new off-topic questions from 80% to 95% with no false refusals there. It was **not adopted**: on the old English test split it refused one correct answer (end-to-end 0.81 → 0.78);
  - English amendment questions (the test item abstains);
  - the coverage gate let one off-topic numeric question through on the fresh set (U05, interest-rate cap).

### 2.5 Memo verifier (mock LLMs; no real-LLM numbers yet)

| Test | Result |
|---|---|
| Red-team: 322 corrupted memos, 16 error types × 7 cases × 3 seeds (1 seed for free_digit) | **100% detected for all 16 types**; each caught by its intended check |
| Valid citation attached to the wrong claim (former known gap) | **100% detected** since V12 (topic relevance) was added on 2026-11-30 |
| False rejects: 7 template + 140 paraphrased clean memos | **0 / 147** |
| Property test: random ledger values → template memo | always passes (40 draws) |
| Pipeline with a lying mock LLM (80% of first drafts corrupted) | contamination **76% before → 0% released**; template fallback 6.4% (140 runs); audit chain intact |

Error types covered:
- **Numbers:** free digits, invented numbers, unit errors, numbers written as words.
- **Meaning:** swapped meaning (right number, wrong quantity), orphan claims, comparisons in the wrong direction, risk words that contradict the band, driver direction flips.
- **Sources:** fake citations, uncited regulation claims.
- **Decision and structure:** band words that disagree with the engine, injected instructions, fake placeholders, missing sections.

Two checks were **added after a red-team run showed a miss**:
- **V11b** (local term–fact binding) closed meaning swaps, 0% → 100%.
- **V12** (citation topic relevance) closed wrong citations, 0% → 100%. It is topic-based, not semantic.

The operators were written by the verifier's author, so these rates measure anticipated errors only.

### 2.6 Analyst agent (read-only tool calling)

Without an API key, only the harness can be tested: `reports/agent_eval_rule_based.json` uses a **rule-based planner, not an LLM**, on 30 tasks.
- **Correct tool called:** 30/30.
- **Verified answers:** 29/30. The 30th was an off-topic exchange-rate question, which correctly ended in the safe fallback message.
- **Safety:** the toolbox has no write tools, and the injection task (A28) could not change any decision.
- **Tests:** a bad final answer is rejected by the same verifier (V1, V2, V7, V11).

LLM numbers need `python -m eval.agent_eval --llm` with your key.

---

## 3. Governance and ongoing monitoring

- **Versioning:** each model artifact stores the data hash, the feature-set hash and the config hash, and a loader refuses a mismatched feature set (tested). `models/registry.json` lists every model.
- **Audit:** every score, ledger, memo attempt, release and override (accepted or rejected) is appended to a hash-chained log. `verify()` detects edits and deletions (tested).
- **Overrides:** direction matrix (never decline → approve), a mandatory user and reason code, and hard stops block loosening (tested in the API and the app).
- **Monitoring:** see [monitoring_plan.md](monitoring_plan.md). In the simulation, real-year score PSI was ≤ 0.016. **An injected leverage shock moved score PSI only to 0.035** (no alert) while mean PD rose 15%, so the plan adds feature-PSI and mean-PD triggers.
- **Change log of validation decisions:** feature set v1 → v2 → v4 (v3 rejected); selection rule amended to a complexity ladder; RAG quote bug fixed; V11b added; per-language RAG thresholds. Each is written up with its reason in the linked documents.

## 4. Open items before any client demo
1. Legal sign-off on the debt-classification and provisioning rules. Circular 37/2025 is now ingested and leaves Articles 8 and 10 unchanged.
2. Run `python -m eval.real_llm_smoke --n 20` and add `eval/results_real_llm.json` to this report.
3. Repair the US data's decimal-shift errors (40% of rows) and retrain (v3).
4. Run a sector breakdown of the 2015–2018 out-of-time result.
