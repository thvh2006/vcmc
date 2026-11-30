# Validation report

Run: 2026-11-29, `make all` from a clean checkout (downloads → every evaluation → 154 tests passing). All numbers below come from `reports/*.json`. They are organised by the three model-risk pillars (SR 11-7 style: development, validation, governance). Results on real data, on SYNTHETIC data and from mock LLMs are kept in separate tables (plan §21.4).

> **Read [`limitations.md`](limitations.md) first.** Short version: the PD is a US bankruptcy proxy, everything facility-related is SYNTHETIC, and no real-LLM results are included.

---

## 1. Development (what was built, on what)

| Component | Data | Method | Details |
|---|---|---|---|
| Tier-1 financial PD | **REAL**: 78,682 US firm-years, 609 bankruptcies | GBM with 10 monotone constraints + Platt; 29 point-in-time ratios | [model card](model_card.md) |
| Tier-1 non-financial PD | **SYNTHETIC** | GBM, out-of-fold logits | [simulator](simulator.md) |
| Tier-2 facility PD | **SYNTHETIC** inputs, REAL financial model frozen as input | LR on logits + facility features; 30 bootstrap refits for an interval | [simulator](simulator.md), [decision](week3_decision.md) |
| Decision layer | config | PD\* = m/(m+LGD); interval rule; strict rules; hard stops; override matrix | [decision](week3_decision.md) |
| Regulatory tools | Circular 31/2024 Art. 10; Decree 86/2024 Art. 4, 6, 7 (official gazette texts) | rule code with clause-level citations | [decision §4](week3_decision.md) |
| Policy RAG | 258 clause-level chunks (2 regulations in Vietnamese + English sample policy) | BM25 (accented + unaccented) + English→Vietnamese glossary; coverage-based abstention | §2.4 |
| Memo + verifier | fact ledger | placeholders only; 11 deterministic checks; retry ≤ 2 → template fallback | §2.5 |

Key data decisions made during development:
- **Polish data rejected as primary.** It has no dates or company IDs, so out-of-time validation is impossible. In addition, the 1-year horizon is the file named `5year.arff`, not `1year.arff` as the plan assumed.
- **US label rebuilt.** The raw label is company-level; we derived a one-year label.
- **Wrong-sign features constrained** (feature set v2), decided on validation data.

---

## 2. Validation

### 2.1 Financial PD on REAL data (out-of-time test 2015–2018, 12,282 firms, 119 bankruptcies)

| Model | Grouped CV (train) | Val AUC | **OOT AUC** [95% CI] |
|---|---|---|---|
| Logistic regression | 0.771 | 0.825 | 0.789 [0.738, 0.834] |
| GBM | 0.831 | 0.905 | 0.879 [0.844, 0.911] |
| **GBM-monotone (chosen)** | 0.828 | 0.904 | **0.872 [0.836, 0.904]** |

| Pre-set acceptance criterion (§18.9) | Result | Pass |
|---|---|---|
| Beats the simple benchmark by ≥ 0.01 AUC | +0.083 vs LR | ✅ |
| Calibration slope 0.8–1.2 | 0.97 (Platt); intercept −0.02; ECE 0.14% | ✅ |
| PSI < 0.25 for every feature | max 0.10 | ✅ |
| \|in-time CV − OOT\| ≤ 0.05 | 0.044 (OOT higher) | ✅ (borderline; reason unconfirmed) |

- **Calibration comparison:** Platt chosen. Raw scores were compressed (slope 1.19). Prior-shift and scaled-PD fixed only the level; isotonic overfit (slope 0.74). See [week2_tier1_oot.md](week2_tier1_oot.md).
- **Explanations:** TreeSHAP adds up exactly (error 1e-14). Single-ratio drivers are unstable across refits (34% top-driver agreement); concept groups are stable (64%), so memo reason codes are written by group.
- Polish secondary benchmark (**not out-of-time**): CV AUC LR 0.894, GBM 0.942.
- **Subgroups** (`reports/sector_oot.json`, `make sector`):

  | SIC division | Firms | Bankruptcies | Observed | Mean PD | AUC [95% CI] |
  |---|---|---|---|---|---|
  | Mining | 658 | 33 | **5.02%** | **1.61%** | 0.849 [0.778, 0.912] |
  | Manufacturing | 6,236 | 41 | 0.66% | 0.86% | 0.851 [0.780, 0.909] |
  | Transport, communications, utilities | 1,025 | 14 | 1.37% | 0.87% | 0.925 [0.857, 0.978] |
  | Retail | 904 | 14 | 1.55% | 1.13% | 0.943 [0.905, 0.976] |
  | Services | 2,532 | 11 | 0.43% | 0.79% | 0.804 [0.669, 0.918] |
  | Wholesale | 448 | 6 | 1.34% | 0.83% | 0.756 [0.452, 0.971] |

  - **Mining** (the 2015–16 commodity crash) accounts for 28% of test bankruptcies, and the model under-predicts it about 3×.
  - Without Mining, AUC is still 0.866 [0.823, 0.905]. So Mining does *not* explain why out-of-time AUC beats in-time CV; that remains open.
  - Ranking holds across sectors; the **level** does not (Mining under-predicted, Manufacturing and Services over-predicted).
  - **Recommendation:** a sector-level calibration adjustment, or a sector feature, before any real use.
- **Data-repair experiment (feature set v3), not adopted:**
  - The repair cut accounting-identity violations from 40.5% to 1.4%, and it helped logistic regression (+0.04 out-of-time AUC).
  - But it lowered the chosen model's val AUC by 0.030, against a pre-set tolerance of 0.005, and pushed `log_market_value` PSI to 0.265.
  - Production stays on v2. See [v3_repair_experiment.md](v3_repair_experiment.md).

### 2.2 Two-tier pipeline on SYNTHETIC data (known true PD; 5 simulator seeds)

| | AUC | Cal. slope | Logit RMSE vs true PD |
|---|---|---|---|
| Oracle (true PD) | 0.890 | 0.98 | 0 |
| Tier-1 financial only | 0.777 | 0.94 | 1.28 |
| Tier-1 non-financial only | 0.649 | 0.92 | 1.57 |
| **Tier 2 (OOF stacking)** | **0.856** | **0.97** | **0.90** |
| Tier 2, in-sample stacking (leaky) | 0.859 | **0.79** | 1.11 |

**Finding:** leaky stacking does **not** raise test AUC. It shows up as overconfidence (slope 0.79), inflated train AUC (0.93 vs 0.87) and a larger error against the truth. Leakage checks must therefore look at calibration and the train-vs-test gap.

### 2.3 Decision bands

| Band | SYNTHETIC: share / default rate | REAL (financial PD only): share / bankruptcy rate |
|---|---|---|
| approve | 34.6% / 1.07% | 84.5% / 0.30% |
| refer | 62.2% / 3.67% | 14.2% / 3.78% |
| decline | 3.1% / 12.9% | 1.3% / 13.8% |

- Default rates rise monotonically by band in both cases.
- **SYNTHETIC severe errors** (true decline, model approve): 35 of 799 true declines (4.4%); 81% of true declines go to REFER.
- The 80% PD interval covers the true PD only **44%** of the time: it reflects estimation noise only.

### 2.4 Policy RAG (gold set: 64 questions, frozen; threshold tuned on dev only; test split shown)

| Metric | English questions (primary) | Original Vietnamese questions (regulations only) |
|---|---|---|
| Recall@1 / @3 / @5 | 0.73 / 0.86 / 0.92 | 0.72 / 0.94 / 0.94 |
| MRR | 0.81 | 0.82 |
| Answer rate (answerable questions) | 81% | 91% |
| Citation accuracy (answered; cited clause is gold **and** quote verbatim) | 80% | 76% |
| End-to-end correct | 65% | 69% |
| Abstention on out-of-scope + injection | **100%** (6/6) | 83% (5/6) |
| "Amended source" warning on amendment questions | 100% | 100% |

- Abstain thresholds: English 0.45, Vietnamese 0.55 (coverage behaves differently per language).
- **Gold-set history:** v1 (Vietnamese) was frozen before any tuning. v2 is its English translation (same IDs, gold clauses and splits), made when the project switched to English.
- **Weak spots:** numeric questions (58% citation-correct). Provision-rate questions often retrieve the microfinance clause (Art. 4(3)) instead of the bank clause (Art. 4(2)).

### 2.5 Memo verifier (mock LLMs; no real-LLM numbers yet)

| Test | Result |
|---|---|
| Red-team: 276 corrupted memos, 16 error types × 6 cases × 3 seeds | **100% detected** for the 15 covered types; each caught by its intended check |
| Known gap: valid citation attached to the wrong claim | **0% detected**, documented |
| False rejects: 6 template + 120 paraphrased clean memos | **0 / 126** |
| Property test: random ledger values → template memo | always passes (40 draws) |
| Pipeline with a lying mock LLM (80% of first drafts corrupted) | contamination **76% before → 0% released**; first-pass 21%; template fallback 6.7%; audit chain intact |

Error types covered:
- **Numbers:** free digits, invented numbers, unit errors, numbers written as words.
- **Meaning:** swapped meaning (right number, wrong quantity), orphan claims, comparisons in the wrong direction, risk words that contradict the band, driver direction flips.
- **Sources:** fake citations, uncited regulation claims.
- **Decision and structure:** band words that disagree with the engine, injected instructions, fake placeholders, missing sections.

One check (V11b, local term–fact binding) was **added after the first red-team run** missed meaning swaps (0% → 100%). The operators were written by the verifier's author, so these rates measure anticipated errors only.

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
- **Change log of validation decisions:** feature set v1 → v2; selection rule amended to a complexity ladder; RAG quote bug fixed; V11b added; per-language RAG thresholds. Each is written up with its reason in the linked documents.

## 4. Open items before any client demo
0. Sector calibration (Mining under-predicted about 3×).
1. Read Circular 37/2025 and update the corpus and the debt-classification rules.
2. Run `python -m eval.real_llm_smoke --n 20` and add `eval/results_real_llm.json` to this report.
3. Repair the US data's decimal-shift errors (40% of rows) and retrain (v3).
4. Run a sector breakdown of the 2015–2018 out-of-time result.
