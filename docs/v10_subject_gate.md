# v10: subject-support gate for abstention

Date: 2026-12-02 · Code: `src/vcmc/rag/answer.py` (`PolicyQA(subject_gate=…)`), `eval/rag_abstain_eval.py` · Numbers: `reports/rag_abstain.json`

## Problem

v8 and v9 each found the same pre-existing weakness: on their fresh sets, **3 of 10 unanswerable questions were answered**. Examples are "What is a credit default swap?" and "What is expected credit loss under IFRS 9?". Short English questions that share common credit words with some clause pass the coverage gate, so the system cites an unrelated clause, often the sample policy's break-even-PD definition.

The coverage gate measures the share of the *whole question's* weighted words found in the clause. Most of a short question is generic: "what", "credit", "default". The words that say what is actually asked can be missing from the clause, and the question still passes.

## Method

**Subject-support gate.** It applies only to "what/who is …, define …, what does … mean, how is … defined, … là gì" questions that **neither v8 nor v9 lookup answered**:

1. Extract the question's **subject** with the v9 question frames. For example, "credit default swap" or "expected credit loss under IFRS 9". Names of the loaded documents ("in Decree 86/2024") are removed, as in v9.
2. Measure **subject support**: the coverage of the subject alone against the cited clause, taking the better of the English subject and its glossary-translated Vietnamese form. This is the same IDF-weighted measure as the existing gate.
3. If support is below **τ_s**, abstain, with the flag `subject_not_supported`.

Questions without such a frame are untouched, as are the table answers from v8 and v9.

## Protocol (fixed before any result)

- **Tuning (one parameter).** τ_s ∈ {0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0}, chosen on a **dev pool**. The pool is the old English dev split plus the v8 and v9 fresh sets; both fresh sets have already been scored, so they now count as development data. The objective is (abstention on unanswerable + end-to-end correct on answerable) / 2. Ties go to the smaller τ_s, which is less intrusive. τ_s = 0 means the gate is off.
- **New fresh set** (primary evidence), `eval/datasets/rag_abstain_fresh.jsonl`, written and frozen before the code:
  - 25 answerable questions of mixed types (numeric, definitional, lookup, sample policy; 2 in Vietnamese). These measure false abstentions.
  - 20 unanswerable questions: finance terms, ratios and products not covered by the corpus. Many deliberately share credit words with it. 2 are in Vietnamese.
  - SHA-256 `47406ec18d6ff1be2094a9fad995cf442450a4480894a0578368bf7e1b87385d`.

  The set is scored **once**, for the chosen τ_s and for the baseline (v9, current production).

**Adoption rule.** Adopt only if all of these hold:

1. **Fresh set:** abstention on unanswerable questions rises by ≥ 0.15 (3 of 20) over the baseline.
2. **Fresh set:** end-to-end correct on answerable questions falls by at most 0.04 (one question of 25).
3. **Old English test split:** end-to-end correct does not fall, and abstention stays at 100%. This split is contaminated, because its errors were published in week 4.
4. **Vietnamese-question test split:** end-to-end correct does not fall.

If the best τ_s on the dev pool is 0, nothing changes and the fresh set is scored for the baseline only.

## Results (`reports/rag_abstain.json`): **not adopted**

**Tuning on the dev pool (39 answerable, 13 unanswerable questions):**
- τ_s = 0.7 gives the best objective: 0.949, against 0.833 with the gate off.
- Abstention on unanswerable questions rises from 77% to 100%.
- No answerable question in the pool lost its answer at any τ_s.

**Single scoring at τ_s = 0.7:**

| Set | Metric | Baseline (v9) | Gated | Change | Rule |
|---|---|---|---|---|---|
| **Fresh set**, 20 unanswerable | abstention | 80% | **95%** | **+0.15** | ≥ +0.15 ✅ |
| **Fresh set**, 25 answerable | end-to-end correct | 0.72 | 0.72 | 0 | ≥ −0.04 ✅ |
| Old English test split | end-to-end correct | 0.81 | **0.78** | **−0.03** | ≥ 0 ❌ |
| Old English test split | abstention | 100% | 100% | 0 | 100% ✅ |
| Vietnamese-question test split | end-to-end correct | 0.78 | 0.78 | 0 | ≥ 0 ✅ |

**What changed:**
- **Fresh set:** the gate newly refused three unanswerable questions, and nothing it should have answered:
  - "expected loss under IFRS 17" (subject support 0.53);
  - "revolving credit facility" (0.60);
  - "maximum interest rate on consumer loans" (0.62).
- **Old English test, Q28:** "What is the formula for the specific provision of each loan?" was **correct** before and is now refused (support 0.58).
  - The English word "formula" has no glossary translation, so the subject's support falls below 0.7.
  - The Vietnamese version of the same question was already wrong in the baseline and is now refused instead; the score is unchanged.

**Decision.** Criterion 3 fails, so v10 is **not adopted**.
- The code stays for later work. `PolicyQA(subject_gate=…)` defaults to 0, which means off.
- **Production is unchanged.** `config.yaml` was not edited.

## What this shows

- **The weakness is real and the gate addresses it.** On new questions it refused 3 more of 20 off-topic questions at no cost on the fresh set.
- **The gate also hits real questions.** Whenever the subject contains an English word the glossary does not know, support drops, and the gate refuses a question that BM25 answered correctly.
  - The dev pool did not show this: its questions were short and covered by the glossary.
  - The trade-off is therefore uncertain. Measured on 45 + 37 + 32 questions, it is one false refusal against three correct ones.
- **Options for later, each needing its own pre-registered test:**
  - widen the glossary, which only moves the problem;
  - apply the gate only to subjects of at most three content words;
  - count a subject as supported when either its English or its Vietnamese form is fully covered.

  None of these was tried here, to avoid fitting to the test split.

## Reproduce

```bash
.venv/bin/python -m eval.rag_abstain_eval
```
