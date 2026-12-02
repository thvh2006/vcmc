# v9: term lookup for definitional policy questions

Date: 2026-12-02 · Code: `src/vcmc/rag/facts.py` (`TermTable`), `eval/rag_definition_eval.py` · Numbers: `reports/rag_definition.json`

## Problem

After v8, definitional questions are the weakest type: 62% citation-correct on the English test split. BM25 often cites a clause that *uses* a term instead of the clause that *defines* it. For example, "What is a general provision?" cites the general-provision rate (Decree 86 Art. 7) rather than the definition (Art. 3(6)).

## Method (same pattern as v8)

1. **Term table.** Parse the definitions articles into rows (term → clause → verbatim definition sentence). The term is read from the text: the words before "là" in a Vietnamese article, or before "is" in the sample policy. Scope, fixed here:
   - Circular 31/2024 Art. 3;
   - Decree 86/2024 Art. 3;
   - the sample policy's Art. 2.

   The Decree 86 Art. 3(2) list of what counts as debt is out of scope. So are terms explained in other articles, such as the internal rating system or hard stops.
2. **English names.** Each term gets English names taken from the legal meaning, for example "non-performing loan", "bad debt" and "NPL" for *nợ xấu*. They are written before any scoring.
3. **Router.** It fires only on definitional questions, recognised by the existing `DEFINITIONAL` pattern ("what is …", "define …", "là gì", "được hiểu") **and** only when a known term is the subject of the question. The longest matching term wins, so "specific provision" beats "provision".
   - When a term is defined in both regulations (credit risk, loan, customer), the regulation named in the question wins.
   - Otherwise the default is Decree 86 for provisioning terms and Circular 31 for the rest.
4. **Answer.** The answer cites the clause and quotes the definition sentence verbatim. If nothing matches, normal retrieval runs unchanged.

**Nothing is tuned.** Development used only the regulation text and the old dev split.

## Protocol (fixed before any result)

**Fresh set** (primary evidence), `eval/datasets/rag_definition_fresh.jsonl`, written and frozen before the code:
- 27 answerable definitional questions: 25 in scope and 2 outside it, as a fallback check. 4 of the 27 are in Vietnamese.
- 5 unanswerable ones, about terms not defined in the corpus.
- SHA-256 `364f79d116cf70a33601ffec40ad2464e63375864cb95802fa3713fe12f9efbe`.

For a term defined in both regulations without the question naming one, either clause counts as gold. The fresh set is scored **once**, for v9 and for the baseline (v8, the current production setting).

**Adoption rule.** Learning from v8, abstention is judged *relative to the baseline*. Adopt only if all of these hold:

1. **Fresh set:** end-to-end correct rises by ≥ 0.10. Abstention on unanswerable questions is not lower than the baseline's, and the term table answers **none** of them.
2. **Old English dev split:** end-to-end correct does not fall, and abstention stays at 100%.
3. **Old English test split:** end-to-end correct does not fall, and abstention stays at 100%. This split is contaminated, because its errors were published in week 4.
4. **Vietnamese-question test split:** end-to-end correct does not fall.

## Results (`reports/rag_definition.json`): **adopted**

These are from a single scoring run. The baseline is v8, the production setting before this change. End-to-end correct means the question is answered, the gold clause is cited and the quote is verbatim.

| Set | Baseline (v8) | v9 | Change | Abstention on unanswerable (baseline → v9) |
|---|---|---|---|---|
| **Fresh definitional set** (27 answerable) | 0.26 | **0.93** | **+0.67** | 60% → 60% |
| … in term-table scope (25) | 0.28 | **1.00** | +0.72 | — |
| … outside the scope (2) | 0.00 | 0.00 | 0 | — |
| Old English dev split | 0.78 | 0.78 | 0 | 100% → 100% |
| Old English test split (contaminated) | 0.76 | 0.81 | +0.05 | 100% → 100% |
| Vietnamese-question test split | 0.75 | 0.78 | +0.03 | — |

- Every check of the rule passes, so v9 is adopted. Unlike v8, there is no deviation and no post-hoc fix.
- **No new errors.** Every answer that changed went from wrong or abstained to correct, on every split.
- The term table answered **0 of 5** unanswerable questions.
- The baseline answered 11 of the 27 answerable questions and was right on 64% of those. v9 answers 25 and is right on 100%.
- On the old English test split, the definition type rose from 62% to 88% citation-correct (Q37 and Q43 fixed).
- **Dev was unchanged** because its only routed question (Q36) was already right under v8.

**Pre-existing weakness found again, now on definitions.** The baseline answers two of the five unanswerable questions, and v9 does the same: "What is a credit default swap?" and "What is expected credit loss under IFRS 9?". The BM25 path cites the sample policy's break-even-PD definition, at coverage 0.61 and 0.66, because the words *credit*, *default* and *loss* overlap. Together with v8's U05, this shows the coverage gate is too loose for short English questions that share common credit vocabulary. A possible next step, not yet pre-registered or tested: when a question is clearly definitional but its term is not in the terms table, abstain instead of citing another clause's definition.

## What changes in the product

- `config.yaml` → `policy_qa.definition_lookup: true`. The Streamlit app, the API and the analyst agent use it. The rule-based agent eval is unchanged.
- A definition answer carries the flag `structured_lookup:definition`. It quotes the whole definition sentence verbatim. The app labels the English line "Defined term (unofficial English)", for example: Definition of "general provision" (dự phòng chung).

## Limits

- **Only three definitions articles are covered.** Terms explained elsewhere, such as an internal rating system or a hard stop, fall back to BM25. Both fresh out-of-scope questions fail in both arms.
- **The English names are hand-written.** A synonym the list does not know falls back to normal retrieval: that costs coverage, not correctness.
- **The fresh questions and the English names were written by the same author.** The questions were written first, but the author knew them when choosing names. The names were kept to the standard English term for each concept, with no wording copied from the questions; still, this is not an independent test.

## Reproduce

```bash
.venv/bin/python -m eval.rag_definition_eval     # or: make definitions
.venv/bin/python -m pytest tests/test_facts.py
```
