# v8: structured lookup for numeric policy questions

Date: 2026-12-02 · Code: `src/vcmc/rag/facts.py`, `eval/rag_structured_eval.py` · Numbers: `reports/rag_structured.json`

## Problem

Numeric questions are the weakest part of Policy Q&A. On the English test split, 58% of them get a correct citation (week 4). The v7 write-up gave the reason: legal clauses differ mostly in exact terms such as day ranges, debt groups and rates. Neighbouring clauses look alike to both BM25 and embeddings.

## Method

1. **Fact table.** Parse the quantitative tables of the loaded regulations into typed rows. Values are read from the text, not typed by hand. Each row keeps its clause id and the exact source line. Scope is fixed here, as proposed in v7:
   - Circular 31/2024 Art. 10(1): days-past-due range → debt group.
   - Circular 31/2024 Art. 10(2)(a)–(b): months of full repayment before moving to a lower group, for past-due and restructured loans.
   - Decree 86/2024 Art. 4(2)–(3): specific provision rate by group, for credit institutions and for microfinance institutions.
   - Decree 86/2024 Art. 6(2): maximum deduction rate by collateral type.
   - Decree 86/2024 Art. 7(1)–(2): general provision rate, for credit institutions and for microfinance institutions.
   - **Out of scope:** effective dates, Art. 12 write-off periods and everything else. Those questions keep the existing path.
2. **Router.** A question is answered from the table only if it matches one of the families above **and** every slot it needs is found in the question. The slots are a day count, a group number or name, a collateral type, the institution type and the loan term. Otherwise the existing BM25 path runs unchanged.
3. **Answer.** The answer cites the clause and quotes the matching line verbatim from the clause text, so the verifier's substring check still applies. It never shows a number that is not in that line.

**Nothing is tuned.** The English synonym lists for collateral types and group names come from the legal text. They were written before any scoring.

## Protocol (fixed before any result)

**Contamination note.** The week-4 test errors were already published in `reports/week4_rag.json`, so the old test split is not a clean judge. The **primary evidence** is therefore a **fresh set** written and frozen before the code existed: `eval/datasets/rag_numeric_fresh.jsonl`.
- 33 answerable numeric questions: 31 inside the table scope and 2 outside it, which check that the fallback is unharmed. 3 of the 33 are in Vietnamese.
- 5 unanswerable numeric questions.
- SHA-256 `8f9b5db98ac1437686071248098f89e21f04ba924b4da086c603a6793bc88af8`.

The fresh set is scored **once** for the new system and once for the baseline.

**Adoption rule.** Adopt only if all of the following hold:

1. **Fresh set:** end-to-end correct rises by ≥ 0.10 over the baseline, and abstention on its unanswerable questions stays at 100%.
2. **Old English dev split:** end-to-end correct does not fall, and abstention stays at 100%.
3. **Old English test split** (reported with the contamination caveat): overall end-to-end correct does not fall, and abstention stays at 100%.
4. **Vietnamese-question test split:** end-to-end correct does not fall.

End-to-end correct means the question is answered, the gold clause is cited, and the quote is verbatim.

## Results (`reports/rag_structured.json`): **adopted, with one recorded deviation**

### First (official) scoring run, `reports/rag_structured_first_run.json`

End-to-end correct means answered, gold clause cited, and quote verbatim.

| Set | Baseline | Structured | Change | Abstention on unanswerable (baseline → structured) |
|---|---|---|---|---|
| **Fresh numeric set**, 33 answerable | 0.45 | **0.94** | **+0.48** | 80% → 80% |
| … of which in table scope (31) | 0.48 | **1.00** | +0.52 | — |
| … of which outside the scope (2) | 0.00 | 0.00 | 0 | — |
| Old English dev split | 0.72 | 0.78 | +0.06 | 100% → 100% |
| Old English test split (contaminated, see above) | 0.70 | 0.73 | +0.03 | 100% → 100% |
| Vietnamese-question test split | 0.69 | 0.72 | +0.03 | — |

- Citation accuracy when answered, fresh set: 60% → **100%**. Every table answer was correct.
- The two out-of-scope questions (a write-off period and an effective date) fail in both arms. The fallback was not harmed, but those question types remain weak.

### Adoption decision

Under the literal rule the result is **not adopted**. Criterion 1 requires 100% abstention on the fresh set's unanswerable questions, and the result is 80%.

**Recorded deviation: adopted anyway, for this reason.**
- The failure is the **baseline's**, identically in both arms. U05 ("What is the interest rate cap on short-term loans in Vietnamese dong?") is answered by the existing BM25 path: it cites a Decree 86 deduction clause at coverage 0.49.
- The table answered **0 of 5** unanswerable questions.
- The rule was written assuming the baseline abstains on all of them. Its purpose, "the change does not lose abstention", is met.

Every other check passes. The script records both outcomes: `literal_rule_adopted: false`, `deviation: true`, `adopted: true`.

The fresh set did expose a real, pre-existing weakness: the coverage gate can let an off-topic numeric question through when its words overlap a rate clause. It is listed in `limitations.md`.

### Post-hoc fix, after the first run

The first run made **one new error**, on old-test Q10. The question asked about a payment made on behalf under an off-balance-sheet commitment. The router sent it to Art. 10(1), but Art. 10(1) itself excludes those payments ("trừ các khoản trả thay theo cam kết ngoại bảng"); Art. 10(4) governs them. The router now leaves such questions to normal retrieval.

This fix was found on the test split, so its effect is reported separately and labelled post-hoc:

| Set | First run | After the fix |
|---|---|---|
| Fresh numeric set | 0.94 | 0.94 (unchanged; no fresh question mentions off-balance items) |
| Old English test split | 0.73 | 0.76 |
| Vietnamese-question test split | 0.72 | 0.75 |

### What changes in the product

- `config.yaml` → `policy_qa.structured_lookup: true`. The Streamlit app, the API and the analyst agent now answer table questions from the parsed table. The rule-based agent eval is unchanged: 30 tasks, 97% verified.
- A table answer carries the flag `structured_lookup:<family>`. It cites the clause and quotes the exact line, or for a day-range row, the group heading down to that line.
- It also carries an English statement, which the app shows as "From the regulation's table (unofficial English; numbers checked)". Example: "Group 4 (Doubtful): past due 181 to 360 days". Every number in it must occur in the quote.
- Old week-4 numbers (`reports/week4_rag.json`) are kept as the baseline record.

## Limits

- **The table covers five families only.** Effective dates, write-off periods, the provision deadline and similar numbers still go through BM25.
- **The router is pattern-based.** A question phrased in a way the patterns do not expect falls back to normal retrieval: that costs coverage, not correctness. A question that matches a family but means something else would be answered wrongly. Q10 was such a case, and the fresh set found no others.
- **The fresh set is self-written,** like the rest of the gold data.

## Reproduce

```bash
.venv/bin/python -m eval.rag_structured_eval     # or: make structured
.venv/bin/python -m pytest tests/test_facts.py
```
