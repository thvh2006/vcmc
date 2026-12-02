# Limitations (read this first)

**This is a demo and portfolio project. Do not use it for real lending decisions.**

## Data and target
1. **The PD is a bankruptcy proxy for US listed companies,** not a Basel PD and not Vietnamese SMEs. The target is a Chapter 7/11 filing in the next fiscal year. It is derived by us because the source label is company-level (every year of an eventually-failed firm was marked "failed"). Where a failed firm's data ends early, the true horizon is longer than one year.
2. **About 40% of US firm-years break at least one accounting identity** (demo cases are drawn only from rows with no suspect cell) (diagnosed: a thousands separator read as a decimal point) (e.g. current assets above total assets). Most of it looks like shifted decimal points in single cells. These rows are flagged but **not repaired**, so many ratios are noisy. The bankruptcy rate is similar with or without a violation (0.84% vs 0.73%), so this is noise, not leakage. Demo cases use only clean rows. A point-in-time-safe repair (v3) cut violations to 1.4%. It was **not adopted** because the chosen model's val AUC fell 0.030; the tree model appears to draw on the corruption itself. See [v3_repair_experiment.md](v3_repair_experiment.md). The real fix is clean source data.
3a. **Calibration lags market shocks by about two years** (labels arrive that late). Macro and market-stress features were tested in a rolling backtest through 2008 and did not help (0.1% log-loss gain; [v6_macro_and_stress.md](v6_macro_and_stress.md)). Stress tests and a documented overlay rule are the mitigation, not a fix.
3. **Market-value features dominate** the financial model, so it cannot be applied to unlisted firms without retraining on different features. **Market value units were inconsistent in the source** (about 77% of rows recorded in millions while other items are in thousands). Since feature set v4 (2026-11-30) each row's market value is normalised against the same statement's size items; this passed the pre-set validation rule and was adopted ([v4_market_value.md](v4_market_value.md)). It is a heuristic without ground truth, so rows with genuinely extreme market-to-book values can be mis-scaled.
4. **No interest-expense or cash-flow items** exist in the data, so interest coverage and CFO-based ratios are missing.
5. **Few defaults:** 403 / 87 / 119 in train / val / test, so confidence intervals are wide. Differences below about 0.03 AUC mean nothing.
6. **The test set has been scored for several candidates** (feature sets v1, v2, v3, v4a, v4b) and for one measurement-only check (clean rows). Every adoption was decided on validation data under a rule written before results, and each is documented, but the test is no longer untouched. Treat test AUC as mildly optimistic. **Data errors do not appear to inflate it:** on rows without accounting-identity violations, AUC is 0.876 vs 0.886 overall, and a model trained only on such rows does no better ([clean_subset_check.md](clean_subset_check.md)). Quote it as about 0.88 ± 0.03.
7. The Polish dataset (secondary benchmark) has no dates or company IDs: **not out-of-time**. Bankrupt and surviving firms were also sampled from different periods.

## SYNTHETIC components
8. **The non-financial model, the facility (Tier-2) model, all facility, non-financial and debt-status inputs, and the facility PD are SYNTHETIC.** Their metrics validate the pipeline mechanics only and claim nothing about real performance. Simulator coefficients are assumptions written in `config.yaml`.
9. The simulator has one facility per firm (firm and facility default coincide), is logit-additive (favouring a logistic Tier 2) and has no interactions.

## Decision layer
10. **Margin, LGD and approve ratio are illustrative assumptions.** The conservative scenario refers about 61% of synthetic cases to human review.
11. **The PD interval (30 bootstrap refits) measures estimation noise only.** It covered the true PD in only 44% of synthetic cases (nominal 80%); it would need to be about 2.5× wider to reach 80%. Do not read it as a confidence interval for the true PD. See [v5_interval_and_bands.md](v5_interval_and_bands.md).
12. The model **under-declines**: 3% declined vs 10% under the true PD (synthetic). 4.4% of true declines were approved. A pre-registered re-tuning (v5) found **no thresholds** that cut the refer share to ≤ 35% without approving more true declines. The facility model's signal is too weak (correlation 0.55 with the true PD), so workload, safety and over-declining trade off against each other. Which point to choose is a risk-appetite decision; the real fix is more borrower information.

## Regulation and policy
13. **Circular 37/2025 (amending Circular 31/2024) is ingested** from the Official Gazette. It changes only procedural articles (5(5), 7(2), 11(4), 14, 17) and leaves Articles 8 and 10 unchanged. Superseded clauses are replaced by their amendment in answers. **Effective date:** the text says 1 Nov 2025; the vbpl.vn listing says 15 Dec 2025; we follow the text. **A legal reviewer should still sign off** before any client demo, and later amendments are not tracked automatically.
14. Debt classification (v2.0) covers:
    - Art. 10(1) in full: days past due, rescheduling, interest relief, recovery cases, special control, State Bank-required groups;
    - the Art. 10(2) track record needed to move to a lower group, and the Art. 10(3) triggers for a higher one;
    - off-balance commitments (Art. 10(4)), customer-level grouping (Art. 9(1)), CIC adjustment (Art. 8(3)), and the qualitative method with its transition rules (Art. 11).

    Two points are **interpretations**: Art. 10(3) raises one group per trigger, and "group 2 or higher" uses the minimum. Not covered: the Covid-19 cure (10(2)(c)) and the product-specific rules of Art. 9(2)–(16). **Not legally reviewed**; see [legal_review_checklist.md](legal_review_checklist.md).
15. Provisioning uses the **maximum** collateral deduction rates (Decree 86 Art. 6). Banks may use lower ones.
16. The "credit policy" is a **SAMPLE written by this project**, not any bank's policy.

## RAG
17. BM25 only. Hybrid retrieval with a local multilingual embedding model (`multilingual-e5-small`) was tested and **not adopted**: it lowered dev end-to-end accuracy at every weight; its cross-lingual Recall@3 was 0.38 vs 0.82 for BM25 + glossary ([v7_hybrid_retrieval.md](v7_hybrid_retrieval.md)). **19% of answerable English test questions abstain** (9% for Vietnamese). Numeric questions were the weakest (58% citation-correct). Since v8 ([v8_structured_lookup.md](v8_structured_lookup.md)), five numeric families are answered from parsed regulation tables: 31/31 correct on a fresh, self-written set. Numbers outside those families (effective dates, write-off periods) still rely on BM25. Definitions (62%) are now the weakest, and English questions about amended provisions abstain. The coverage gate let one off-topic numeric question (an interest-rate cap) through on the fresh set; the baseline does the same. Abstention on out-of-scope and injection questions is 100% in English and 83% in Vietnamese. Gold questions were written by the author (self-written, self-graded).
18. **English questions work through a hand-written English→Vietnamese legal glossary.** English words outside the glossary lower coverage and push the system towards abstaining. The regulations are quoted in the original Vietnamese (translations would not be the law). Above each quote the app shows **unofficial English key facts** (groups, day ranges, rates, months) extracted by fixed patterns; a number appears only if it is in the quote. In the gold set, 15 of 40 answered regulation questions get key facts; the rest show the quote alone. With an API key, a Claude translation is used instead, but only if its numbers match the quote exactly.

## Verifier (what it does NOT check)
19. Whether a citation **semantically** supports its claim. V12 checks only that the citation's *topic* matches the facts in the sentence; a same-topic but wrong clause would pass. Citations from the analyst agent's policy lookups carry a generic topic and are not topic-checked.
20. Reasoning quality, completeness, or tone of the narrative; semantic contradictions outside the controlled vocabulary.
21. Whether the source documents are current (see 13), or whether retrieval found the right clause (measured separately by the RAG evaluation).
22. Red-team operators were written by the same author who wrote the verifier, so 100% detection on them means "the errors we anticipated are caught". One check (V11b) was added after the first red-team run missed meaning swaps.
23. **No real-LLM results are included.** Mock writers only; run `python -m eval.real_llm_smoke` with your own key.

## Not built (plan "Could"/"Won't")
24. Embedding retrieval, true out-of-time testing of Tier 2, auth and multi-user access, production hardening.
24a. **The audit log on the hosted demo is temporary.** It is a file on the Streamlit Cloud server and is wiped on every restart or sleep. The app says so on the Audit page and offers a download plus an upload check (the hash chain proves an exported copy is complete and unaltered). The API has `GET /audit` (record count and head hash) and `GET /audit/export.jsonl`. Production would need append-only storage (a database without update/delete rights, or a WORM bucket) and access control.
25. **Analyst agent: no real-LLM results yet.** The tool-call metrics come from a rule-based planner and check the harness only.
26. **Sector calibration** (adopted, fitted on 2012–14) only partly corrects Mining in 2015–18 (2.78% vs 5.02% observed on feature set v4). Sector shocks need monitoring, not just calibration. Band reports and the synthetic facility PD use the unshifted financial PD.
