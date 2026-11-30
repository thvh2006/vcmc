# How optimistic is the reported AUC? Clean-row check

Date: 2026-11-30 · Code: `eval/clean_subset_eval.py` (`make clean_check`) · Numbers: `reports/clean_subset.json`

## Question

About 40% of US firm-years carry thousands-separator errors, which are not repaired. In v3 and v4b, repairing them *lowered* the tree model's validation AUC, which suggests the model may partly learn from the corruption itself. A bank's own data would not contain that signal. **How much of the reported out-of-time AUC (0.886) could depend on it?**

## Protocol (fixed before running)

This is a **measurement only**. It changes no model and no decision. It does score the test set once more, which is disclosed in limitations item 6.

**Suspect row:** the row breaks an accounting identity, or any accounting item other than market value has a fractional part (the separator fingerprint).

**Clean row:** not suspect, **and** its prior-year row is either absent or not suspect. Lagged features use the prior row.

| | Measurement |
|---|---|
| A | Production model AUC on the test set: all rows, clean rows, suspect rows; stratified bootstrap 95% CI |
| B | Is corruption itself a signal? Bankruptcy rate and univariate AUC of the suspect flag, on train and test |
| C | **Clean-world model:** GBM-monotone trained on clean train rows only, Platt-calibrated on clean val rows, scored on clean test rows. Compared on the same clean test rows with production, using a paired bootstrap of the AUC difference |

**How to read the results.**
- C is the best available estimate of performance on clean data.
- A large drop from 0.886 (A, all rows) to C means the headline number is optimistic.
- If production and the clean-world model score alike on clean rows, production does not rely on corruption *when it scores clean data*. The headline may still be inflated by easy suspect rows (A, suspect vs clean).
- The clean subset is a different population (not a random sample). Part of any gap can come from the population, not from optimism. B and the bad rates help separate the two.

## Deviation (recorded before the second run)

**The pre-registered definition was unusable.** Almost every row has *some* fractional accounting cell (89–93% per split), so very few clean rows remain:

| | Train | Val | Test |
|---|---|---|---|
| Clean rows (pre-registered definition) | 4.7% | 7.2% | 8.5% |
| Clean bankruptcies | 18 | **0** | **6** |

- With 0 clean validation bankruptcies, the clean-world model (C) cannot be calibrated.
- With 6 clean test bankruptcies, any AUC is noise.
- So the pre-registered analysis is **inconclusive**.

**Added analysis (definition chosen from the counts above, before any AUC under it was seen):**
- Suspect = the row breaks an accounting identity; clean = not suspect and the prior-year row is absent or not suspect.
- This is the documented "40% of rows" measure. A, B and C are run unchanged under it.
- It catches only gross errors: separator errors that keep the identities intact remain in "clean" rows. So it gives a **lower bound** on any optimism, not a full answer.

## Results (`reports/clean_subset.json`; test 2015–2018, 119 bankruptcies)

### Pre-registered definition: inconclusive

- 8.5% of test rows are clean, with 6 bankruptcies. Production AUC on them is 0.982 [0.965, 0.995], which is meaningless at n = 6.
- C was skipped (0 clean validation bankruptcies).

### Accounting-identity definition (deviation above)

**A. Production model on test rows**

| Rows | Firm-years | Bankruptcies | Rate | AUC [95% CI] |
|---|---|---|---|---|
| All | 12,282 | 119 | 0.97% | **0.886** [0.855, 0.916] |
| Clean | 5,238 | 39 | 0.74% | **0.876** [0.817, 0.927] |
| Suspect | 4,619 | 54 | 1.17% | 0.892 [0.840, 0.934] |

(The rest have a suspect prior-year row.)

**B. Is corruption itself a signal?**
- Suspect rows go bankrupt slightly more often: 1.17% vs 0.85% on test, 0.76% vs 0.69% on train.
- The suspect flag alone barely ranks: AUC 0.51 on train, 0.54 on test.

**C. Clean-world model** (trained on 22,371 clean train rows with 143 bankruptcies; val AUC 0.902)

| On the same 5,238 clean test rows | AUC [95% CI] |
|---|---|
| Clean-world model | 0.885 [0.833, 0.933] |
| Production | 0.876 [0.817, 0.927] |
| Difference, production − clean-world (paired bootstrap) | −0.010 [−0.051, +0.029] |

The clean-world model is also well calibrated: mean PD 0.73% vs 0.74% observed.

## Conclusions

1. **No measurable optimism from gross data errors.**
   - On rows without identity violations, production loses about 0.01 AUC (0.886 → 0.876), well inside the noise.
   - A model that never saw a violating row does no better (−0.010, CI spans 0).
   - So production does not depend on corruption when it scores clean data.
2. **The corruption is a weak signal, not a strong one.** Suspect rows are slightly riskier (flag AUC ≈ 0.5), so a little of the headline AUC can come from "easy" suspect rows. The effect is small.
3. **What this does not cover:**
   - Separator errors that leave the identities intact. Almost every row has some fractional cell, so a truly clean subset is too small to test (the pre-registered analysis).
   - The reuse of the test set across feature-set versions. A fresh hold-out would need new data.
4. **Practical reading:** quote the out-of-time AUC as **about 0.88 ± 0.03**, not 0.886 to three decimals.
