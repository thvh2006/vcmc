# Week 1 — Go/No-Go Gate (plan §9)

Run date: 2026-11-29 · Source numbers: `reports/week1_baselines.json` · Protocol fixed in `eval/model_eval.py` docstring before results were read.

## Verdict: **GO**, with one change of direction

Polish data passes the sanity checks and the pipeline is sound. It **cannot support out-of-time validation**. The US dataset can, and its license is fine. Recommendation: **make the US dataset the primary Tier-1 dataset in week 2**, and keep Polish as a secondary "not OOT" benchmark.

## Gate question 1 — US dataset license, time and ID columns

| Check | Result |
|---|---|
| License | **CC BY 4.0** (repo LICENSE file, `github.com/sowide/bankruptcy_dataset`, checked via GitHub API) |
| Time column | `fyear` (1999–2018) ✅ |
| Company ID | `company_name` (anonymized, e.g. `C_1`) ✅, so GroupKFold by company works |
| Features | 18 **raw accounting items** (absolute amounts) + industry division / major group → ratios, log revenue and growth can be built |
| Label | Chapter 7 / 11 filing in the next fiscal year (1-year horizon) |
| Not yet done | download, checksum, data contract, check the 18 item definitions in the paper |

## Gate question 2 — Which dataset is primary?

**Polish (checked this week):**

- **Correction to plan §2.1:** the "1-year horizon" is `5year.arff` (5,910 rows, 410 bankrupt, 6.94%), **not** `1year.arff` (7,027 / 271 / 3.86%, which is the 5-year horizon). UCI: the Nth-year file's label is "bankruptcy status after (6−N) years". Primary file is set to `5year.arff`.
- **No calendar year and no company ID** → not OOT. Validation uses 5×5 repeated stratified CV, grouped by exact-duplicate rows.
- **Correction to plan §17.4:** a growth variable does exist (X21 = sales(n)/sales(n−1)); X55 (working capital) is an absolute amount.
- 60 exact-duplicate feature rows in the primary file (no conflicting labels); kept, grouped in the same fold. Data contract warning: 1 row has X2 (liabilities / assets) < 0, which is impossible; kept and logged, to be reviewed in week 2.
- **Validity concern:** UCI says bankrupt firms were observed 2000–2012 and surviving firms 2007–2013. Class is partly confounded with time period / macro conditions. A sign: the 5-year-horizon file is about as predictable as the 1-year one (LR CV AUC 0.905 vs 0.904), which would be odd for a true early-warning signal. This cannot be fixed without dates and goes into `limitations.md`.

**Decision:** US = primary (true OOT 1999–2011 / 2012–2014 / 2015–2018, company groups). Polish = secondary benchmark, always labelled "not out-of-time".

## Gate question 3 — Are baseline AUCs plausible?

Sanity band (set beforehand in `config.yaml`): 0.65 ≤ AUC ≤ 0.985. Primary file, uncalibrated models.

| Model | CV AUC on dev (5×5) | Test AUC (one touch) [95% bootstrap CI] |
|---|---|---|
| Logistic regression | 0.894 ± 0.024 | 0.946 [0.920, 0.967] |
| LR, class-balanced | 0.899 ± 0.025 | 0.956 [0.938, 0.971] |
| GBM (sklearn HGB, depth 3) | 0.942 ± 0.015 | 0.973 [0.957, 0.986] |
| GBM + monotone constraints | 0.942 ± 0.015 | 0.972 [0.956, 0.986] |

- ✅ All inside the band. ✅ Leakage screen: no single feature has univariate AUC > 0.95. ✅ Canary tests show the screen and the model AUC both react to a planted label leak.
- ⚠ **The test split is a favorable draw.** Across 10 other holdout seeds, test AUC averages LR 0.891 (sd 0.027) and GBM 0.945 (sd 0.010), in line with CV. The split was *not* changed (that would be tuning on test), but **CV is the number to quote**: LR ≈ 0.89, GBM ≈ 0.94.
- GBM beats LR by ~0.05 AUC, well above the §18.9 rule (≥ 0.01). Monotone constraints on 9 features cost nothing, so the constrained GBM is the preferred Tier-1 challenger.
- Brier / ECE are in the JSON but not judged yet: calibration is week 2 work.

All horizons, CV AUC (context only):

| File | Horizon | LR | GBM |
|---|---|---|---|
| 5year.arff | 1 y | 0.904 | 0.950 |
| 4year.arff | 2 y | 0.871 | 0.933 |
| 3year.arff | 3 y | 0.854 | 0.923 |
| 2year.arff | 4 y | 0.813 | 0.914 |
| 1year.arff | 5 y | 0.905 | 0.946 |

## Deviations from the plan

| Plan | Actual | Why |
|---|---|---|
| XGBoost | sklearn `HistGradientBoostingClassifier` | XGBoost needs `libomp` on macOS (not installed). HGB plays the same role: shallow GBM, native NaN, monotone constraints. Can swap later. |
| "Metrics OOT thật" (week-1 DoD) | Not possible on Polish | No time column. Moves to week 2 on the US dataset. |
| Python 3.11 | Python 3.9 locally, 3.11 in CI | Only system Python available here. Code is 3.9-compatible. |

## Week 2 first steps

1. Add US dataset loader + checksum + contract; build ratio features from raw items into the catalog (incl. log revenue, growth).
2. Re-run the baseline ladder with true OOT and company-grouped CV.
3. Calibration comparison (Platt / isotonic / prior-shift / scaled-PD control) on OOT.
4. Then simulator + Tier 2 per plan.
