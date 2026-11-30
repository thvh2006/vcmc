# Week 2 (part 1): Tier-1 Financial PD on the US panel, out-of-time

> **Superseded numbers.** This is the week-2 record for feature set v2. Production now runs feature set v4 (market value units normalised): OOT AUC 0.886 [0.852, 0.915], LR 0.865. Current numbers are in [validation_report.md](validation_report.md) and [v4_market_value.md](v4_market_value.md).

Run date: 2026-11-29 · Numbers: `reports/week2_oot.json` · Code: `eval/model_eval_us.py` (protocol in its docstring, fixed before results were read).

**Target:** "PD (bankruptcy proxy)": Chapter 7/11 filing in the next fiscal year, US listed companies. It is not a Basel PD and does not represent Vietnamese borrowers.

## 1. Data findings that change the design

1. **The raw label is company-level, not one-year-ahead.** All 5,220 rows of the 609 eventually-failed companies are marked "failed". Training on it would teach the model "this firm fails at some point" and leak future information into old rows. We derive a one-year label: last observed year of a failed company = 1 (609 positives). See `data/README.md` for the assumption this needs.
2. **Column names were verified, not assumed.** X1–X18 were matched by value against the repo's named paper files. X17 (net sales) equals X14 (revenue) in every row and is dropped.
3. **Row-position features were removed.** Positives are, by construction, the last row of a series, so `years_of_history` (univariate AUC 0.65) and `has_prev_fy` would learn the labelling rule. Both are excluded.
4. **No interest-expense item.** Cost-of-capital and interest-coverage features (part of the BIDV-style concept list) are N/A. They are recorded in `feature_catalog_us.yaml`.

29 features in 7 concept groups, including Altman-style ratios and 5 one-year growth or change features. Lags are used only when the prior row is exactly fiscal year − 1. A test checks that editing a future year never changes past features.

## 2. Splits

| Split | Years | Rows | Bads | Rate |
|---|---|---|---|---|
| train | 1999–2011 | 55,927 | 403 | 0.72% |
| val | 2012–2014 | 10,473 | 87 | 0.83% |
| **test (OOT)** | 2015–2018 | 12,282 | **119** | 0.97% |

Only 119 test bads, so every CI is wide. Differences below about 0.03 AUC are not meaningful.

## 3. Discrimination (feature set v2, final)

| Model | Grouped CV on train (5×2, by company) | Val AUC | **OOT test AUC** [95% CI] |
|---|---|---|---|
| Logistic regression | 0.771 ± 0.024 | 0.825 | 0.789 [0.738, 0.834] |
| LR, class-balanced | 0.771 ± 0.025 | 0.823 | 0.785 [0.738, 0.829] |
| GBM (unconstrained) | 0.831 ± 0.022 | 0.905 | 0.879 [0.844, 0.911] |
| **GBM + monotone (10 features)** | 0.828 ± 0.022 | 0.904 | **0.872 [0.836, 0.904]** |

- **Selection:** GBM-monotone, via the complexity ladder LR → GBM-monotone → GBM. Each step must add ≥ 0.01 val AUC. GBM-monotone adds +0.079 over LR; the unconstrained GBM adds +0.001 over GBM-monotone, which is not enough. The OOT CIs of GBM-monotone and LR do not overlap.
- **Leakage screen:** no feature has univariate AUC > 0.95 (the highest is ROA at 0.72).
- **Generalization gap (§18.9, |gap| ≤ 0.05):** OOT AUC is 0.044 *higher* than in-time CV. That passes, and it is in the safe direction. Plausible reasons: the 2015–2018 failures may be easier to separate (e.g. the 2015–16 energy-sector distress), and many test-window companies already have training history. To be checked by sector in week 6.

### 3a. Amendments made during week 2 (recorded per §18.9 "change with a stated reason")

| # | Change | Reason | Decided on | Effect |
|---|---|---|---|---|
| A1 | Feature set v1 → v2: monotone constraints added to `log_revenue` (−1) and `d_liab_to_assets` (+1) | SHAP showed the unconstrained model learned the opposite of the expected sign for both (Spearman +0.54 / −0.41), most likely a sign flip from overlapping size and leverage measures. §17.1.3 says to investigate before keeping. | Val AUC, 3 seeds: 0.9004 → 0.8997 (sd 0.006) | Test AUC 0.881 → 0.872. CIs overlap almost completely |
| A2 | Selection rule "highest val AUC" → complexity ladder with a 0.01 margin | After A1, the old rule picked the unconstrained GBM on a 0.001 val difference (noise), and that model has the wrong-sign features. The ladder is what plan §18.3 asks for. | Rule logic, not test results | Chosen model unchanged (GBM-monotone) |

Both changes were made after the v1 test numbers had been seen. Neither was chosen *using* test results, but the reader should know the test set has now been scored for two candidates (v1 and v2).

## 4. Calibration (calibrators fit on val, scored on OOT test). Chosen model: GBM-monotone v2

| Method | Brier | ECE | Slope | Intercept | Mean PD (observed 0.97%) |
|---|---|---|---|---|---|
| none (raw) | 0.00915 | 0.37% | 1.19 | 1.13 | 0.68% |
| **Platt** | **0.00905** | **0.14%** | **0.97** | **−0.02** | 0.90% |
| Isotonic | 0.00904 | 0.13% | 0.74 | −0.83 | 0.90% |
| Prior-shift | 0.00911 | 0.32% | 1.20 | 0.98 | 0.78% |
| Scaled PD (negative control) | 0.00907 | 0.26% | 1.18 | 0.75 | 0.90% |

- Raw GBM scores are **too low and too compressed** on later years (slope 1.19 > 1).
- **Prior-shift and scaled-PD only move the level**; the slope stays about 1.2. A level fix cannot repair a shape problem.
- **Isotonic** matches Platt on Brier and ECE, but its slope of 0.74 is outside the 0.8–1.2 band. It overfits the 87 val bads.
- **Platt** fixes both level and slope (0.97) and is the chosen calibrator.
- Caveat: Brier differences between methods are in the 5th decimal and their CIs overlap. The choice rests on slope and ECE, not on a significant Brier gain.

Reliability on test (deciles, Platt): the top decile predicts 5.9% and observes 6.2%. The bottom decile predicts 0.04% and observes 0.16% (2 defaults in 1,229). See `reports/week2_oot.json → final.reliability_test`.

## 5. Stability

- Score PSI train → test: **0.009** (stable).
- No feature has PSI > 0.25. The largest is `log_market_value` at 0.10 (price levels drift upward over time).

## 6. Explanations (SHAP reason codes): `reports/week2_explain.json`

- TreeSHAP on the GBM. Contributions add up exactly to the model log-odds (max error 1e-14). Calibrated contributions = Platt slope (1.23) × SHAP, which is also exact.
- Top global drivers on test: market equity / liabilities, net margin, quick ratio, inventory / revenue, market-value growth, log market value, liabilities / assets, ROA.
- **Feature-level drivers are unstable** across refits on different company folds. Mean top-5 Jaccard is 0.37, and the top driver of a case agrees between two refits only **34%** of the time. Many ratios are near-substitutes.
- **Concept-group drivers are stable:** a case's top group agrees **64%** of the time, and group importance ranks correlate at 0.93 across folds. → Memo reason codes are written **by concept group** (structure, profitability, liquidity, growth, …), with the group's leading ratio as supporting detail.
- Remaining weak sign conflict: `d_roa` (expected −, learned Spearman +0.10). Small; recorded in the model card, not tuned further.

## 7. Status vs plan week 2

| Item | Status |
|---|---|
| Tier-1 Financial on real data with true OOT | ✅ this report |
| Calibration comparison (4 methods + negative control) | ✅ |
| Metrics with CI | ✅ |
| Simulator + Tier-1 Non-financial (SYNTHETIC) | ✅ `docs/simulator.md` |
| Tier-2 facility stacking with OOF logits | ✅ `docs/simulator.md` |
| SHAP reason codes + stability | ✅ §6 |
| Model artifact with feature-set guard + registry | ✅ `artifacts/tier1_fin_us_gbm_monotone_platt_v2`, `models/registry.json` |
| Model card v1 | ✅ `docs/model_card.md` |

Polish dataset: kept as a secondary benchmark (`reports/week1_baselines.json`), always labelled "not out-of-time".
