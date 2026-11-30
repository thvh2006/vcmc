# Feature set v4: market value units normalised (adopted)

Date: 2026-11-30 · Code: `src/vcmc/data/repair.py → normalize_market_value` (switch: `config.yaml → us.normalize_market_value`) · Numbers: `reports/v4a_mv_oot.json`, `reports/v4b_mv_repair_oot.json`, v2 baseline in `reports/week2_oot.json` history

## Diagnosis

`log10(market_value / total_assets)` is **tri-modal**, with modes about three decades apart:

| Mode | What it means | Rows (approx.) |
|---|---|---|
| around −3 | market value recorded in **millions** while other items are in thousands | ~45,000 |
| around 0 | consistent units (market value 0.3–3× assets) | ~25,000 |
| around +3 | total assets 1000× too small (the thousands-separator error, see v3) | ~3,000 |

About 17% of year-over-year market-value changes are jumps of about 1000×. The share is stable across years (54–63%), so it is not a time effect. The model's three strongest features (market equity / liabilities, log market value, market-value growth) were partly encoding unit noise.

## Normalisation (no labels, no other years)

For each row, the reference scale is the median of the **trusted** (integer-valued) size items in the **same statement**. Among the scales {1, 1000, 1/1000}, the one chosen puts log10(MV·s / reference) inside the plausible window [−2, 1.5] and closest to 0. Rows without a trusted reference are left unchanged.

Result:
- **77% of rows are multiplied by 1000**, 2% divided by 1000, 21% unchanged.
- Tested: a later year never changes an earlier row's result.

The window and centre were set from the label-free distribution of the ratio, not tuned on any metric.

## Decision rule (stated before results)

Two variants were run:
- **v4a:** market value normalisation only.
- **v4b:** v4a + the v3 thousands-separator repair.

A variant passes if the chosen model's (GBM-monotone) val AUC is ≥ v2 − 0.005 **and** every feature's PSI is < 0.25. If both pass, take v4b (cleanest data). If neither passes, keep v2.

## Results (train 1999–2011, val 2012–2014, out-of-time test 2015–2018)

| | v2 (previous) | **v4a (adopted)** | v4b |
|---|---|---|---|
| Val AUC, GBM-monotone | 0.904 | **0.907** ✅ | 0.873 ❌ |
| Max feature PSI | 0.101 | **0.075** ✅ | 0.099 |
| Test AUC, GBM-monotone + Platt | 0.872 | **0.886** | 0.873 |
| Test calibration slope | 0.97 | 1.05 | 1.02 |
| Test Brier | 0.00905 | **0.00898** | 0.00909 |
| Test AUC, logistic regression | 0.789 | **0.865** | 0.854 |
| Grouped CV on train, GBM-monotone | 0.828 | 0.833 | 0.849 |

- **v4a passes and is adopted.** v4b fails the val rule, as v3 did; the thousands-separator repair keeps hurting the tree model on validation.
- **Logistic regression gains +0.076 out-of-time AUC.** That is the clearest sign the ratios now mean what they say.

## Deviation recorded

Under v4a the pre-set complexity ladder would pick the **unconstrained** GBM: its val AUC of 0.919 beats GBM-monotone's 0.907 by 0.012, just over the 0.01 margin.

**Production stays on GBM-monotone.** The monotone constraints exist because the unconstrained model learned economically wrong signs (§17.1.3, feature set v2), and a 0.012 margin is at the edge of the rule. This choice is made openly, with this reason, and is not supported by a test-set comparison.

## What remains

- The thousands-separator errors in other items (40% of rows) are still unrepaired in production. Repairing them hurt validation in both v3 and v4b.
- Normalisation is a heuristic without ground truth. Rows whose true market value is far outside 0.01–30× assets can be mis-scaled.
