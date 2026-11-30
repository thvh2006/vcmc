# Model card — Tier-1 Financial PD, v2 (`tier1_fin_us_gbm_monotone_platt_v4`)

> **Demo / portfolio model. Not for real lending decisions.** It predicts a *bankruptcy proxy* for US listed companies.
> It is not a Basel PD and says nothing direct about Vietnamese borrowers.

Model-risk pillar: **Development** (SR 11-7 style). Validation details: `docs/week2_tier1_oot.md`. Monitoring plan: week 6.

| | |
|---|---|
| Model ID | `tier1_fin_us_gbm_monotone_platt_v4` (artifact `artifacts/…_v4`, registry `models/registry.json`; supersedes `…_v2`) |
| Card version / date | v2 · 2026-11-30 (feature set v4: market value units normalised, see `docs/v4_market_value.md`) |
| Feature set | `feature_set_us_v4-054d44f988ad`. Loading fails if the code's feature set differs |
| Data | US public companies 1999–2018 (Lombardo et al. 2022, CC BY 4.0), SHA-256 `d64ed85a…` |
| Algorithm | scikit-learn `HistGradientBoostingClassifier` (depth 3, lr 0.05, ≤ 400 iterations, early stopping), 10 monotone constraints, then Platt calibration, then an optional SIC-division log-odds shift (fitted on val; applied when the case carries `sic_division`) |
| Role in the system | Tier-1 **signal**. It feeds Tier 2 as `logit(PD_fin)` and the strict "financially weak → refer" rule. It never declines a facility on its own |

## 1. Intended use and out-of-scope use

- **Intended:** demonstrate a verifiable credit pipeline. It supplies the financial PD, reason codes and facts for the memo ledger, and is used in a portfolio demo and in tests.
- **Out of scope:** any real credit decision; non-US or unlisted firms (the model uses market value); banks, insurers and other financial firms (not removed from the data, ratio meanings differ); horizons other than one fiscal year.

## 2. Target definition

| Item | Definition |
|---|---|
| Target | `bankrupt_next_fy`: 1 if this is the **last observed fiscal year** of a company that filed Chapter 7 or 11, else 0 |
| Name in UI | "PD (bankruptcy proxy)" |
| Why derived | The raw `status_label` is company-level: every year of an eventually-failed firm is marked failed (5,220 rows for 609 firms). Using it would leak the future into old rows |
| Assumption | The last row of a failed firm is the year before its filing. If years are missing at the end of a series, the true horizon is longer |
| Not captured | Defaults without bankruptcy (missed payments, restructurings), private firms, delisting for other reasons (labelled 0) |
| Base rate | 0.77% overall; train 0.72%, val 0.83%, test 0.97% |

## 3. Population and data

- 78,682 firm-years, 8,971 anonymized companies, NYSE/NASDAQ, fiscal years 1999–2018.
- Split by time: **train 1999–2011** (55,927 rows / 403 bads), **val 2012–2014** (10,473 / 87; calibration and selection), **test 2015–2018** (12,282 / 119; out-of-time).
- 18 raw accounting items, mapped to names by value matching (`data/README.md`). Net sales is identical to revenue and was dropped.

## 4. Features (29, `src/vcmc/data/feature_catalog_us.yaml`)

| Concept group | Features |
|---|---|
| Size | log total assets\*, log revenue\*, log market value\* |
| Structure / leverage | liabilities/assets\*, LT debt/assets, current/total liabilities, market equity/liabilities\*, retained earnings/assets\*, negative book equity |
| Liquidity | current ratio, quick ratio, working capital/assets\* |
| Profitability | ROA\*, EBIT/assets\*, ROE, gross / EBITDA / net margin, opex/revenue |
| Coverage | EBITDA/liabilities |
| Efficiency | asset turnover, inventory/revenue, receivables/revenue, D&A/assets |
| Growth (fy−1 only) | revenue, assets and market-value growth, ΔROA, Δ(liabilities/assets)\* |

\* = monotone constraint in the expected economic direction.

- **Point-in-time:** same or earlier fiscal year, same company. Lags only when the prior row is exactly fy−1. Tested with a future-row canary.
- **Excluded:** `years_of_history` and `has_prev_fy` (they would learn the labelling rule), and the hindsight status flag.
- **Not available:** interest expense, so no interest coverage or cost of debt; no cash-flow items.
- **Preprocessing:** market value rescaled per row to USD thousand against the same statement's size items (v4; about 77% of source rows were in millions); inf → NaN; no imputation for the GBM (it splits on NaN natively).

## 5. Performance (OOT test 2015–2018, stratified bootstrap 95% CI)

| Metric | Value |
|---|---|
| AUC | **0.886 [0.852, 0.915]** (Gini 0.772); with sector calibration 0.895 |
| Benchmark: logistic regression | 0.865 [0.829, 0.900] |
| Brier | 0.00898 [0.00874, 0.00922] |
| ECE (deciles) | 0.22% |
| Calibration slope / intercept | 1.05 / 0.25 |
| Mean PD vs observed default rate | 0.91% vs 0.97% |
| Max feature PSI train → test | 0.075 (log market value) |
| In-time grouped CV AUC (train) | 0.833 ± 0.018 |

**Acceptance criteria (§18.9, set before results).** Three of four pass:
- beats LR by ≥ 0.01 AUC ✅ (+0.021; the gap narrowed because clean market values help LR most)
- calibration slope in 0.8–1.2 ✅
- PSI < 0.25 for every feature ✅
- |CV − OOT gap| ≤ 0.05 ❌ narrowly (0.053, OOT higher; was 0.044 on v2). OOT above in-time is the safe direction, but the reason is still unconfirmed.

**Model choice deviation:** on v4 the selection ladder picks the unconstrained GBM (val 0.919 vs 0.907; OOT 0.903). Production keeps GBM-monotone for economic-sign consistency. Recorded in `docs/v4_market_value.md`.

The test set holds only 119 bads, so differences below about 0.03 AUC are not meaningful.

## 6. Calibration

Platt (logistic on the logit score), fit on 2012–2014: a = 0.765, b = 1.119. It was compared with isotonic, prior-shift and scaled-PD (a negative control); see the validation report. Prior-shift to a portfolio's own default rate is supported in code (`Calibrator("prior_shift", ...)`), but the target rate is an assumption in `config.yaml`, not an estimate.

## 7. Explainability

- TreeSHAP contributions add up exactly to the model log-odds. Calibrated contributions = b × SHAP.
- **Reason codes are reported by concept group,** with the group's leading ratio as detail. Single-ratio drivers agree across refits 45% of the time (34% on v2; many ratios are near-substitutes); concept groups agree 62% of the time.
- Top global drivers: log market value, market equity/liabilities, net margin, inventory/revenue, quick ratio, market-value growth. No learned sign conflicts with the catalog.
- SHAP explains the model, not causation.

## 8. Known limitations and open issues

0. **Data quality:** market value units are normalised since v4. About 40% of firm-years still break an accounting identity (thousands separators read as decimals; flagged, not repaired, because the repair lowered val AUC in v3 and v4b). The ratios remain noisy.

1. **Label proxy.** Bankruptcy filing, not credit default. The horizon is uncertain where series end early.
2. **Population.** US listed firms, so market-value features dominate. The model cannot be applied to unlisted SMEs without retraining on different features.
3. **Small number of bads** (403 / 87 / 119). CIs are wide, and the val-based method choices rest on small differences.
4. **Remaining weak sign conflict:** ΔROA learned a slight positive direction (Spearman +0.06, expected negative). It is not constrained; to be watched.
5. **Test set used several times** (feature sets v1, v2, v3, v4a, v4b). Each adoption was decided on val under a pre-set rule, but the test is no longer untouched; treat test AUC as mildly optimistic.
6. **OOT AUC is above in-time CV by 0.053** (reason unconfirmed; Mining does not explain it, see validation report §2.1).
7. **Industry adjustment is a level shift only** (SIC division, fitted on 2012–14); financial-sector firms are included.
8. **Backend:** scikit-learn HGB instead of XGBoost (`libomp` is unavailable in the build environment). It plays the same role.

## 9. Ethical and use considerations

- No personal data. Companies are anonymized in the source.
- The output is a decision-support signal shown with its drivers. Decisions and overrides belong to a human, and overrides are logged (week 3).

## 10. Reproduce

```bash
make data && make oot                     # validation numbers -> reports/week2_oot.json
.venv/bin/python -m eval.explain_eval     # artifact + SHAP -> artifacts/, reports/week2_explain.json
```

Seeds are fixed in `config.yaml`; library versions are pinned in `requirements.txt`.
