# v6: macro variables, a rolling backtest through 2008, and stress tests

Date: 2026-11-30 · Code: `eval/macro_backtest.py`, `eval/stress_test.py` · Numbers: `reports/macro_backtest.json`, `reports/stress_test.json`

## Problem

The model's calibration breaks in a market shock. In 2015–16 Mining was predicted at 1.6% against 5.0% observed. The model sees only firm ratios, never the economy around them, and its calibration years (2012–14) were calm.

## Part 1: macro variables (decision experiment)

**Data.**
- **WTI crude oil, monthly** (US EIA, via the `datasets/oil-prices` GitHub mirror; SHA-256 in `config.yaml`), averaged per calendar year.
- FRED was the first choice (oil, plus the Baa–Treasury credit spread), but it refuses scripted downloads. The credit spread was therefore replaced, before any result was seen, by **market-stress gauges built from the panel itself**: the median market-value change across firms in the same fiscal year.
  - These are point-in-time: they use only year-t statements, which are all filed shortly after year end.

**Candidate features:**

| Name | Definition | Monotone sign |
|---|---|---|
| `market_mv_growth` | median `mv_growth` over all firms in fiscal year t | − (a market fall raises risk) |
| `sector_mv_growth` | median `mv_growth` over firms in the same SIC division and year t (falls back to the market median when the cell has < 30 firms) | − |
| `oil_shock_mining` | Δlog average oil price, year t vs t−1, for Mining (SIC division B) rows; 0 otherwise | − (an oil fall raises Mining risk) |

Most US fiscal years end in December, so this is close to point-in-time. Firms with earlier year-ends see up to a few months of future macro data; this is disclosed as a small look-ahead.

**Variants:**
- `base` (production features);
- `+market` (`market_mv_growth`);
- `+sector` (`sector_mv_growth`);
- `+oil` (`oil_shock_mining`);
- `+market+oil`.

**Why not the usual validation split:** 2012–14 contains no shock, so it cannot show whether macro features help in one. Instead, a **rolling-origin backtest that uses only 1999–2014** (train + val years; the 2015–18 test is not used for the decision):
- For each scoring year T = 2004…2014:
  - fit GBM-monotone on fiscal years ≤ T − 4;
  - fit Platt on years T − 3 and T − 2;
  - score year T.
- This respects label timing. The label of year t (bankruptcy in t + 1) is only known after t + 1, so when year T is scored the latest usable labels are from T − 2.
- The window covers the 2008–09 crisis.

**Adoption rule (fixed now):** pick the variant with the lowest pooled log-loss over the 11 scored years. Adopt it over `base` only if all three hold:
1. pooled log-loss improves by ≥ 1%;
2. log-loss is better in at least 7 of the 11 years;
3. pooled AUC does not drop by more than 0.005.

If adopted, the production model is retrained with it, and the 2015–18 test is scored once and reported, including Mining 2015–16.

## Part 2: stress test (measurement, no decision)

Shocks are applied to the **latest portfolio** (fiscal 2018 firms) through the model's own inputs. The production model then re-scores it.

| Scenario | Shock |
|---|---|
| Mild downturn | revenue −10%; EBIT, EBITDA and net income fall by 30% of the revenue lost; market value −20% |
| Severe recession | revenue −25%; profits fall by 30% of the revenue lost; market value −45%; liabilities +10% |
| Commodity crash | Mining firms only: revenue −40%, market value −60%, net income −15% of assets |

The report gives:
- mean PD before and after each shock;
- the share of firms above the financial-weak threshold;
- the change in the band mix (REAL data, financial PD only).

If a macro variant is adopted, its inputs are shocked too: market and sector market-value growth −20% (mild) / −40% (severe), oil −50% (commodity crash).

## Results

### Part 1: macro features are **not adopted**

Rolling backtest: 11 scored years (2004–2014), 41,901 firm-years, 424 bankruptcies. 2015–2018 was not used.

| Variant | Pooled log-loss | Change | Years better (of 11) | Pooled AUC | Passes |
|---|---|---|---|---|---|
| base | 0.05120 | — | — | 0.767 | — |
| +market | 0.05115 | −0.10% | 5 | 0.768 | ❌ |
| +sector | 0.05123 | +0.05% | 3 | 0.766 | ❌ |
| +oil | 0.05120 | 0.00% | 0 | 0.767 | ❌ |
| +market+oil | 0.05115 | −0.10% | 5 | 0.768 | ❌ |

- The best variant improves log-loss by 0.1%, against a required 1%, and wins only 5 of 11 years. Production is unchanged.
- **`oil_shock_mining` was never used by the model.** It reaches the model with its monotone constraint (checked), but no tree split on it, so predictions are identical to base. Only 5% of rows are Mining, and before 2015 an oil fall followed by Mining bankruptcies happened essentially once (2009). That is too little to learn from.
- The market gauges change the mean PD by at most 0.02 pp in any year.

**What the backtest does show: recalibration lags the cycle by about two years.**

| Fiscal year | 2004 | 2005 | 2006 | 2007 | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mean PD (%) | 0.27 | 0.48 | 0.82 | 1.04 | 1.57 | 1.62 | 1.13 | 0.82 | 0.89 | 0.75 | 0.67 |
| Observed (%) | 1.06 | 0.95 | 1.24 | 1.47 | 1.50 | **0.61** | 0.97 | 0.71 | 0.75 | 0.80 | 0.94 |

- The model is refitted and recalibrated every year here, yet it under-predicts while risk rises (2004–07) and over-predicts once it falls (2009: 1.62% vs 0.61%).
- The cause is structural: a one-year bankruptcy label is only known about two years after the statements. Every recalibration is therefore fitted on the previous regime.
- More frequent recalibration cannot remove this lag, and macro features did not either. A forward-looking adjustment (below) is the practical answer.

Caveat: the dataset's bankruptcy rate rises steadily from 1999 (0.06%) to 2008 (1.5%). That is partly how the panel was built (firms enter and exit over time), so early years are not comparable.

### Part 2: stress test on the fiscal-2018 portfolio (REAL financials, production model)

| Scenario | Mean PD | vs baseline | Financially weak share | Approve / refer / decline (financial PD only) | Mining mean PD | Mining decline |
|---|---|---|---|---|---|---|
| Baseline | 0.84% | — | 23% | 85% / 14% / 1.1% | 1.87% | 5.0% |
| Mild downturn | 1.11% | ×1.3 | 31% | 80% / 19% / 1.6% | 2.38% | 6.4% |
| Severe recession | 1.73% | ×2.1 | 47% | 68% / 29% / 3.0% | 3.69% | 9.9% |
| Commodity crash (Mining only) | 0.97% | ×1.2 | 25% | 83% / 16% / 1.3% | 4.28% | 8.5% |

(Observed bankruptcy rate of these firms in the following year: 1.32%.)

- The model reacts in the right direction and roughly in proportion. A severe recession doubles the mean PD; a commodity crash takes Mining PD from 1.9% to 4.3%, close to the 5.0% Mining rate actually seen in 2015–16.
- It reacts only **once the shock appears in the statements**. It cannot anticipate a shock, and the monitoring and backtest results show calibration catches up about two years late.

## Conclusions

1. **Macro features: not adopted.** The pre-registered rule failed (0.1% gain vs 1% needed); this dataset has too few independent shocks to learn macro effects.
2. **The real weakness is timing, not missing variables.** Recalibration lags about two years by construction.
3. **Recommended practice** (documented in the monitoring plan, not automated):
   - run the stress scenarios every quarter;
   - when the monitoring triggers fire (mean-PD shift, or feature PSI on market-value features), apply a **management overlay**: a temporary, documented, sector-level PD add-on sized from the matching stress scenario, until labelled data catch up.
4. Everything here concerns US listed firms. A Vietnamese bank would need its own macro series (GDP, policy rate, VN-Index, sector indices) and its own shock history.
