# Monitoring plan (model-risk pillar 3: governance and ongoing monitoring)

Simulation evidence: `reports/monitoring.json`, `reports/figures/monitoring.png` (`make monitor`).

## What is monitored, and when

| Metric | Frequency | Watch | Alert | Owner action on alert |
|---|---|---|---|---|
| Score PSI (financial PD) vs development sample | quarterly | > 0.10 | > 0.25 | root-cause analysis; recalibrate or redevelop |
| Feature PSI, every model input | quarterly | > 0.10 | > 0.25 | investigate data pipeline and population change |
| **Mean PD vs development mean** | quarterly | ±15% relative | ±30% relative | check portfolio mix; recalibrate if the cause is not mix |
| Calibration-in-the-large: mean PD vs observed default rate (once labels mature) | yearly | observed outside the 95% binomial interval | 2 consecutive years outside | recalibrate (Platt refit on the latest window) |
| Discrimination: AUC on matured labels | yearly | drop > 0.03 | drop > 0.05 | challenger / redevelopment |
| Band mix (approve / refer / decline shares) | monthly | share moves > 10 pp | > 20 pp | review thresholds and portfolio |
| Override rate, and loosening overrides | monthly / quarterly | > 5% loosening | > 10% loosening | review overrides by reason code (sample policy Art. 6 cl. 4) |
| Verifier first-pass rate and fallback rate (LLM mode) | weekly | fallback > 10% | > 25% | prompt / model review; template-only mode until fixed |
| Audit-chain verification | daily | — | any failure | freeze releases; incident |

Model recalibration is due at least yearly (sample policy Art. 8 cl. 3).

## Simulation results (REAL data replayed as monitoring periods)

- **Score PSI, 2012–2018:** 0.002–0.018 in every year (stable). Numbers are for feature set v4.
- **Largest feature drift:** market-value growth, **PSI 0.27 in 2013: over the 0.25 action level** (0.23 on v2). 2013 was a strong equity rally, so the shift is most likely genuine market movement, not a data fault, and the score PSI (0.018) and calibration (0.73% predicted vs 0.80% observed) held. Under this plan it still requires a documented investigation; this paragraph is that record. Other years: 0.08–0.15.
- **Calibration:** mean PD tracks the observed bankruptcy rate within 0.2 pp in 2012–2017. **2018 is the exception:** observed 1.32% vs mean PD 0.87%. Under this plan that is a watch item and a candidate for recalibration once 2019 labels arrive.

## Stress testing and overlays (v6)

- **Quarterly stress test** (`make stress`): mild downturn, severe recession, commodity crash, applied to the latest portfolio. On fiscal 2018 the mean PD rises ×1.3 / ×2.1 / ×1.2, and Mining PD rises to 4.3% under the commodity crash ([v6_macro_and_stress.md](v6_macro_and_stress.md)).
- **Why an overlay is needed:** a rolling backtest shows recalibration lags the cycle by about two years, because labels arrive that late (2009: predicted 1.62%, observed 0.61%; 2004–07: under-predicted).
- **Overlay rule:** when the mean-PD trigger or a market-value feature-PSI trigger fires, risk management may add a temporary, documented sector-level PD add-on sized from the matching stress scenario. It is removed once recalibration on new labels catches up. Every overlay is logged with its reason, owner and expiry.

## Injected drift: what the simulation taught us

A leverage shock to half of the 2015–2018 firms (liabilities/assets +0.15, market equity/liabilities ×0.5, ROA −5 pp) raised the mean PD from 0.91% to 1.06% (+16%). The results:
- **score PSI only moved from 0.004 to 0.023, so the score alert did not fire;**
- the feature PSI on liabilities/assets (0.17) and ROA (0.16) did reach "watch".

**Conclusion:** score PSI alone is too blunt for this model. The mean-PD-shift and feature-PSI triggers above were added because of this result; without them, a material deterioration would pass silently.
