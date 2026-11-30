# SYNTHETIC simulator and two-tier validation

> **SYNTHETIC.** Every non-financial and facility variable, every coefficient and every label in this document is made up.
> None of these numbers is model performance on real borrowers. They show that the *pipeline* behaves correctly
> in a world where the true PD is known.

Code: `src/vcmc/simulator/world.py`, `src/vcmc/models/two_tier.py`, `eval/sim_eval.py` · Numbers: `reports/sim_validation.json` · Parameters: `config.yaml → simulator`

## 1. Why a simulator

There is no public data with non-financial or facility information next to default outcomes. If we invented features that "correlate with the label", the AUC would look good only because we built it in (plan §3.2). The simulator is used the other way around: **we know the true PD, so we can measure how far the pipeline's PD is from it**, and check that stacking and leakage controls work.

## 2. How the world is generated

One firm = one proposed facility. 20,000 firms, cohort years 2019–2023 (train ≤ 2021, test 2022–2023).

```
true_logit = alpha + 0.10·(year − 2019)                                  mild upward drift
           + 1.0 · fin_score                                             fixed linear score on REAL US ratios
           + 0.8 · z                                                     unobserved non-financial quality
           + legal form + industry + 0.6·min(tax enforcements,3) + 0.4·min(tax arrears,3) + 0.5·min(bad related parties,3)
           + product + purpose + collateral + 0.35·log(amount / existing debt) + 0.35·new-to-bank + 0·revolving
default ~ Bernoulli(sigmoid(true_logit)),  alpha solved so mean true PD = 3%
```

- **Financial inputs are real.** Rows are sampled from the US training panel (1999–2011), so ratios have realistic joint distributions. Only the *mapping* to risk (`fin_truth` weights on ROA, retained earnings, leverage, market equity / liabilities, size, current ratio) is assumed.
- **Non-financial features are noisy views of z.** These are firm age, audit opinion, employee count, tax enforcement / arrears / 12-month events, bad related parties, RM outlook and repayment-source scores (1–5, 5 = best), plus legal form and industry. No model can recover z exactly, so the **oracle AUC (scoring with the true PD) is below 1, at 0.890**. That is the ceiling.
- **Facility features:** product, purpose, collateral, log amount, log(amount / existing debt), revolving, new-to-bank, prior facilities. For new-to-bank firms there is no existing debt, so the ratio is missing, as it would be in real data.
- **Deliberate traps:** `revolving_flag` has **zero** true effect (a model should give it about 0). Tax and related-party counts have direct effects; these become the hard-stop signals in the week-3 decision layer.
- Ground-truth columns are prefixed `_truth_` and are never used as features (tested).

## 3. Pipeline under test

- **Tier 1 Financial:** GBM-monotone on the 29 US ratios (same spec as the real model).
- **Tier 1 Non-financial:** GBM with native categorical handling.
- **Tier 2 Facility:** logistic regression on `fin_logit`, `nonfin_logit` and facility features.
- **Stacking:** Tier 2 is trained on **5-fold out-of-fold** Tier-1 logits. At inference, the Tier-1 models are refit on all of train.

## 4. Results (test cohorts 2022–2023, ~8,000 firms, ~3.3% bad; mean ± sd over 5 simulator seeds; Tier-1 financial uses feature set v2; after the v4 rebuild these moved by ≤ 0.013 AUC, current values in validation_report §2.2)

| Model | AUC | Brier | Cal. slope | Logit RMSE vs true PD | Spearman vs true PD |
|---|---|---|---|---|---|
| Oracle (true PD) | 0.890 ± 0.009 | 0.0219 | 0.98 | 0 | 1 |
| Tier 1 financial only | 0.777 ± 0.013 | 0.0250 | 0.95 | 1.28 | 0.28 |
| Tier 1 non-financial only | 0.649 ± 0.020 | 0.0313 | 0.92 | 1.57 | 0.52 |
| Tier 1 both, no facility features | 0.849 ± 0.011 | 0.0239 | 0.99 | 1.00 | 0.61 |
| **Tier 2 (OOF stacking)** | **0.856 ± 0.011** | **0.0238** | **0.97** | **0.90** | **0.70** |
| Tier 2, in-sample stacking (LEAKY) | 0.859 ± 0.011 | 0.0240 | **0.79** | 1.11 | 0.72 |

**Q1: PD recovery.** Tier 2 gets within 0.034 AUC of the oracle, with a calibration slope of 0.97. Its PD error against the truth is the lowest of all candidates.

**Q2: Does Tier 2 add value?** Yes over each Tier-1 model alone. Facility features add only +0.006 AUC over the two Tier-1 logits combined, but they reduce the PD error against the truth by 10% (logit RMSE 1.00 → 0.90). AUC undersells facility information because the facility effects are small next to the firm effects. Real two-tier systems would see the same.

**Q3: Leakage test — a correction to the plan.** Plan §18.6 expected leaky stacking to show up as an abnormal AUC increase. **Test AUC did not move** (0.859 vs 0.856). The leak shows up elsewhere:
- **Train AUC** of Tier 2 is inflated: 0.931 with in-sample logits vs 0.867 with OOF logits.
- Tier 2 **over-trusts the Tier-1 logits**: the coefficient on `nonfin_logit` is 1.67 vs 1.12, and on `fin_logit` 1.29 vs 1.08.
- On test it is **overconfident**: calibration slope 0.79 vs 0.97, and the error against the truth is 23% worse.

→ The leakage check in the validation battery must use the **train-vs-test gap and the calibration slope**, not test AUC alone.

**Q4: Recovery of facility effects** (Tier-2 LR coefficients vs the true logit contrasts, baseline = first category alphabetically):

| Effect | True | Estimated (mean ± sd) |
|---|---|---|
| Collateral none vs cash | +1.20 | +0.93 ± 0.26 |
| Collateral real estate vs cash | +0.80 | +0.47 ± 0.16 |
| Collateral receivables vs cash | +0.95 | +0.63 ± 0.18 |
| Product term loan vs overdraft | +0.10 | −0.02 ± 0.16 |
| Product trade finance vs overdraft | −0.40 | −0.35 ± 0.29 |
| Product working capital vs overdraft | −0.10 | −0.08 ± 0.12 |
| Purpose other vs capex | +0.25 | +0.25 ± 0.19 |
| Purpose refinancing vs capex | +0.45 | +0.46 ± 0.34 |
| Purpose working capital vs capex | 0.00 | +0.04 ± 0.24 |
| **Revolving (true 0)**, standardized | 0.00 | −0.08 ± 0.12 |

- Signs and orderings are recovered, and purpose / product effects are within noise.
- Collateral effects are **attenuated by about 0.6–0.8×**. This is expected: logistic coefficients shrink when a strong risk factor (z) is only partly observed, and the L2 penalty adds to it. Reading Tier-2 coefficients as "true collateral effects" would understate them.
- The zero-effect feature gets about 0 weight, as it should.

## 5. Limitations

- One facility per firm, so customer-level and facility-level labels coincide. Real Tier 1 and Tier 2 use different labels and populations.
- The true model is logit-additive, which favors a logistic Tier 2. Interactions are not simulated.
- About 340 train bads per seed; sd across seeds is reported because single runs are noisy.
- Conclusions are about pipeline mechanics (stacking, leakage, calibration, recovery), not about real-world effect sizes.
