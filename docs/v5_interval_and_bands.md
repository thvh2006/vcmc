# v5: calibrated PD interval and re-tuned decision bands (SYNTHETIC)

Date: 2026-11-30 · Code: `eval/decision_tuning.py` · Numbers: `reports/decision_tuning.json`

## Problems addressed

1. **The 80% facility-PD interval covers the true PD only 44% of the time.** The 30 bootstrap refits measure estimation noise, not what the model cannot see (the latent quality `z` in the simulator).
2. **The model under-declines** (3% vs 10% under the true PD; 4.4% of true declines approved), **and it refers about 61% of cases**.
   - These are linked. DECLINE needs the *lower* end of the interval at or above PD\*. Simply widening the interval would push the lower end down, so the model would decline even less.
   - The interval and the band thresholds must therefore be tuned together.

## Protocol (written before any result was seen)

**Data.**
- **Calibration set:** an *independent* simulator draw (seed 1007, 40,000 firms), cohort year 2021 only, i.e. the last training year, as a bank would use its most recent data.
- **Test set:** the usual test cohorts (2022–2023, simulator seed 7). It is scored **once**, for the chosen rule.
- The production models are not refitted.

**Step 1: interval scale.**
- The interval keeps its shape: point logit ± c × (ensemble spread around its median).
- c is the smallest value giving ≥ 80% coverage of the true PD on the calibration set (bisection).

**Step 2: band rule.**
- APPROVE if PD_high < a · PD\*.
- DECLINE if PD_low ≥ d · PD\* (decline is checked first).
- REFER otherwise.
- Grid: a ∈ {0.20, 0.25, …, 1.00}, d ∈ {0.30, 0.35, …, 1.50}.
- The current rule is a = 0.5, d = 1.0, c = 1.

**Objective.** Expected profit per unit of exposure, using the true PD (known only in simulation). With π = (1 − PD_true)·m − PD_true·LGD:

| Decision | Value |
|---|---|
| Approve | π |
| Decline | 0 |
| Refer | reviewer accuracy ρ: π · ρ if π > 0, π · (1 − ρ) if π < 0; minus review cost r |

**Assumptions** (illustrative, like m and LGD):
- ρ = 0.8, r = 0.002 (0.2% of exposure per reviewed case);
- workload cap: refer share ≤ 35%.

**Constraints.** These must hold on the calibration set:
- refer share ≤ 35%;
- severe errors (true decline → model approve) as a share of true declines ≤ the current rule's share on the same set.

**Adoption rule.** Adopt the best (c, a, d) if its calibration profit beats the current rule's and both constraints hold. Otherwise keep the current rule and report why.

**Sensitivity.** The optimisation is re-run for ρ ∈ {0.7, 0.9} and r ∈ {0.001, 0.004} on the calibration set only. It shows how much the choice depends on the assumptions.

**Scope.**
- Only the SYNTHETIC facility interval can be checked against a true PD.
- The REAL financial-PD interval has no ground truth. It stays an estimation-noise interval and is labelled as such.

## Results

Run once (`reports/decision_tuning.json`); calibration set 7,972 cases, test 8,101.

### Step 1: the interval can be made honest

| | Coverage of the true PD, calibration | Coverage, test |
|---|---|---|
| Current interval (c = 1) | 41% | 44% |
| **Scaled interval (c = 2.54)** | 80% (by construction) | **82%** |

The interval must be about 2.5× wider to mean what it says. The test coverage confirms the calibration carries over.

### Step 2: no thresholds satisfy the constraints. **Not adopted.**

- With c = 2.54, **no (a, d) on the grid** keeps refers ≤ 35% while approving no more true declines than the current rule does (5.0% on calibration).
- The sensitivity runs (ρ 0.7–0.9, r 0.1–0.4%) were infeasible too.
- Under the protocol, the current rule stays (c = 1, a = 0.5, d = 1.0). The new parameters exist in code (`decline_ratio`, `facility_interval_scale`) with defaults that change nothing.

**Widening without re-tuning is worse** (test):

| Test, 2022–23 | Approve | Refer | Decline | True declines approved | True declines declined | Profit / case |
|---|---|---|---|---|---|---|
| Current rule | 35% | 61% | 3.1% | 4.4% | 15% | 1.27% |
| Wider interval, old thresholds | 7% | **93%** | 0.2% | 0.4% | 2% | 1.09% |

### Why: a diagnostic on the calibration set only (post-hoc; used for no decision)

| Rule | Refer | Decline | True declines approved | Profit / case |
|---|---|---|---|---|
| Current (c = 1, a = 0.5, d = 1.0) | 61% | 2.7% | 5.0% | 1.35% |
| Most profitable, any thresholds (c = 1, a = 0.95, d = 0.75) | 30% | 5.2% | **22%** | 1.45% |
| Fewest severe errors with refer ≤ 45% (c = 1, a = 0.45, d = 0.30) | 45% | **24%** | 4.6% | 1.20% |
| Point-PD rule, decline at PD\* | 20% | 12% | 23% | 1.40% |
| Perfect knowledge (true PD) | 9% | 8.7% | 0% | 1.79% |

- The facility model's log-odds correlate only **0.55** with the true PD. The simulator hides part of each firm's quality (`gamma_latent`), and the observed non-financial features only partly reveal it.
- With that little information, every rule trades the same three quantities: **workload (refer), safety (true declines approved) and over-declining.**
  - A low refer share forces many risky approvals or many unnecessary declines.
  - Few risky approvals force a high refer share.
- **Thresholds cannot fix an information problem.** The under-declining and the 61% refer share are two faces of the same weak signal.

## Conclusions

1. The current interval understates uncertainty about 2.5×. This is now quantified. The memo and UI keep labelling it an *estimation-noise range*.
2. The decision rule is unchanged. Picking a point on the trade-off above is a **risk-appetite decision for the bank**, not a modelling one.
3. The real fix is **more information about the borrower**: real non-financial and behavioural data such as account flows, CIC history and payment behaviour. Real data cannot be produced in this project (limitations 1–2). In the simulator, the gap to the oracle row is that missing information.
4. All of this is SYNTHETIC. The numbers show the mechanics, not real-world performance.
