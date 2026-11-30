# Experiment: repairing the US data (feature set v3) — not adopted

Date: 2026-11-30 · Code: `src/vcmc/data/repair.py` (switch: `config.yaml → us.repair_thousands_separator`) · Numbers: `reports/v3_repair_oot.json` vs `reports/week2_oot.json`

## Diagnosis

About a quarter of the cells in each accounting column are **exactly 1000× too small and carry a fractional part**: a thousands separator read as a decimal point ("701,854" → 701.854). One company's total assets read 740,998 → 701.854 → 710,199. This explains the 40.5% of firm-years that break accounting identities.

## Repair (point-in-time safe)

The repair processes each company in fiscal-year order. For each cell with a fractional part, it chooses between *v* and *1000·v*, picking whichever is closer in log scale to:
1. the same item's **already-repaired previous-year** value, or, if there isn't one,
2. the scale of the trusted (integer-valued) size items in the **same statement**.

It never uses later years, which would leak future information.

| Check | Raw | Repaired |
|---|---|---|
| Firm-years breaking ≥ 1 accounting identity | 40.5% | **1.4%** |
| Year-over-year jumps of ~1000× (total assets) | 25.1% | 0.5% |
| Cells changed | — | 18.0% (89% of rows touched) |

## Decision rule (stated before results were seen)

Adopt v3 only if the validation AUC of the chosen model (GBM-monotone) does not drop by more than 0.005 compared with v2.

## Results

| Model | Grouped CV v2 → v3 | Val AUC v2 → v3 | Test AUC (Platt) v2 → v3 |
|---|---|---|---|
| Logistic regression | 0.771 → 0.813 | 0.825 → 0.847 | 0.789 → 0.825 |
| LR, balanced | 0.771 → 0.815 | 0.823 → 0.855 | 0.785 → 0.837 |
| GBM | 0.831 → 0.849 | 0.905 → 0.890 | 0.879 → 0.888 |
| **GBM-monotone (chosen)** | 0.828 → 0.844 | **0.904 → 0.874** | 0.872 → 0.869 |

- **Decision: v3 is not adopted.** The val AUC of the chosen model fell by 0.030, six times the allowed tolerance.
- v3 also fails one stability criterion: `log_market_value` PSI is 0.265 (> 0.25).
- **Production stays on feature set v2.** The artifact hashes are unchanged, so the app and API are unaffected.

## What it tells us

- **Clean data helps the simple model most:** LR gains +0.04 out-of-time AUC, and in-time CV improves for every model. The ratios are measurably more meaningful after repair.
- **The tree model lost validation AUC on clean data.** That fits the GBM having learned from the corruption itself. Corrupted rows have a slightly higher bankruptcy rate (0.84% vs 0.73%), so the corruption is weakly informative; that is a spurious, non-transferable signal. A bank's own clean data would not contain it.
- **We cannot confirm the repair is correct cell by cell.** There is no ground truth, and some genuinely fractional small items may have been scaled by mistake.

**Recommendation:** treat the v2 numbers as optimistic to the extent that they may draw on data errors. Before any real use, retrain on clean data from the actual source (e.g. original filings), not on a heuristic repair. If v3 is revisited, re-select the monotone constraints and re-check PSI on market-value features first.
