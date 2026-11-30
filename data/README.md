# Data

Raw files are **not committed**. `make data` (or `python -m vcmc.data.polish`) downloads them and checks SHA-256 hashes listed in `config.yaml`.

## UCI Polish Companies Bankruptcy (used in week 1)

- Source: https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data · DOI 10.24432/C5F600
- License: **CC BY 4.0**. Attribution: Tomczak, S. (2016). *Polish Companies Bankruptcy*. UCI Machine Learning Repository.
- Content: 64 financial ratios (X1–X64) per financial statement; label = bankruptcy status at the end of the forecasting period.
- Sampling: bankrupt firms were observed 2000–2012, firms still operating 2007–2013 (UCI description).

| File | Ratios from | Label horizon | Rows | Bankrupt | Bad rate | SHA-256 (prefix) |
|---|---|---|---|---|---|---|
| 1year.arff | year 1 | 5 years | 7,027 | 271 | 3.86% | 978ce71a |
| 2year.arff | year 2 | 4 years | 10,173 | 400 | 3.93% | ec674600 |
| 3year.arff | year 3 | 3 years | 10,503 | 495 | 4.71% | 662617d2 |
| 4year.arff | year 4 | 2 years | 9,792 | 515 | 5.26% | ae11434f |
| **5year.arff** | year 5 | **1 year** | 5,910 | 410 | 6.94% | cb3f6f25 |

**Primary file is `5year.arff`**: it is the 1-year horizon (the closest match to a 12-month PD).
Note the file names are counter-intuitive: `1year.arff` is the *5-year* horizon.

Known limitations, checked in week 1:
- No calendar year and no company ID → **no out-of-time validation is possible**; we use group-aware repeated stratified CV.
- 60 rows in the primary file are exact duplicates of another row's features. They are kept, and always placed in the same fold (`dup_group`).
- No exact feature-row overlap between horizon files, but the same company may still appear in several files under different years; files are never pooled.
- Ratios only: absolute revenue and cash-flow items are not available (see `src/vcmc/data/feature_catalog.yaml`).

## US public companies bankruptcy (primary from week 2)

- Source: https://github.com/sowide/bankruptcy_dataset · Lombardo et al. (2022), *Future Internet* 14(8):244
- License: repository LICENSE file is **CC BY 4.0** (checked 2026-11-29). Attribution: Lombardo, G., Pellegrino, M., Adosoglou, G., Cagnoni, S., Pardalos, P. M., Poggi, A. (2022).
- File: `american_bankruptcy_dataset.csv`, SHA-256 `d64ed85a…` (full hash in `config.yaml`).
- 78,682 firm-years, **8,971** anonymized companies (README says 8,262), fiscal years 1999–2018, no missing values.

**Column mapping.** The CSV calls the 18 items X1–X18. We matched each one by value to the named columns in the repo's
`dataset_paper/financial_train.csv` (overlap 24–90% with the right name, much lower with every other name):

| X | name | X | name | X | name |
|---|---|---|---|---|---|
| X1 | current_assets | X7 | ebitda | X13 | receivables |
| X2 | total_assets | X8 | gross_profit | X14 | revenue |
| X3 | cogs | X9 | inventory | X15 | market_value |
| X4 | lt_debt | X10 | current_liabilities | X16 | total_liabilities |
| X5 | dep_amort | X11 | net_income | X17 | net_sales (= X14 in every row, dropped) |
| X6 | ebit | X12 | retained_earnings | X18 | operating_expenses |

**Market value units.** In 56% of rows, market value / total assets is below 0.005, and 86% of market values carry decimals. This looks like millions mixed with thousands. Since feature set v4 it is normalised per row at load time (`repair.normalize_market_value`); see docs/v4_market_value.md.

**Label problem and fix.** `status_label` is constant per company: **all 5,220 rows** of the 609 companies that ever
failed say "failed", some up to 19 years before the filing. The README describes a one-year-ahead label instead. We
derive `bankrupt_next_fy` = 1 on the **last observed fiscal year of a failed company** (609 positives, 0.77%).
Assumption: that last row is the year before the filing. Where years are missing at the end of a series, the real
horizon is longer. The raw flag is renamed `_ever_failed_hindsight` and never used as a feature.

**Data quality.** About 40.5% of firm-years break at least one accounting identity, for example:
- total liabilities < current liabilities (12.9%),
- current assets > total assets (14.8%),
- receivables > current assets (13.8%).

Most of it looks like shifted decimal points in single cells (e.g. 740,998 → 701.85 for the same item a year later). Rows are flagged (`_acct_violation`, never a model feature) but not repaired. The bankruptcy rate is similar with and without a violation (0.84% vs 0.73%), and the rate is stable across splits (41% / 40% / 38%). Demo cases are drawn from clean rows only.

| Split | Fiscal years | Rows | Bankrupt | Rate |
|---|---|---|---|---|
| train | 1999–2011 | 55,927 | 403 | 0.72% |
| val | 2012–2014 | 10,473 | 87 | 0.83% |
| test (OOT) | 2015–2018 | 12,282 | 119 | 0.97% |
