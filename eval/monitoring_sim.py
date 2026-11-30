"""Monitoring simulation (plan §11, §16 #14). There is no live data, so we (a) replay the real post-training years
as if they were monitoring periods and (b) inject a known drift to prove the alerts fire.

PSI bands: < 0.10 stable, 0.10-0.25 watch, > 0.25 alert (same for score and features).
Calibration-in-the-large per year: mean PD vs observed bankruptcy rate, with a binomial 95% interval.
Run: python -m eval.monitoring_sim
"""
from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eval.model_eval_us import load_frames  # noqa: E402
from vcmc.config import ROOT, load_config  # noqa: E402
from vcmc.data import us  # noqa: E402
from vcmc.data.us_features import FEATURES_US  # noqa: E402
from vcmc.eval.metrics import psi  # noqa: E402
from vcmc.tools.core import load_bundle  # noqa: E402

warnings.filterwarnings("ignore")


def status(v: float) -> str:
    return "alert" if v > 0.25 else "watch" if v > 0.10 else "stable"


def main():
    cfg = load_config()
    df, s = load_frames(cfg)
    fin = load_bundle().fin
    tr = s["train"]
    base_score = fin.predict_pd(tr)
    years = sorted(df[us.TIME][df[us.TIME] > cfg["us"]["oot"]["train"][1]].unique())
    real = []
    for y in years:
        d = df[df[us.TIME] == y]
        p = fin.predict_pd(d)
        n, k = len(d), int(d[us.TARGET].sum())
        se = np.sqrt(max(k, 1) / n * (1 - k / n) / n)
        fpsi = {f: psi(tr[f], d[f]) for f in FEATURES_US}
        top = max(fpsi, key=fpsi.get)
        real.append({"year": int(y), "n": n, "psi_score": psi(base_score, p), "status": status(psi(base_score, p)),
                     "max_feature_psi": fpsi[top], "max_feature": top, "mean_pd": float(p.mean()),
                     "observed_rate": k / n, "observed_ci": [max(0, k / n - 1.96 * se), k / n + 1.96 * se]})
    # injected drift on the 2015-2018 test cohort: a leverage shock to half of the firms
    te = s["test"].copy()
    rng = np.random.default_rng(0)
    hit = rng.random(len(te)) < 0.5
    shocked = te.copy()
    shocked.loc[hit, "liab_to_assets"] += 0.15
    shocked.loc[hit, "mv_equity_to_liab"] *= 0.5
    shocked.loc[hit, "roa"] -= 0.05
    p0, p1 = fin.predict_pd(te), fin.predict_pd(shocked)
    injected = {"description": "50% of firms: liabilities/assets +0.15, market equity/liabilities x0.5, ROA -5pp",
                "psi_score_before": psi(base_score, p0), "psi_score_after": psi(base_score, p1),
                "status_after": status(psi(base_score, p1)),
                "feature_psi_after": {f: psi(tr[f], shocked[f]) for f in ("liab_to_assets", "mv_equity_to_liab",
                                                                         "roa")},
                "mean_pd_before": float(p0.mean()), "mean_pd_after": float(p1.mean())}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar([r["year"] for r in real], [r["psi_score"] for r in real], color="#457b9d")
    ax[0].axhline(0.10, ls="--", c="#e9c46a", label="watch 0.10")
    ax[0].axhline(0.25, ls="--", c="#e76f51", label="alert 0.25")
    ax[0].bar([2019.5], [injected["psi_score_after"]], color="#e76f51", label="injected drift")
    ax[0].set(title="Score PSI vs train (real years + injected drift)", ylabel="PSI")
    ax[0].legend(fontsize=8)
    yrs = [r["year"] for r in real]
    ax[1].plot(yrs, [100 * r["mean_pd"] for r in real], "o-", label="mean predicted PD")
    ax[1].errorbar(yrs, [100 * r["observed_rate"] for r in real],
                   yerr=[[100 * (r["observed_rate"] - r["observed_ci"][0]) for r in real],
                         [100 * (r["observed_ci"][1] - r["observed_rate"]) for r in real]], fmt="s", label="observed")
    ax[1].set(title="Calibration-in-the-large by year (REAL)", ylabel="%")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    (ROOT / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "reports" / "figures" / "monitoring.png", dpi=130)
    out = {"psi_bands": {"stable": "<0.10", "watch": "0.10-0.25", "alert": ">0.25"}, "real_years": real,
           "injected_drift": injected, "figure": "reports/figures/monitoring.png"}
    (ROOT / "reports" / "monitoring.json").write_text(json.dumps(out, indent=2, default=float))
    for r in real:
        print(r["year"], round(r["psi_score"], 3), r["status"], r["max_feature"], round(r["max_feature_psi"], 3),
              f"PD {r['mean_pd']:.4f} obs {r['observed_rate']:.4f}")
    print("injected:", {k: v for k, v in injected.items() if k != "description"})


if __name__ == "__main__":
    main()
