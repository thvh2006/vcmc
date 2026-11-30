"""Week 3: build the production bundle, decision thresholds, band reports and sensitivity charts.

  1. Real Tier-1 financial model (train 1999-2011, Platt on 2012-2014) + 30-member bootstrap ensemble.
  2. fin_weak_pd = PD_fin cut that maximizes KS on val (data-driven, like a KS cut-off).
  3. SYNTHETIC facility model: simulator world, real financial model frozen as input, OOF non-financial logits,
     Tier-2 LR; 30 bootstrap refits for a PD interval.
  4. Band reports: (a) SYNTHETIC test cohorts, with the band the TRUE PD implies (truth is known);
     (b) REAL out-of-time test (2015-2018) using financial PD only (illustrative: no facility data exists).
  5. Sensitivity of PD* and band mix to margin and LGD; two scenarios compared on the same cases.
Run: python -m eval.build_production
"""
from __future__ import annotations

import json
import pickle
import warnings
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from eval.model_eval_us import load_frames  # noqa: E402
from vcmc.config import ROOT, config_hash, load_config  # noqa: E402
from vcmc.data import us  # noqa: E402
from vcmc.data.catalog import feature_set_hash  # noqa: E402
from vcmc.data.us_features import FEATURES_US  # noqa: E402
from vcmc.decision.bands import APPROVE, DECLINE, REFER, band, params_from_config  # noqa: E402
from vcmc.decision.rules import apply_rules  # noqa: E402
from vcmc.eval import metrics  # noqa: E402
from vcmc.models.baselines import build  # noqa: E402
from vcmc.models.calibration import Calibrator  # noqa: E402
from vcmc.models.production import FacilityModel, FinModel, ProductionBundle  # noqa: E402
from vcmc.models.sector import fit_shifts  # noqa: E402
from vcmc.models.two_tier import TwoTierModel  # noqa: E402
from vcmc.simulator.world import simulate  # noqa: E402

warnings.filterwarnings("ignore")
Y = us.TARGET
FIG = ROOT / "reports" / "figures"
BUNDLE_DIR = ROOT / "artifacts" / "production"


def fit_fin(tr, va, cfg, seed, idx=None):
    t = tr if idx is None else tr.iloc[idx]
    m = build("gbm_monotone", cfg, seed, "us").fit(t[FEATURES_US], t[Y])
    c = Calibrator("platt", float(t[Y].mean())).fit(m.predict_proba(va[FEATURES_US])[:, 1], va[Y])
    return m, c


def ks_cut(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def band_table(bands, y, extra=None) -> list[dict]:
    rows = []
    for b in (APPROVE, REFER, DECLINE):
        m = np.asarray(bands) == b
        r = {"band": b, "share": float(m.mean()), "n": int(m.sum()),
             "observed_bad_rate": float(np.asarray(y)[m].mean()) if m.any() else None}
        if extra is not None:
            r["mean_true_pd"] = float(np.asarray(extra)[m].mean()) if m.any() else None
        rows.append(r)
    return rows


def main():
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])
    nb = cfg["decision"]["uncertainty"]["n_bootstrap"]
    q = tuple(cfg["decision"]["uncertainty"]["interval"])
    df, s = load_frames(cfg)
    tr, va, te = s["train"], s["val"], s["test"]

    # 1. real Tier-1 + ensemble
    m0, c0 = fit_fin(tr, va, cfg, cfg["seed"])
    ens = [fit_fin(tr, va, cfg, cfg["seed"] + b, rng.integers(0, len(tr), len(tr))) for b in range(nb)]
    fin = FinModel(m0, c0, ens, "tier1_fin_us_gbm_monotone_platt_v4_sector")
    fin.sector_shift = fit_shifts(va["Division"], va[Y], fin.predict_pd(va))   # val only; see sector_calibration
    print("fin ensemble done; sector shifts", {k: round(v, 2) for k, v in fin.sector_shift.items()})

    # 2. thresholds
    p_va = fin.predict_pd(va)
    fin_weak = ks_cut(va[Y], p_va)
    world = simulate(cfg, tr[FEATURES_US])
    last = cfg["simulator"]["train_last_year"]
    wtr = world[world.cohort_year <= last].reset_index(drop=True)
    wte = world[world.cohort_year > last].reset_index(drop=True)
    thresholds = {"fin_weak_pd": fin_weak,
                  "fin_weak_share_val": float((p_va >= fin_weak).mean()),
                  "large_log_amount": float(wtr["log_amount"].quantile(cfg["decision"]["strict_rules"]
                                                                       ["large_amount_quantile"]))}
    print("thresholds", thresholds)

    # 3. SYNTHETIC facility model + ensemble
    tt = TwoTierModel(cfg, seed=0, fin_model=fin).fit(wtr)
    fac_ens = []
    for b in range(nb):
        idx = rng.integers(0, len(wtr), len(wtr))
        fac_ens.append(TwoTierModel(cfg, seed=b, folds=3, fin_model=fin).fit(wtr.iloc[idx].reset_index(drop=True)))
    facility = FacilityModel(tt, fac_ens, "tier2_facility_SYNTHETIC_v1",
                             interval_scale=float(cfg["decision"]["uncertainty"].get("facility_interval_scale", 1.0)))
    print("facility ensemble done")

    # 4a. SYNTHETIC band report with truth
    params = params_from_config(cfg)
    pr = facility.predict(wte)
    lo, hi = facility.predict_interval(wte, q)
    p = pr["pd_facility"].to_numpy()
    pf = pr["pd_fin"].to_numpy()
    model_b, final_b = [], []
    for i in range(len(wte)):
        b = band(p[i], params, min(lo[i], p[i]), max(hi[i], p[i]))["band"]
        model_b.append(b)
        case = wte.iloc[i].to_dict()
        final_b.append(apply_rules(b, case, pf[i], thresholds, cfg)["final_band"])
    truth_b = [band(t, params)["band"] for t in wte["_truth_pd"]]
    conf = pd.crosstab(pd.Series(truth_b, name="true"), pd.Series(model_b, name="model")).to_dict()
    syn = {
        "SYNTHETIC": True, "n": len(wte),
        "pd_metrics": {"auc": metrics.auc(wte["default"], p), "brier": metrics.brier(wte["default"], p)},
        "interval_width_median": float(np.median(hi - lo)),
        "interval_coverage_of_true_pd": float(np.mean((wte["_truth_pd"] >= lo) & (wte["_truth_pd"] <= hi))),
        "model_bands": band_table(model_b, wte["default"], wte["_truth_pd"]),
        "final_bands_after_rules": band_table(final_b, wte["default"], wte["_truth_pd"]),
        "truth_bands": band_table(truth_b, wte["default"], wte["_truth_pd"]),
        "confusion_true_vs_model": conf,
        "severe_errors_true_decline_model_approve": int(np.sum((np.array(truth_b) == DECLINE)
                                                              & (np.array(model_b) == APPROVE))),
        "share_moved_by_rules": float(np.mean(np.array(model_b) != np.array(final_b))),
    }
    print("synthetic bands:", syn["model_bands"], "coverage", syn["interval_coverage_of_true_pd"])

    # 4b. REAL OOT band report on financial PD only
    pt = fin.predict_pd(te)
    flo, fhi = fin.predict_interval(te, q)
    real_b = [band(pt[i], params, min(flo[i], pt[i]), max(fhi[i], pt[i]))["band"] for i in range(len(te))]
    real = {"note": "REAL data, financial PD only (no facility data exists); illustrative of the band mechanics",
            "n": len(te), "bands": band_table(real_b, te[Y]),
            "interval_width_median": float(np.median(fhi - flo)),
            "fin_weak_share_test": float((pt >= fin_weak).mean()),
            "bad_rate_fin_weak": float(te[Y][pt >= fin_weak].mean()),
            "bad_rate_not_fin_weak": float(te[Y][pt < fin_weak].mean())}
    print("real bands:", real["bands"])

    # 5. sensitivity + scenarios
    FIG.mkdir(parents=True, exist_ok=True)
    margins = np.linspace(0.01, 0.06, 26)
    lgds = [0.25, 0.35, 0.45, 0.55, 0.65]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for L in lgds:
        ax[0].plot(margins * 100, 100 * margins / (margins + L), label=f"LGD {int(L*100)}%")
    ax[0].set(xlabel="net margin m (%)", ylabel="break-even PD* (%)", title="PD* = m / (m + LGD)")
    ax[0].legend(fontsize=8)
    sc = cfg["decision"]["scenarios"]["conservative"]
    shares = {APPROVE: [], REFER: [], DECLINE: []}
    for mm in margins:
        from vcmc.decision.bands import BandParams
        bp = BandParams(float(mm), sc["lgd"], sc["approve_ratio"], float(sc.get("decline_ratio", 1.0)))
        bb = [band(p[i], bp, min(lo[i], p[i]), max(hi[i], p[i]))["band"] for i in range(len(wte))]
        for k in shares:
            shares[k].append(100 * np.mean(np.array(bb) == k))
    for k, c in zip(shares, ["#2a9d8f", "#e9c46a", "#e76f51"]):
        ax[1].plot(margins * 100, shares[k], label=k, color=c)
    ax[1].set(xlabel="net margin m (%)", ylabel="share of cases (%)",
              title=f"Band mix vs margin (LGD {int(sc['lgd']*100)}%, SYNTHETIC cases)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "band_sensitivity.png", dpi=130)
    scen = {}
    for name in cfg["decision"]["scenarios"]:
        bp = params_from_config(cfg, name)
        bb = [band(p[i], bp, min(lo[i], p[i]), max(hi[i], p[i]))["band"] for i in range(len(wte))]
        scen[name] = {"params": bp.as_dict(), "bands": band_table(bb, wte["default"], wte["_truth_pd"])}

    meta = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "feature_set": feature_set_hash("us"), "config_hash": config_hash(cfg),
            "fin_model_id": fin.model_id, "facility_model_id": facility.model_id,
            "thresholds": thresholds, "band_params": params.as_dict(), "n_bootstrap": nb}
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    with open(BUNDLE_DIR / "bundle.pkl", "wb") as f:
        pickle.dump(ProductionBundle(fin, facility, thresholds, meta), f)
    (BUNDLE_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    out = {"meta": meta, "synthetic": syn, "real_oot_fin_only": real, "scenarios": scen,
           "figure": "reports/figures/band_sensitivity.png"}
    (ROOT / "reports" / "week3_bands.json").write_text(json.dumps(out, indent=2, default=float))
    print("scenarios:", {k: [(r["band"], round(r["share"], 3)) for r in v["bands"]] for k, v in scen.items()})


if __name__ == "__main__":
    main()
