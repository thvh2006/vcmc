"""v5: calibrate the facility-PD interval and re-tune the band thresholds on an independent SYNTHETIC draw.
Protocol (fixed before results): docs/v5_interval_and_bands.md. Test cohorts are scored once, for the chosen rule.
Run: python -m eval.decision_tuning
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from eval.model_eval_us import load_frames
from vcmc.config import ROOT, load_config
from vcmc.data.us_features import FEATURES_US
from vcmc.models.calibration import logit, sigmoid
from vcmc.simulator.world import simulate
from vcmc.tools.core import load_bundle

warnings.filterwarnings("ignore")
CAL_SEED, CAL_N = 1007, 40000
TARGET_COVERAGE = 0.80
RHO, REVIEW_COST, REFER_CAP = 0.8, 0.002, 0.35
A_GRID = np.round(np.arange(0.20, 1.0001, 0.05), 2)
D_GRID = np.round(np.arange(0.30, 1.5001, 0.05), 2)
CURRENT = {"c": 1.0, "a": 0.5, "d": 1.0}


class Scored:
    """Point PD, ensemble spread (log-odds) and truth for one set of synthetic cases."""

    def __init__(self, facility, df):
        self.p = facility.predict(df)["pd_facility"].to_numpy()
        L = logit(facility.member_pds(df))
        med = np.median(L, axis=1)
        self.s_lo = np.quantile(L, 0.1, axis=1) - med
        self.s_hi = np.quantile(L, 0.9, axis=1) - med
        self.truth = df["_truth_pd"].to_numpy()
        self.n = len(df)

    def interval(self, c):
        lp = logit(self.p)
        return np.minimum(sigmoid(lp + c * self.s_lo), self.p), np.maximum(sigmoid(lp + c * self.s_hi), self.p)

    def coverage(self, c):
        lo, hi = self.interval(c)
        return float(np.mean((self.truth >= lo) & (self.truth <= hi)))


def bands(sc: Scored, c, a, d, pd_star):
    lo, hi = sc.interval(c)
    return np.where(lo >= d * pd_star, 2, np.where(hi < a * pd_star, 0, 1))   # 0 approve, 1 refer, 2 decline


def evaluate(sc: Scored, b, m, lgd, rho=RHO, r=REVIEW_COST):
    pd_star = m / (m + lgd)
    pi = (1 - sc.truth) * m - sc.truth * lgd
    refer_val = np.where(pi > 0, rho * pi, (1 - rho) * pi) - r
    val = np.where(b == 0, pi, np.where(b == 1, refer_val, 0.0))
    true_decline = sc.truth >= pd_star
    return {"profit_per_case": float(val.mean()),
            "approve": float(np.mean(b == 0)), "refer": float(np.mean(b == 1)), "decline": float(np.mean(b == 2)),
            "true_decline_share": float(true_decline.mean()),
            "severe_share_of_true_declines": float(np.mean(b[true_decline] == 0)) if true_decline.any() else 0.0,
            "true_declines_declined": float(np.mean(b[true_decline] == 2)) if true_decline.any() else 0.0,
            "approved_bad_rate_true_pd": float(sc.truth[b == 0].mean()) if (b == 0).any() else None}


def search(sc, c, m, lgd, rho, r, severe_cap):
    pd_star = m / (m + lgd)
    best = None
    for a in A_GRID:
        for d in D_GRID:
            ev = evaluate(sc, bands(sc, c, a, d, pd_star), m, lgd, rho, r)
            if ev["refer"] > REFER_CAP or ev["severe_share_of_true_declines"] > severe_cap:
                continue
            if best is None or ev["profit_per_case"] > best[2]["profit_per_case"]:
                best = (float(a), float(d), ev)
    return best


def main():
    cfg = load_config()
    sc_cfg = cfg["decision"]["scenarios"][cfg["decision"]["scenario"]]
    m, lgd = sc_cfg["net_margin"], sc_cfg["lgd"]
    pd_star = m / (m + lgd)
    b = load_bundle()
    _, s = load_frames(cfg)
    pool = s["train"][FEATURES_US]
    last = cfg["simulator"]["train_last_year"]

    cal_world = simulate(cfg, pool, n=CAL_N, seed=CAL_SEED)
    cal = Scored(b.facility, cal_world[cal_world.cohort_year == last].reset_index(drop=True))
    world = simulate(cfg, pool)
    test = Scored(b.facility, world[world.cohort_year > last].reset_index(drop=True))

    # step 1: smallest c with >= 80% coverage on calibration (coverage is monotone in c)
    lo_c, hi_c = 1.0, 50.0
    for _ in range(50):
        mid = (lo_c + hi_c) / 2
        lo_c, hi_c = (lo_c, mid) if cal.coverage(mid) >= TARGET_COVERAGE else (mid, hi_c)
    c = round(hi_c, 3)

    # step 2: band thresholds
    cur_b = bands(cal, **CURRENT, pd_star=pd_star)
    cur = evaluate(cal, cur_b, m, lgd)
    best = search(cal, c, m, lgd, RHO, REVIEW_COST, cur["severe_share_of_true_declines"])
    adopt = best is not None and best[2]["profit_per_case"] > cur["profit_per_case"]
    chosen = {"c": c, "a": best[0], "d": best[1]} if adopt else CURRENT

    sens = {}
    for rho in (0.7, 0.8, 0.9):
        for r in (0.001, 0.002, 0.004):
            bb = search(cal, c, m, lgd, rho, r, cur["severe_share_of_true_declines"])
            sens[f"rho={rho},r={r}"] = None if bb is None else {"a": bb[0], "d": bb[1],
                                                                 "refer": round(bb[2]["refer"], 3)}

    # test: scored once, current vs chosen
    out = {
        "SYNTHETIC": True, "protocol": "docs/v5_interval_and_bands.md",
        "assumptions": {"net_margin": m, "lgd": lgd, "pd_star": pd_star, "reviewer_accuracy": RHO,
                        "review_cost": REVIEW_COST, "refer_cap": REFER_CAP, "target_coverage": TARGET_COVERAGE},
        "sizes": {"calibration": cal.n, "test": test.n},
        "interval_scale": c,
        "coverage": {"calibration": {"c=1": cal.coverage(1.0), "chosen": cal.coverage(c)},
                     "test": {"c=1": test.coverage(1.0), "chosen": test.coverage(c)}},
        "calibration": {"current": cur, "best": None if best is None else best[2]},
        "adopted": adopt, "chosen": chosen,
        "test": {"current": evaluate(test, bands(test, **CURRENT, pd_star=pd_star), m, lgd),
                 "chosen": evaluate(test, bands(test, **chosen, pd_star=pd_star), m, lgd),
                 "widen_only_c_with_old_bands": evaluate(test, bands(test, c, 0.5, 1.0, pd_star), m, lgd)},
        "sensitivity_calibration": sens,
    }
    (ROOT / "reports" / "decision_tuning.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("interval_scale", "coverage", "adopted", "chosen")}, indent=1))
    for k, v in out["test"].items():
        print("test", k, {kk: round(vv, 4) for kk, vv in v.items() if vv is not None})
    print("cal current", {kk: round(vv, 4) for kk, vv in cur.items() if vv is not None})
    print("sensitivity", sens)


if __name__ == "__main__":
    main()
