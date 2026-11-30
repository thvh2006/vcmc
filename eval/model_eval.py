"""Week-1 baseline evaluation + go/no-go gate numbers.

Protocol (fixed before looking at results):
  1. Primary file = 1-year horizon (5year.arff). Contract check.
  2. Group-aware stratified 80/20 holdout. Test set is touched once, at the end.
  3. Leakage screen on dev features.
  4. 5x5 repeated stratified-group CV on dev for every baseline.
  5. Each baseline refit on full dev, scored once on test, with stratified bootstrap 95% CI.
  6. Context only: 5x5 CV AUC of LR and GBM on all five horizon files.
Run: python -m eval.model_eval
"""
from __future__ import annotations

import json
import platform
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn

from vcmc.config import ROOT, config_hash, load_config
from vcmc.data import contract, leakage, polish
from vcmc.data.catalog import feature_set_hash
from vcmc.data.preprocess import FinancialPreprocessor
from vcmc.data.split import holdout_split, repeated_cv
from vcmc.eval import metrics
from vcmc.models.baselines import MODEL_NAMES, build, gbm_backend

FEATS = polish.FEATURES
# numpy 2.0 + macOS Accelerate emits spurious matmul overflow warnings; inputs are verified finite.
warnings.filterwarnings("ignore", message=".*encountered in matmul")


def cv_scores(df: pd.DataFrame, name: str, cfg: dict) -> dict:
    s = cfg["split"]
    aucs, briers = [], []
    oof = np.zeros((s["cv_repeats"], len(df)))
    for r, tr, va in repeated_cv(df, s["cv_folds"], s["cv_repeats"], cfg["seed"]):
        m = build(name, cfg, cfg["seed"] + r).fit(df.iloc[tr][FEATS], df.iloc[tr]["bankrupt"])
        p = m.predict_proba(df.iloc[va][FEATS])[:, 1]
        oof[r, va] = p
        aucs.append(metrics.auc(df.iloc[va]["bankrupt"], p))
        briers.append(metrics.brier(df.iloc[va]["bankrupt"], p))
    return {"auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)),
            "brier_mean": float(np.mean(briers)), "n_fits": len(aucs)}


def main() -> dict:
    t0 = time.time()
    cfg = load_config()
    polish.verify(cfg)
    primary = cfg["data"]["polish"]["primary_file"]
    df = polish.load(primary, cfg)

    rep = contract.check_polish(df)
    if not rep.ok:
        raise SystemExit(f"data contract failed: {rep.errors}")

    dev, test = holdout_split(df, cfg["split"]["test_size"], cfg["seed"])
    assert not set(dev["dup_group"]) & set(test["dup_group"]), "duplicate group crosses dev/test"

    pre = FinancialPreprocessor(impute=False, scale=False, add_flags=False).fit(dev[FEATS])
    flagged = leakage.screen(pre.transform(dev[FEATS]), dev["bankrupt"], cfg["leakage"]["univariate_auc_alarm"])
    top_uni = leakage.univariate_auc(pre.transform(dev[FEATS]), dev["bankrupt"]).head(8).round(4).to_dict()

    results = {}
    for name in MODEL_NAMES:
        cv = cv_scores(dev, name, cfg)
        m = build(name, cfg, cfg["seed"]).fit(dev[FEATS], dev["bankrupt"])
        p = m.predict_proba(test[FEATS])[:, 1]
        results[name] = {"cv_dev": cv, "test": metrics.summarize(
            test["bankrupt"].to_numpy(), p, cfg["eval"]["bootstrap_n"], cfg["seed"], cfg["eval"]["ece_bins"])}
        if name == "lr":
            results[name]["preprocess_params"] = {
                "dropped": m.named_steps["pre"].dropped_, "missing_flags": m.named_steps["pre"].flag_cols_}
        print(f"{name:14s} cv_auc={cv['auc_mean']:.3f}±{cv['auc_sd']:.3f}  "
              f"test_auc={results[name]['test']['auc']:.3f} {np.round(results[name]['test']['auc_ci'], 3)}")

    # Context: every horizon file, CV only (no test touch)
    horizons = {}
    for fname, meta in cfg["data"]["polish"]["files"].items():
        d = polish.load(fname, cfg)
        horizons[fname] = {"horizon_years": meta["horizon_years"], "n": len(d), "bad_rate": float(d.bankrupt.mean()),
                           **{k: cv_scores(d, k, cfg)["auc_mean"] for k in ("lr", "gbm")}}
        print(fname, horizons[fname])

    s = cfg["eval"]
    best_test_auc = max(r["test"]["auc"] for r in results.values())
    gate = {
        "auc_sanity_band": [s["sanity_auc_low"], s["sanity_auc_high"]],
        "lr_test_auc": results["lr"]["test"]["auc"],
        "best_test_auc": best_test_auc,
        "lr_in_band": s["sanity_auc_low"] <= results["lr"]["test"]["auc"] <= s["sanity_auc_high"],
        "best_in_band": s["sanity_auc_low"] <= best_test_auc <= s["sanity_auc_high"],
        "leakage_flags": flagged,
        "is_out_of_time": False,
    }
    out = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_s": round(time.time() - t0, 1),
        "env": {"python": platform.python_version(), "sklearn": sklearn.__version__, "gbm_backend": gbm_backend()},
        "config_hash": config_hash(cfg),
        "feature_set": feature_set_hash(),
        "data": {"file": primary, "sha256": cfg["data"]["polish"]["files"][primary]["sha256"],
                 "contract": {k: v for k, v in rep.stats.items() if k != "missing_rate_by_col"},
                 "contract_warnings": rep.warnings,
                 "top_missing": dict(sorted(rep.stats["missing_rate_by_col"].items(), key=lambda kv: -kv[1])[:6]),
                 "dev_n": len(dev), "test_n": len(test)},
        "top_univariate_auc_dev": top_uni,
        "models": results,
        "horizons_cv_auc": horizons,
        "gate": gate,
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "week1_baselines.json").write_text(json.dumps(out, indent=2, default=float))
    _registry(out)
    print("gate:", gate)
    return out


def _registry(out: dict) -> None:
    path = ROOT / "models" / "registry.json"
    path.parent.mkdir(exist_ok=True)
    reg = json.loads(path.read_text()) if path.exists() else []
    ids = {f"fin_{n}_v0" for n in out["models"]}
    reg = [e for e in reg if e.get("model_id") not in ids]      # re-runs replace, never duplicate
    for name, r in out["models"].items():
        reg.append({"model_id": f"fin_{name}_v0", "stage": "baseline", "created_at": out["run_at"],
                    "data_sha256": out["data"]["sha256"], "feature_set": out["feature_set"],
                    "config_hash": out["config_hash"], "test_auc": round(r["test"]["auc"], 4),
                    "test_brier": round(r["test"]["brier"], 5), "backend": out["env"]["gbm_backend"]})
    path.write_text(json.dumps(reg, indent=2))


if __name__ == "__main__":
    main()
