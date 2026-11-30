"""Week-2: final Tier-1 Financial model artifact + SHAP reason codes + explanation stability.

Steps: fit GBM-monotone on train (1999-2011), Platt on val (2012-2014), save artifact. Then:
  - additivity check (base + sum(SHAP) == model log-odds)
  - global importance on test (calibrated log-odds scale)
  - learned direction vs catalog expected sign
  - stability: 5 company-grouped folds of train, importance on the same val set, top-k overlap
  - example reason codes for four test cases
Run: python -m eval.explain_eval
"""
from __future__ import annotations

import itertools
import json
import warnings
from datetime import datetime, timezone

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from eval.model_eval_us import load_frames
from vcmc.config import ROOT, config_hash, load_config
from vcmc.data import us
from vcmc.data.catalog import expected_signs, feature_set_hash, load_catalog
from vcmc.data.us_features import FEATURES_US
from vcmc.eval import metrics
from vcmc.models import artifact
from vcmc.models.baselines import build
from vcmc.models.calibration import Calibrator, calibration_slope_intercept, logit
from vcmc.models.explain import (
    calibrate_contributions,
    contributions,
    global_importance,
    group_reason_codes,
    learned_direction,
    reason_code_facts,
    reason_codes,
)

warnings.filterwarnings("ignore")
Y = us.TARGET
MODEL_ID = "tier1_fin_us_gbm_monotone_platt_v2"


def main():
    cfg = load_config()
    df, s = load_frames(cfg)
    tr, va, te = s["train"], s["val"], s["test"]
    model = build("gbm_monotone", cfg, cfg["seed"], "us").fit(tr[FEATURES_US], tr[Y])
    cal = Calibrator("platt", float(tr[Y].mean())).fit(model.predict_proba(va[FEATURES_US])[:, 1], va[Y])
    p_te = cal.transform(model.predict_proba(te[FEATURES_US])[:, 1])
    test = {**metrics.summarize(te[Y].to_numpy(), p_te, cfg["eval"]["bootstrap_n"], cfg["seed"], 10,
                                ("auc", "brier")),
            "cal_slope": calibration_slope_intercept(te[Y], p_te)[0]}

    meta = {"model_id": MODEL_ID, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "target": "bankrupt_next_fy (PD bankruptcy proxy, US listed companies)", "features": FEATURES_US,
            "feature_set": feature_set_hash("us"), "data_sha256": cfg["us"]["sha256"],
            "config_hash": config_hash(cfg), "train_years": cfg["us"]["oot"]["train"],
            "calibration": {"method": "platt", "fit_on_years": cfg["us"]["oot"]["val"], **cal.params},
            "test_years": cfg["us"]["oot"]["test"],
            "test_metrics": {k: test[k] for k in ("auc", "auc_ci", "brier", "brier_ci", "ece", "cal_slope")}}
    art_dir = ROOT / "artifacts" / MODEL_ID
    artifact.save({"model": model, "calibrator": cal}, meta, art_dir)
    reg_path = ROOT / "models" / "registry.json"
    reg = json.loads(reg_path.read_text()) if reg_path.exists() else []
    reg = [r for r in reg if r.get("model_id") != MODEL_ID] + [{
        "model_id": MODEL_ID, "stage": "tier1_candidate", "created_at": meta["created_at"],
        "data_sha256": meta["data_sha256"], "feature_set": meta["feature_set"], "config_hash": meta["config_hash"],
        "test_auc": round(test["auc"], 4), "test_brier": round(test["brier"], 5), "backend": "sklearn_hgb",
        "artifact": str(art_dir.relative_to(ROOT))}]
    reg_path.write_text(json.dumps(reg, indent=2))

    # --- SHAP on test ---
    raw_c, base = contributions(model, te[FEATURES_US])
    raw_logit = logit(model.predict_proba(te[FEATURES_US])[:, 1])
    additivity_err = float(np.max(np.abs(base + raw_c.sum(1).to_numpy() - raw_logit)))
    c, cbase = calibrate_contributions(raw_c, base, cal.params)
    imp = global_importance(c)
    Zte = model.named_steps["pre"].transform(te[FEATURES_US])
    learned = learned_direction(c, Zte)
    exp_sign = expected_signs("us")
    conflicts = {f: {"expected": exp_sign[f], "learned_spearman": round(learned[f], 3)}
                 for f in FEATURES_US if exp_sign[f] != 0 and not np.isnan(learned[f])
                 and np.sign(learned[f]) != exp_sign[f] and abs(learned[f]) > 0.1}

    # --- stability across folds ---
    sgk = StratifiedGroupKFold(5, shuffle=True, random_state=cfg["seed"])
    ranks, fold_c = [], []
    grp = {f["name"]: f["concept_group"] for f in load_catalog("us")["features"]}
    for k, (i_tr, _) in enumerate(sgk.split(tr, tr[Y], tr[us.ID])):
        m_k = build("gbm_monotone", cfg, cfg["seed"] + k, "us").fit(tr.iloc[i_tr][FEATURES_US], tr.iloc[i_tr][Y])
        ck, _ = contributions(m_k, va[FEATURES_US])
        ranks.append(global_importance(ck))
        fold_c.append(ck)
    def jacc(a, b, n):  # noqa: E306
        return len(set(a.index[:n]) & set(b.index[:n])) / len(set(a.index[:n]) | set(b.index[:n]))
    pairs = list(itertools.combinations(range(5), 2))
    stability = {
        "top5_jaccard_mean": float(np.mean([jacc(ranks[i], ranks[j], 5) for i, j in pairs])),
        "top10_jaccard_mean": float(np.mean([jacc(ranks[i], ranks[j], 10) for i, j in pairs])),
        "importance_spearman_mean": float(np.mean([ranks[i].rank().corr(ranks[j].reindex(ranks[i].index).rank())
                                                   for i, j in pairs])),
        "top5_per_fold": [list(r.index[:5]) for r in ranks],
        "always_in_top10": sorted(set.intersection(*[set(r.index[:10]) for r in ranks])),
        "case_top1_agreement_feature": float(np.mean([np.mean(fold_c[i].abs().idxmax(1) == fold_c[j].abs().idxmax(1))
                                                      for i, j in pairs])),
        "case_top1_agreement_group": float(np.mean([np.mean(
            fold_c[i].T.groupby(grp).sum().T.abs().idxmax(1) == fold_c[j].T.groupby(grp).sum().T.abs().idxmax(1))
            for i, j in pairs])),
    }

    # --- example reason codes ---
    order = np.argsort(p_te)
    picks = {"highest_pd": int(order[-1]), "p99": int(order[int(0.99 * len(order))]),
             "median": int(order[len(order) // 2]), "lowest_pd": int(order[0])}
    actual_defaults = np.where(te[Y].to_numpy() == 1)[0]
    picks["an_actual_default_median_rank"] = int(actual_defaults[np.argsort(p_te[actual_defaults])][
        len(actual_defaults) // 2])
    examples = {}
    for label, i in picks.items():
        codes = reason_codes(c.iloc[i], te[FEATURES_US].iloc[i], k=4)
        examples[label] = {"company_id": te[us.ID].iloc[i], "fyear": int(te[us.TIME].iloc[i]),
                           "pd": float(p_te[i]), "defaulted_next_fy": int(te[Y].iloc[i]),
                           "base_logit": cbase, "reason_codes": codes,
                           "group_reason_codes": group_reason_codes(c.iloc[i], te[FEATURES_US].iloc[i], k=3)}
    examples["fact_ledger_preview"] = reason_code_facts(examples["p99"]["reason_codes"][:2], MODEL_ID)

    out = {"model_id": MODEL_ID, "artifact": meta, "additivity_max_abs_err": additivity_err,
           "global_importance_test_top12": imp.head(12).round(4).to_dict(),
           "learned_direction_spearman": learned.round(3).to_dict(), "sign_conflicts": conflicts,
           "stability": stability, "examples": examples}
    (ROOT / "reports" / "week2_explain.json").write_text(json.dumps(out, indent=2, default=float))
    print("test:", {k: round(test[k], 4) for k in ("auc", "brier", "cal_slope")}, "additivity err", additivity_err)
    print("importance:", imp.head(10).round(3).to_dict())
    print("sign conflicts:", conflicts)
    print("stability:", {k: v for k, v in stability.items() if k != "top5_per_fold"})
    for k, v in examples.items():
        if k != "fact_ledger_preview":
            print(k, round(v["pd"], 4), v["defaulted_next_fy"],
                  [(r["concept_group"], r["direction"][:3], round(r["contribution_logit"], 2), r["lead_feature"])
                   for r in v["group_reason_codes"]])


if __name__ == "__main__":
    main()
