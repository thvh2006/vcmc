"""v10: subject-support gate. Protocol fixed before running: docs/v10_subject_gate.md.
One parameter (tau_s) is tuned on the dev pool (old English dev split + the v8 and v9 fresh sets, already scored);
the v10 fresh set (frozen, hash below) is scored once. Run: python -m eval.rag_abstain_eval
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from eval.rag_eval import GOLD_VI, load_gold, run, summarize
from vcmc.config import ROOT
from vcmc.rag.answer import PolicyQA
from vcmc.rag.index import PolicyIndex
from vcmc.rag.parse import chunk_by_id, load_corpus

DS = ROOT / "eval" / "datasets"
FRESH = DS / "rag_abstain_fresh.jsonl"
FRESH_SHA = "47406ec18d6ff1be2094a9fad995cf442450a4480894a0578368bf7e1b87385d"
GRID = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
KEYS = ("answer_rate_answerable", "citation_accuracy_answered", "end_to_end_correct", "abstain_recall_unanswerable")


def objective(s: dict) -> float:
    return (s["abstain_recall_unanswerable"] + s["end_to_end_correct"]) / 2


def main():
    assert hashlib.sha256(FRESH.read_bytes()).hexdigest() == FRESH_SHA, "fresh set changed after freezing"
    wk4 = json.loads((ROOT / "reports" / "week4_rag.json").read_text())
    tau = {"en": wk4["threshold"], "vi": wk4["threshold_vi"]}
    chunks = load_corpus()
    by_id = chunk_by_id(chunks)
    idx = PolicyIndex(chunks)

    def qa(t):
        return PolicyQA(idx, tau, structured=True, definitions=True, subject_gate=t)
    gold = load_gold()
    pool = ([g for g in gold if g["split"] == "dev"] + load_gold(DS / "rag_numeric_fresh.jsonl")
            + load_gold(DS / "rag_definition_fresh.jsonl"))
    dev = {t: summarize(run(qa(t), pool, by_id)) for t in GRID}
    best = max(GRID, key=lambda t: (round(objective(dev[t]), 6), -t))
    out = {"protocol": "docs/v10_subject_gate.md", "baseline": "v9 (structured + definitions)",
           "fresh_sha256": FRESH_SHA, "dev_pool_n": len(pool), "dev_by_tau": {str(t): dev[t] for t in GRID},
           "tau_s": best}
    sets = {"fresh": load_gold(FRESH), "test": [g for g in gold if g["split"] == "test"],
            "vi_test": [g for g in load_gold(GOLD_VI) if g["split"] == "test"
                        and not any(x.startswith("SAMPLE_POLICY") for x in g["gold"])]}
    for name, g in sets.items():
        rb = run(qa(0.0), g, by_id)
        rn = run(qa(best), g, by_id) if best > 0 else rb
        out[name] = {"baseline": summarize(rb), "gated": summarize(rn),
                     "changed": [{"id": a["id"], "q": a["q"], "answerable": a["answerable"], "gold": a["gold"],
                                  "baseline_cited": a["cited"], "gated_abstained": b["abstained"],
                                  "baseline_ok": bool(a["citation_ok"]), "flags": b["flags"]}
                                 for a, b in zip(rb, rn) if a["abstained"] != b["abstained"]]}

    def d(name, k):
        return out[name]["gated"][k] - out[name]["baseline"][k]
    checks = {"fresh_abstain_gain": d("fresh", "abstain_recall_unanswerable"),
              "fresh_e2e_change": d("fresh", "end_to_end_correct"),
              "test_e2e_change": d("test", "end_to_end_correct"),
              "test_abstain": out["test"]["gated"]["abstain_recall_unanswerable"],
              "vi_test_e2e_change": d("vi_test", "end_to_end_correct")}
    out["checks"] = checks
    out["adopted"] = bool(best > 0 and checks["fresh_abstain_gain"] >= 0.15 and checks["fresh_e2e_change"] >= -0.04
                          and checks["test_e2e_change"] >= 0 and checks["test_abstain"] == 1.0
                          and checks["vi_test_e2e_change"] >= 0)
    (ROOT / "reports" / "rag_abstain.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    for t in GRID:
        print(f"dev tau={t:<4}", {k: round(dev[t][k], 3) for k in KEYS}, "objective", round(objective(dev[t]), 3))
    print("chosen tau_s", best)
    for name in sets:
        for arm in ("baseline", "gated"):
            print(f"{name:8} {arm:8}", {k: round(out[name][arm][k], 3) for k in KEYS
                                         if out[name][arm][k] is not None and not np.isnan(out[name][arm][k])})
    print("checks", {k: round(v, 3) for k, v in checks.items()}, "ADOPT" if out["adopted"] else "not adopted")
    for name in sets:
        for c in out[name]["changed"]:
            print(name, c["id"], "answerable" if c["answerable"] else "UNANSWERABLE", "baseline_ok" if
                  c["baseline_ok"] else "", "| abstained now |", c["q"][:70], c["flags"][-1:])


if __name__ == "__main__":
    main()
