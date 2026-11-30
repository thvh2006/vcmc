"""v7: hybrid retrieval experiment. Protocol fixed before running: docs/v7_hybrid_retrieval.md.
Only the fusion weight w is tuned, on the English DEV split; abstention thresholds stay as tuned in week 4.
The English TEST split is scored once, for the chosen w. Run: python -m eval.rag_hybrid_eval
"""
from __future__ import annotations

import json
import time

from eval.rag_eval import GOLD_VI, by_type, load_gold, run, summarize
from vcmc.config import ROOT, load_config
from vcmc.rag.answer import PolicyQA
from vcmc.rag.embed import DenseIndex
from vcmc.rag.index import PolicyIndex
from vcmc.rag.parse import chunk_by_id, load_corpus

W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def main():
    cfg = load_config()
    wk4 = json.loads((ROOT / "reports" / "week4_rag.json").read_text())
    tau = {"en": wk4["threshold"], "vi": wk4["threshold_vi"]}
    chunks = load_corpus()
    by_id = chunk_by_id(chunks)
    idx = PolicyIndex(chunks)
    t0 = time.time()
    dense = DenseIndex(chunks)
    embed_s = time.time() - t0
    gold = load_gold()
    dev = [g for g in gold if g["split"] == "dev"]
    test = [g for g in gold if g["split"] == "test"]

    def qa(w):
        return PolicyQA(idx, tau, dense=dense, hybrid_weight=w, rrf_k=cfg["embeddings"]["rrf_k"])

    dev_res = {w: summarize(run(qa(w), dev, by_id)) for w in W_GRID}
    base = dev_res[0.0]
    best_w = max(W_GRID, key=lambda w: (dev_res[w]["end_to_end_correct"], -w))
    b = dev_res[best_w]
    checks = {"end_to_end_gain": b["end_to_end_correct"] - base["end_to_end_correct"],
              "abstain_recall_dev": b["abstain_recall_unanswerable"],
              "recall@3_change": b["recall@3"] - base["recall@3"]}
    adopt = (best_w > 0 and checks["end_to_end_gain"] >= 0.05 and checks["abstain_recall_dev"] == 1.0
             and checks["recall@3_change"] >= 0)
    chosen = best_w if adopt else 0.0

    rows_test_base = run(qa(0.0), test, by_id)
    rows_test = run(qa(chosen), test, by_id) if adopt else rows_test_base
    vi = [g for g in load_gold(GOLD_VI) if g["split"] == "test"
          and not any(x.startswith("SAMPLE_POLICY") for x in g["gold"])]
    out = {"protocol": "docs/v7_hybrid_retrieval.md", "model": cfg["embeddings"]["model"],
           "thresholds": tau, "n_chunks": len(chunks), "embed_corpus_seconds": embed_s,
           "dev_by_weight": {str(w): r for w, r in dev_res.items()}, "best_w_dev": best_w, "checks_dev": checks,
           "adopted": adopt, "chosen_w": chosen,
           "test_bm25": summarize(rows_test_base), "test_chosen": summarize(rows_test),
           "test_by_type_bm25": by_type(rows_test_base), "test_by_type_chosen": by_type(rows_test),
           "vi_test_bm25": summarize(run(qa(0.0), vi, by_id)),
           "vi_test_chosen": summarize(run(qa(chosen), vi, by_id))}
    (ROOT / "reports" / "rag_hybrid.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    keys = ("recall@1", "recall@3", "answer_rate_answerable", "citation_accuracy_answered", "end_to_end_correct",
            "abstain_recall_unanswerable")
    for w, r in dev_res.items():
        print(f"dev w={w:<4}", {k: round(r[k], 3) for k in keys})
    print("best", best_w, "checks", {k: round(v, 3) for k, v in checks.items()}, "ADOPT" if adopt else "not adopted")
    for name in ("test_bm25", "test_chosen", "vi_test_bm25", "vi_test_chosen"):
        print(name, {k: round(out[name][k], 3) for k in keys if out[name][k] is not None})
    print("embed corpus s", round(embed_s, 1))


if __name__ == "__main__":
    main()
