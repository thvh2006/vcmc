"""Week-4 RAG evaluation (plan §10, §20.2). Gold set frozen before tuning (hash recorded in the report).

Only the abstain threshold is tuned, on the DEV split (every 3rd question). Metrics are reported on TEST
(and on ALL for reference). Retrieval: Recall@1/3/5, MRR, nDCG@5 (binary relevance, any gold chunk).
Answers: answer rate, citation accuracy (cited chunk is gold AND quote is a verbatim substring of it),
abstain precision/recall on unanswerable questions, amended-source flag rate.
Run: python -m eval.rag_eval
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict

import numpy as np

from vcmc.config import ROOT
from vcmc.rag.answer import PolicyQA, quote_is_in_chunk
from vcmc.rag.index import PolicyIndex
from vcmc.rag.parse import chunk_by_id, load_corpus

GOLD = ROOT / "eval" / "datasets" / "rag_gold.jsonl"          # v2: English questions (primary)
GOLD_VI = ROOT / "eval" / "datasets" / "rag_gold_vi.jsonl"    # v1: original Vietnamese questions (secondary)


def load_gold(path=GOLD):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(qa: PolicyQA, gold: list[dict], by_id) -> list[dict]:
    out = []
    for g in gold:
        a = qa.ask(g["q"])
        ranked = [cid for cid, _ in a.retrieved]
        rel = [1 if cid in g["gold"] else 0 for cid in ranked]
        first = next((i for i, r in enumerate(rel) if r), None)
        cit_ok = None
        if not a.abstained and g["answerable"]:
            c = a.citations[0]
            cit_ok = c.chunk_id in g["gold"] and quote_is_in_chunk(c.quote, by_id[c.chunk_id])
        out.append({**g, "abstained": a.abstained, "coverage": a.coverage, "ranked": ranked[:5],
                    "rank_first_gold": None if first is None else first + 1,
                    "ndcg5": (1 / math.log2(first + 2)) if first is not None and first < 5 else 0.0,
                    "citation_ok": cit_ok, "flags": a.flags,
                    "cited": a.citations[0].chunk_id if a.citations else None})
    return out


def summarize(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    un = [r for r in rows if not r["answerable"]]
    def rk(k):  # noqa: E306
        return float(np.mean([r["rank_first_gold"] is not None and r["rank_first_gold"] <= k for r in ans]))
    answered = [r for r in ans if not r["abstained"]]
    s = {"n_answerable": len(ans), "n_unanswerable": len(un),
         "recall@1": rk(1), "recall@3": rk(3), "recall@5": rk(5),
         "mrr": float(np.mean([1 / r["rank_first_gold"] if r["rank_first_gold"] else 0 for r in ans])),
         "ndcg@5": float(np.mean([r["ndcg5"] for r in ans])),
         "answer_rate_answerable": len(answered) / max(1, len(ans)),
         "citation_accuracy_answered": float(np.mean([r["citation_ok"] for r in answered])) if answered else None,
         "end_to_end_correct": float(np.mean([bool(r["citation_ok"]) for r in ans])),
         "abstain_recall_unanswerable": float(np.mean([r["abstained"] for r in un])) if un else None,
         "abstain_precision": (sum(r["abstained"] for r in un) / max(1, sum(r["abstained"] for r in rows)))}
    amended = [r for r in rows if r["type"] == "amended"]
    if amended:
        s["amended_correct_clause_rate"] = float(np.mean([bool(r["citation_ok"]) for r in amended]))
    return s


def by_type(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["type"]].append(r)
    return {t: {"n": len(v), "recall@1": float(np.mean([x["rank_first_gold"] == 1 for x in v])) if v[0]["answerable"]
                else None, "abstain_rate": float(np.mean([x["abstained"] for x in v])),
                "citation_ok": float(np.mean([bool(x["citation_ok"]) for x in v])) if v[0]["answerable"] else None}
            for t, v in d.items()}


def main():
    chunks = load_corpus()
    by_id = chunk_by_id(chunks)
    idx = PolicyIndex(chunks)
    gold = load_gold()
    dev = [g for g in gold if g["split"] == "dev"]
    test = [g for g in gold if g["split"] == "test"]
    vi_all = [g for g in load_gold(GOLD_VI) if not any(x.startswith("SAMPLE_POLICY") for x in g["gold"])]
    grid = np.round(np.arange(0.30, 0.96, 0.05), 2)

    def tune(dev_rows):  # maximize balanced accuracy of the answer/abstain decision on a DEV split
        base = run(PolicyQA(idx, 0.0), dev_rows, by_id)
        def bal(t):  # noqa: E306
            a = [r["coverage"] >= t for r in base if r["answerable"]]
            u = [r["coverage"] < t for r in base if not r["answerable"]]
            return (np.mean(a) + np.mean(u)) / 2
        sc = {float(t): float(bal(t)) for t in grid}
        return max(sc, key=lambda t: (sc[t], -t)), sc
    tau, scores = tune(dev)
    tau_vi, scores_vi = tune([g for g in vi_all if g["split"] == "dev"])
    qa = PolicyQA(idx, {"en": tau, "vi": tau_vi})
    rows_test, rows_all = run(qa, test, by_id), run(qa, gold, by_id)
    # secondary: original Vietnamese questions on the (Vietnamese) regulations, same threshold, no re-tuning.
    # Sample-policy questions are excluded because that document is now in English.
    vi_test = [g for g in vi_all if g["split"] == "test"]
    out_vi = {"gold_vi_sha256": hashlib.sha256(GOLD_VI.read_bytes()).hexdigest(), "n": len(vi_test),
              "threshold_vi": tau_vi,
              "test": summarize(run(qa, vi_test, by_id))}
    out = {"gold_sha256": hashlib.sha256(GOLD.read_bytes()).hexdigest(), "n_chunks": len(chunks),
           "gold_note": "v2 = English translation of the frozen v1 Vietnamese set (same ids, gold chunks, splits); "
                        "threshold re-tuned on the English dev split only. v2.1 (2026-11-30): Circular 37/2025 "
                        "ingested; Q55 gold extended with its amending clauses (the true answer now exists).",
           "vietnamese_regulation_questions": out_vi,
           "threshold": tau, "threshold_vi": tau_vi, "dev_balanced_accuracy_by_threshold": scores,
           "dev_balanced_accuracy_by_threshold_vi": scores_vi,
           "test": summarize(rows_test), "all": summarize(rows_all),
           "test_by_type": by_type(rows_test), "all_by_type": by_type(rows_all),
           "errors_test": [{k: r[k] for k in ("id", "q", "type", "gold", "ranked", "abstained", "coverage", "cited")}
                           for r in rows_test if (r["answerable"] and not r["citation_ok"])
                           or (not r["answerable"] and not r["abstained"])]}
    (ROOT / "reports" / "week4_rag.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print("VI (regulation questions, test):", json.dumps(out_vi["test"]))
    print("tau_en", tau, "tau_vi", tau_vi, "\nTEST", json.dumps(out["test"], indent=1))
    print("BY TYPE", json.dumps(out["test_by_type"]))
    print("errors:", [(e["id"], e["type"], e["cited"], round(e["coverage"], 2)) for e in out["errors_test"]])


if __name__ == "__main__":
    main()
