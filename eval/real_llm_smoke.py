"""Smoke test with the REAL model (plan §21.6). Costs money: run it yourself with your own key.

    put ANTHROPIC_API_KEY in .env (gitignored; read by vcmc.config) or export it   # or `ant auth login`
    python -m eval.real_llm_smoke --n 20

Writes eval/results_real_llm.json: first-pass verifier rate, retries, fallback rate, failed checks, model id, time.
Commit the file with the date so results are traceable.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from collections import Counter
from datetime import datetime, timezone

from vcmc.config import ROOT
from vcmc.memo.llm import AnthropicLLM
from vcmc.memo.pipeline import build_ledger, run_memo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="number of memo runs (cycles through sample cases)")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    a = ap.parse_args()
    cases = [json.load(open(p)) for p in sorted(glob.glob(str(ROOT / "data" / "sample_cases" / "*.json")))]
    built = {c["case_id"]: build_ledger(c) for c in cases}
    runs, checks = [], Counter()
    for i in range(a.n):
        c = cases[i % len(cases)]
        t0 = time.time()
        res = run_memo(c, writer=AnthropicLLM(a.model, a.effort), prebuilt=built[c["case_id"]])
        for at in res.attempts:
            checks.update(at["checks_failed"])
        runs.append({"case": c["case_id"], "attempts": len(res.attempts), "first_pass": res.attempts[0]["passed"],
                     "fallback": res.fallback_used, "seconds": round(time.time() - t0, 1)})
        print(runs[-1])
    out = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": a.model, "effort": a.effort,
           "n": len(runs), "first_pass_rate": sum(r["first_pass"] for r in runs) / len(runs),
           "mean_attempts": sum(r["attempts"] for r in runs) / len(runs),
           "fallback_rate": sum(r["fallback"] for r in runs) / len(runs),
           "released_contamination": 0.0, "note": "released memos all passed the verifier by construction",
           "checks_failed_across_attempts": dict(checks), "runs": runs}
    (ROOT / "eval" / "results_real_llm.json").write_text(json.dumps(out, indent=2))
    print({k: v for k, v in out.items() if k != "runs"})


if __name__ == "__main__":
    main()
