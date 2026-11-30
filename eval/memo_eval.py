"""Week-5 memo + verifier evaluation (plan §10, §19.4, §21). Mock LLMs only; real-LLM numbers come from
eval/real_llm_smoke.py, which the user runs with their own key.

  A. Red-team: every operator x every sample case x 3 seeds -> detection rate per operator, and whether the
     EXPECTED check fired. Operators marked as known gaps are reported separately, not hidden.
  B. False rejects: template memos + 20 MockGoodLLM paraphrase variants per case must all pass.
  C. Pipeline simulation with MockLyingLLM (p=0.8): first-pass rate, retries, fallback rate, memo contamination
     before the verifier (first draft) vs after (released memo).
Run: python -m eval.memo_eval
"""
from __future__ import annotations

import glob
import json
import tempfile
import warnings
from collections import defaultdict

import numpy as np

from vcmc.audit.log import AuditLog
from vcmc.config import ROOT
from vcmc.memo.llm import MockGoodLLM, MockLyingLLM
from vcmc.memo.pipeline import build_ledger, run_memo
from vcmc.memo.redteam import OPERATORS, is_contaminated, mutate
from vcmc.memo.schema import Memo
from vcmc.memo.template import template_memo
from vcmc.memo.verifier import verify

warnings.filterwarnings("ignore")


def main():
    cases = [json.load(open(p)) for p in sorted(glob.glob(str(ROOT / "data" / "sample_cases" / "*.json")))]
    built = {c["case_id"]: build_ledger(c) for c in cases}
    # A. red team
    per_op = defaultdict(lambda: {"n": 0, "detected": 0, "expected_check_fired": 0, "checks": defaultdict(int)})
    n_total = 0
    for c in cases:
        L, _ = built[c["case_id"]]
        clean = template_memo(L)
        for op, (expected, _) in OPERATORS.items():
            for seed in range(3):
                bad = mutate(clean, L, op, seed)
                if bad is None or not is_contaminated(bad, L, clean) and op != "drop_section":
                    continue
                rep = verify(bad, L)
                d = per_op[op]
                d["n"] += 1
                n_total += 1
                d["detected"] += int(not rep.passed)
                d["expected_check_fired"] += int(expected in rep.checks_failed()) if expected else 0
                for ch in rep.checks_failed():
                    d["checks"][ch] += 1
    redteam = {op: {"expected_check": OPERATORS[op][0], "n": d["n"], "detection_rate": d["detected"] / d["n"],
                    "expected_check_rate": (d["expected_check_fired"] / d["n"]) if OPERATORS[op][0] else None,
                    "checks_fired": dict(d["checks"])} for op, d in per_op.items()}
    covered = [v for v in redteam.values() if v["expected_check"]]
    gaps = {k: v for k, v in redteam.items() if not v["expected_check"]}
    # B. false rejects
    clean_runs, rejects = 0, []
    for c in cases:
        L, _ = built[c["case_id"]]
        memos = [template_memo(L)] + [Memo.from_json(MockGoodLLM(seed).write(L)) for seed in range(20)]
        for i, m in enumerate(memos):
            clean_runs += 1
            rep = verify(m, L)
            if not rep.passed:
                rejects.append({"case": c["case_id"], "variant": i, "why": rep.feedback()})
    # C. pipeline simulation
    log = AuditLog(tempfile.mktemp(suffix=".jsonl"))
    sims = []
    for c in cases:
        L, extra = built[c["case_id"]]
        clean = template_memo(L)
        for seed in range(20):
            w = MockLyingLLM(p=0.8, seed=seed * 7 + len(c["case_id"]))
            first = Memo.from_json(MockLyingLLM(p=0.8, seed=seed * 7 + len(c["case_id"])).write(L))
            res = run_memo(c, writer=w, audit=log, prebuilt=(L, extra))
            sims.append({"first_draft_contaminated": is_contaminated(first, L, clean),
                         "released_contaminated": is_contaminated(res.memo, L, clean),
                         "attempts": len(res.attempts), "first_pass": res.attempts[0]["passed"],
                         "fallback": res.fallback_used})
    sim = {"n_runs": len(sims), "p_corrupt_first_attempt": 0.8,
           "memo_contamination_before_verifier": float(np.mean([s["first_draft_contaminated"] for s in sims])),
           "memo_contamination_released": float(np.mean([s["released_contaminated"] for s in sims])),
           "first_pass_rate": float(np.mean([s["first_pass"] for s in sims])),
           "mean_attempts": float(np.mean([s["attempts"] for s in sims])),
           "fallback_rate": float(np.mean([s["fallback"] for s in sims])),
           "audit_chain_ok": log.verify()[0], "audit_records": len(log.records())}
    out = {"n_cases": len(cases), "n_corrupted_memos": n_total,
           "detection_rate_covered_operators": float(np.average([v["detection_rate"] for v in covered],
                                                                weights=[v["n"] for v in covered])),
           "expected_check_rate_covered": float(np.average([v["expected_check_rate"] for v in covered],
                                                           weights=[v["n"] for v in covered])),
           "known_gaps": gaps, "redteam_by_operator": redteam,
           "false_reject": {"n_clean": clean_runs, "n_rejected": len(rejects), "rate": len(rejects) / clean_runs,
                            "examples": rejects[:5]},
           "pipeline_simulation_mock_lying": sim}
    (ROOT / "reports" / "week5_memo.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "redteam_by_operator"}, indent=1, ensure_ascii=False)[:3000])
    for op, v in redteam.items():
        print(f"{op:20s} n={v['n']:3d} detect={v['detection_rate']:.2f} expected={v['expected_check']} "
              f"fired={v['expected_check_rate']}")


if __name__ == "__main__":
    main()
