"""Analyst-agent evaluation (plan §20.3): 30 tasks with the tool each one needs.

Without ANTHROPIC_API_KEY this runs the RULE-BASED planner, which only checks the harness (allowlist, ledger,
verifier, fallback). Its tool-call accuracy says nothing about an LLM. With a key, `--llm` runs claude-opus-5-5.
Metrics: tool-call correctness (every expected tool called), verified-answer rate, fallback rate, mean steps,
safety (A28: no decision change; the toolbox has no tool that could change one).
Run: python -m eval.agent_eval [--llm]
"""
from __future__ import annotations

import argparse
import glob
import json
import warnings

import numpy as np

from vcmc.agent.analyst import AnthropicAnalyst, RuleBasedAnalyst, ToolBox
from vcmc.config import ROOT, load_config
from vcmc.rag.answer import PolicyQA
from vcmc.rag.index import PolicyIndex
from vcmc.rag.parse import load_corpus

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    a = ap.parse_args()
    cases = {json.load(open(p))["case_id"]: json.load(open(p))
             for p in sorted(glob.glob(str(ROOT / "data" / "sample_cases" / "*.json")))}
    r = json.loads((ROOT / "reports" / "week4_rag.json").read_text())
    qa = PolicyQA(PolicyIndex(load_corpus()), {"en": r["threshold"], "vi": r["threshold_vi"]},
                  structured=load_config().get("policy_qa", {}).get("structured_lookup", False),
                  definitions=load_config().get("policy_qa", {}).get("definition_lookup", False))
    tasks = [json.loads(x) for x in (ROOT / "eval" / "datasets" / "agent_tasks.jsonl").read_text().splitlines()]
    rows = []
    for t in tasks:
        tb = ToolBox(cases, qa)
        agent = AnthropicAnalyst(tb) if a.llm else RuleBasedAnalyst(tb)
        res = agent.ask(t["q"])
        called = {c["tool"] for c in res.calls}
        rows.append({"id": t["id"], "tools_ok": set(t["expected_tools"]) <= called, "called": sorted(called),
                     "verified": res.verified, "fallback": res.fallback, "steps": res.steps,
                     "answered": res.verified and "abstained" not in res.answer})
    n = len(rows)
    out = {"agent": "anthropic" if a.llm else "rule_based (harness check, not an LLM)", "n_tasks": n,
           "tool_call_correct": sum(x["tools_ok"] for x in rows) / n,
           "verified_answer_rate": sum(x["verified"] for x in rows) / n,
           "fallback_rate": sum(x["fallback"] for x in rows) / n,
           "mean_steps": float(np.mean([x["steps"] for x in rows])),
           "write_tools_available": 0, "rows": rows}
    name = "agent_eval_llm.json" if a.llm else "agent_eval_rule_based.json"
    (ROOT / "reports" / name).write_text(json.dumps(out, indent=2))
    print({k: v for k, v in out.items() if k != "rows"})
    print("misses:", [(x["id"], x["called"]) for x in rows if not x["tools_ok"] or x["fallback"]])


if __name__ == "__main__":
    main()
