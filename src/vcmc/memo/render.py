"""Renderer: replaces placeholders with ledger values. Synthetic facts are tagged inline."""
from __future__ import annotations

from vcmc.memo.ledger import FactLedger
from vcmc.memo.schema import PH, Memo, Sentence

TITLES = {"borrower_summary": "Borrower summary", "pd_and_drivers": "PD and drivers",
          "decision_band": "Decision band", "policy_checks": "Policy checks", "risks": "Risks",
          "conditions": "Conditions", "open_items": "Open items"}


def render_sentence(s: Sentence, ledger: FactLedger) -> str:
    def sub(m):
        kind, key = m.group(1), m.group(2)
        if kind == "F":
            f = ledger.facts[key]
            v = f.render().replace("_", " ") if f.unit == "label" else f.render()
            return f"{v} (SYNTHETIC)" if f.synthetic else v
        c = ledger.citations[key]
        return f"[{c.label}]"
    return PH.sub(sub, s.template)


def render_memo(memo: Memo, ledger: FactLedger) -> str:
    out = []
    for sec in memo.sections:
        out.append(f"## {TITLES.get(sec.name, sec.name)}")
        out.append(" ".join(render_sentence(s, ledger) for s in sec.sentences))
        out.append("")
    used = {c for _, s in memo.all_sentences() for c in s.citation_ids}
    if used:
        out.append("## Sources")
        for cid in sorted(used):
            c = ledger.citations[cid]
            note = f" — {c.status_note}" if c.doc_status in ("superseded", "sample", "amended_partially") else ""
            lang = " (original Vietnamese text)" if c.language == "vi" else ""
            quote = " ".join(c.quote.split())
            out.append(f"- [{c.label}] “{quote}”{lang}{note}")
    return "\n".join(out).strip() + "\n"
