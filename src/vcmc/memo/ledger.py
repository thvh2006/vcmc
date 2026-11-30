"""Fact ledger: the ONLY source of numbers and citations a memo may use (plan §3.1, §19)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from vcmc.rag.answer import best_quote
from vcmc.rag.parse import Chunk, resolve_citation
from vcmc.tools.facts import Fact, ToolResult


@dataclass(frozen=True)
class LedgerCitation:
    id: str
    chunk_id: str
    label: str
    quote: str
    doc_status: str
    status_note: str
    purpose: str = ""
    language: str = "vi"


@dataclass
class FactLedger:
    case_id: str
    facts: dict[str, Fact] = field(default_factory=dict)
    citations: dict[str, LedgerCitation] = field(default_factory=dict)
    chunks: dict[str, Chunk] = field(default_factory=dict)      # chunk_id -> chunk text, for quote checks

    def add_fact(self, f: Fact) -> None:
        if f.id in self.facts and self.facts[f.id] != f:
            raise ValueError(f"conflicting fact {f.id}")
        self.facts[f.id] = f

    def add_result(self, r: ToolResult) -> None:
        for f in r.facts:
            self.add_fact(f)

    def add_citation(self, cid: str, chunk: Chunk, query: str, purpose: str = "", must_contain: str | None = None
                     ) -> None:
        self.chunks[chunk.id] = chunk
        quote = best_quote(chunk, query)
        if must_contain:
            line = next((ln.strip() for ln in chunk.text.splitlines() if must_contain in ln), None)
            quote = line or quote
        self.citations[cid] = LedgerCitation(cid, chunk.id, chunk.label, quote,
                                             chunk.meta.get("status", ""), chunk.meta.get("status_note", ""),
                                             purpose, chunk.meta.get("language") or "vi")

    def cite_tool(self, cid: str, chunk_ref: str, by_id: dict[str, Chunk], query: str, purpose: str = "",
                  must_contain: str | None = None) -> bool:
        ch = resolve_citation(chunk_ref, by_id)
        if ch is None:
            return False
        self.add_citation(cid, ch, query, purpose, must_contain)
        return True

    def digest(self) -> str:
        body = {"facts": {k: v.as_dict() for k, v in sorted(self.facts.items())},
                "citations": {k: v.__dict__ for k, v in sorted(self.citations.items())}}
        return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def prompt_view(self) -> dict:
        """What the LLM sees: ids, meaning, rendered value. Never raw borrower data."""
        return {"facts": [{"id": f.id, "meaning": f.description, "value_as_rendered": f.render(),
                           "synthetic": f.synthetic} for f in self.facts.values()],
                "citations": [{"id": c.id, "source": c.label, "purpose": c.purpose, "quote": c.quote,
                               "document_status": c.doc_status} for c in self.citations.values()]}
