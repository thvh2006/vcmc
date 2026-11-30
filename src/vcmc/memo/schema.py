"""Memo JSON schema. The LLM (or the template) writes sentences with placeholders, never raw numbers:
  {{F:<fact_id>}}  -> rendered fact value
  {{C:<citation_id>}} -> rendered source label, e.g. [Circular 31/2024, Art. 10(1)(c)]
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

SECTIONS = ["borrower_summary", "pd_and_drivers", "decision_band", "policy_checks", "risks", "conditions",
            "open_items"]
CLAIM_TYPES = ["numeric", "comparative", "qualitative", "regulatory", "recommendation", "connector"]
PH = re.compile(r"\{\{([FC]):([A-Za-z0-9_\-@]+)\}\}")


@dataclass
class Sentence:
    id: str
    claim_type: str
    template: str
    fact_refs: list[str] = field(default_factory=list)
    citation_ids: list[str] = field(default_factory=list)

    def placeholders(self, kind: str) -> list[str]:
        return [m.group(2) for m in PH.finditer(self.template) if m.group(1) == kind]


@dataclass
class Section:
    name: str
    sentences: list[Sentence] = field(default_factory=list)


@dataclass
class Memo:
    sections: list[Section]

    def all_sentences(self):
        for s in self.sections:
            for x in s.sentences:
                yield s.name, x

    def to_json(self) -> dict:
        return {"sections": [{"name": s.name, "sentences": [asdict(x) for x in s.sentences]} for s in self.sections]}

    @staticmethod
    def from_json(d: dict) -> Memo:
        secs = []
        for s in d.get("sections", []):
            secs.append(Section(s["name"], [Sentence(x["id"], x["claim_type"], x["template"],
                                                     list(x.get("fact_refs", [])), list(x.get("citation_ids", [])))
                                            for x in s.get("sentences", [])]))
        return Memo(secs)


JSON_SCHEMA = {
    "type": "object",
    "properties": {"sections": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "enum": SECTIONS},
            "sentences": {"type": "array", "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "claim_type": {"type": "string", "enum": CLAIM_TYPES},
                               "template": {"type": "string"},
                               "fact_refs": {"type": "array", "items": {"type": "string"}},
                               "citation_ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["id", "claim_type", "template", "fact_refs", "citation_ids"],
                "additionalProperties": False}}},
        "required": ["name", "sentences"], "additionalProperties": False}}},
    "required": ["sections"], "additionalProperties": False,
}
