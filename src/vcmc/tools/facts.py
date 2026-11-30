"""Facts: the only interface between deterministic tools and the LLM (plan §3.1, §4b.2)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

UNITS = {"probability", "ratio", "money_usd_k", "count", "days", "label", "text", "logit", "percent_rate", "year"}


@dataclass(frozen=True)
class Fact:
    id: str
    value: object
    unit: str
    source_tool: str
    tool_version: str
    description: str = ""
    synthetic: bool = False

    def __post_init__(self):
        if self.unit not in UNITS:
            raise ValueError(f"unknown unit {self.unit}")

    def render(self) -> str:
        return format_value(self.value, self.unit)

    def as_dict(self) -> dict:
        return asdict(self)


def format_value(v, unit: str) -> str:
    """The single formatting rule set. Verifier and renderer both use it."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if unit == "probability":
        return f"{100 * float(v):.2f}%"
    if unit == "percent_rate":
        return f"{100 * float(v):.2f}%"
    if unit == "ratio":
        return f"{float(v):.2f}"
    if unit == "logit":
        return f"{float(v):+.2f}"
    if unit == "money_usd_k":
        return f"USD {float(v):,.0f}k"
    if unit in ("count", "days", "year"):
        return f"{int(v)}"
    return str(v)


@dataclass
class ToolResult:
    tool: str
    facts: list[Fact] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)   # chunk ids of the legal provisions applied
    details: dict = field(default_factory=dict)

    def fact(self, fid: str) -> Fact:
        return next(f for f in self.facts if f.id == fid)
