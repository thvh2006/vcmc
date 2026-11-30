"""Human overrides with direction constraints (plan §8.3, §18.8). Every override is logged."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from vcmc.decision.bands import ORDER


class OverrideRejected(ValueError):
    pass


@dataclass
class Override:
    case_id: str
    from_band: str
    to_band: str
    user: str
    reason_code: str
    comment: str = ""
    at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def as_dict(self) -> dict:
        return asdict(self)


def validate(ov: Override, cfg: dict, hard_stop_hits: list[str]) -> None:
    d = cfg["decision"]
    if not ov.user.strip():
        raise OverrideRejected("override needs a user")
    if ov.reason_code not in d["override_reason_codes"]:
        raise OverrideRejected(f"unknown reason code {ov.reason_code}")
    allowed = d["override_matrix"].get(ov.from_band, [])
    if ov.to_band not in allowed:
        raise OverrideRejected(f"{ov.from_band} -> {ov.to_band} is not allowed (allowed: {allowed})")
    loosening = ORDER[ov.to_band] < ORDER[ov.from_band]
    if loosening and hard_stop_hits:
        raise OverrideRejected(f"hard stop blocks loosening: {hard_stop_hits}")
