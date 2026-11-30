"""Decision bands from cost logic (plan §3.3, §18.8, §18.10).

Per unit of exposure, a loan earns m if it performs and loses LGD if it defaults:
    E[profit] = (1 - PD) * m - PD * LGD  >= 0   <=>   PD <= PD* = m / (m + LGD)
Bands:
    DECLINE  if PD_low  >= PD*                      (even the optimistic PD is unprofitable)
    APPROVE  if PD_high <  approve_ratio * PD*      (comfortably profitable, even pessimistically)
    REFER    otherwise, including whenever the PD interval crosses PD* (model is unsure)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

APPROVE, REFER, DECLINE = "approve", "refer", "decline"
ORDER = {APPROVE: 0, REFER: 1, DECLINE: 2}


@dataclass(frozen=True)
class BandParams:
    net_margin: float
    lgd: float
    approve_ratio: float

    @property
    def pd_star(self) -> float:
        return self.net_margin / (self.net_margin + self.lgd)

    @property
    def approve_below(self) -> float:
        return self.approve_ratio * self.pd_star

    def as_dict(self) -> dict:
        return {**asdict(self), "pd_star": self.pd_star, "approve_below": self.approve_below}


def params_from_config(cfg: dict, scenario: str | None = None) -> BandParams:
    d = cfg["decision"]
    s = d["scenarios"][scenario or d["scenario"]]
    return BandParams(float(s["net_margin"]), float(s["lgd"]), float(s["approve_ratio"]))


def band(pd: float, params: BandParams, pd_low: float | None = None, pd_high: float | None = None) -> dict:
    if not 0 <= pd <= 1:
        raise ValueError("pd must be in [0, 1]")
    lo = pd if pd_low is None else pd_low
    hi = pd if pd_high is None else pd_high
    if not lo <= pd <= hi:
        raise ValueError("need pd_low <= pd <= pd_high")
    crosses = lo < params.pd_star <= hi
    if lo >= params.pd_star:
        b, reason = DECLINE, "pd_low_at_or_above_breakeven"
    elif hi < params.approve_below:
        b, reason = APPROVE, "pd_high_below_approve_threshold"
    else:
        b, reason = REFER, "interval_crosses_breakeven" if crosses else "pd_between_thresholds"
    return {"band": b, "reason": reason, "pd": pd, "pd_low": lo, "pd_high": hi,
            "pd_star": params.pd_star, "approve_below": params.approve_below,
            "pd_vs_breakeven": "above" if pd >= params.pd_star else "below",
            "interval_crosses_breakeven": bool(crosses)}


def tighten(current: str, target: str) -> str:
    """Return the stricter of two bands."""
    return current if ORDER[current] >= ORDER[target] else target
