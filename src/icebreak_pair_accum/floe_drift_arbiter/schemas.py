"""Schemas for polar floe drift monitoring, outlier quarantine, and safe ranking weights."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ArbiterConfig:
    """Epoch-governed floe drift quarantine and temperature scaling parameters."""

    epoch_id: str
    max_drift_kpa: float = 420.0
    temperature: float = 1.25
    underflow_floor: float = -700.0
    drift_warn_ratio: float = 0.85


@dataclass(frozen=True)
class FloeWeightDecision:
    """Per-leg arbitration verdict carrying safe normalized weight and reroute signal."""

    canonical_key: tuple[str, int, str]
    corridor: str
    is_eligible: bool
    quarantined: bool
    quarantine_reason: str | None
    scaled_logit: float
    group_weight: float
    reroute_recommended: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_key": list(self.canonical_key),
            "corridor": self.corridor,
            "is_eligible": self.is_eligible,
            "quarantined": self.quarantined,
            "quarantine_reason": self.quarantine_reason,
            "scaled_logit": self.scaled_logit,
            "group_weight": self.group_weight,
            "reroute_recommended": self.reroute_recommended,
        }


@dataclass(frozen=True)
class DriftAuditReport:
    """Batch arbitration result summarizing isolated outlier legs and corridor weight sums."""

    epoch_id: str
    decisions: tuple[FloeWeightDecision, ...]
    eligible_count: int
    quarantined_count: int
    masked_count: int
    corridor_max_logits: dict[str, float] = field(default_factory=dict)
    corridor_weight_sums: dict[str, float] = field(default_factory=dict)
    quarantine_breakdown: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "eligible_count": self.eligible_count,
            "quarantined_count": self.quarantined_count,
            "masked_count": self.masked_count,
            "corridor_max_logits": dict(self.corridor_max_logits),
            "corridor_weight_sums": dict(self.corridor_weight_sums),
            "quarantine_breakdown": dict(self.quarantine_breakdown),
        }
