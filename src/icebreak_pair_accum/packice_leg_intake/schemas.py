"""Schemas for polar icebreaker convoy leg intake and causal filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class IntakeError(ValueError):
    """Raised when an incoming convoy leg payload violates contract constraints."""


@dataclass(frozen=True)
class LegCandidate:
    """Single candidate icebreaker supply leg in a convoy scheduling batch."""

    voyage_id: str
    leg_seq: int
    vessel_id: str
    corridor: str
    observed_ts: int
    ice_resistance_kpa: float
    hull_class_score: float
    available_tonnage: float
    floe_drift_kpa: float
    raw_rank_logit: float
    target_priority: float
    ice_locked: bool = False
    is_padding: bool = False

    @property
    def canonical_key(self) -> tuple[str, int, str]:
        return (self.voyage_id, self.leg_seq, self.vessel_id)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LegCandidate:
        required = (
            "voyage_id",
            "leg_seq",
            "vessel_id",
            "corridor",
            "observed_ts",
            "ice_resistance_kpa",
            "hull_class_score",
            "available_tonnage",
            "floe_drift_kpa",
            "raw_rank_logit",
            "target_priority",
        )
        missing = [k for k in required if k not in payload]
        if missing:
            raise IntakeError(f"Missing required leg fields: {', '.join(missing)}")
        try:
            voyage_id = str(payload["voyage_id"]).strip()
            vessel_id = str(payload["vessel_id"]).strip()
            corridor = str(payload["corridor"]).strip()
            if not voyage_id or not vessel_id or not corridor:
                raise IntakeError("voyage_id, vessel_id, and corridor must be non-empty")
            return cls(
                voyage_id=voyage_id,
                leg_seq=int(payload["leg_seq"]),
                vessel_id=vessel_id,
                corridor=corridor,
                observed_ts=int(payload["observed_ts"]),
                ice_resistance_kpa=float(payload["ice_resistance_kpa"]),
                hull_class_score=float(payload["hull_class_score"]),
                available_tonnage=float(payload["available_tonnage"]),
                floe_drift_kpa=float(payload["floe_drift_kpa"]),
                raw_rank_logit=float(payload["raw_rank_logit"]),
                target_priority=float(payload["target_priority"]),
                ice_locked=bool(payload.get("ice_locked", False)),
                is_padding=bool(payload.get("is_padding", False)),
            )
        except IntakeError:
            raise
        except (TypeError, ValueError) as exc:
            raise IntakeError(f"Invalid leg field value: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "voyage_id": self.voyage_id,
            "leg_seq": self.leg_seq,
            "vessel_id": self.vessel_id,
            "corridor": self.corridor,
            "observed_ts": self.observed_ts,
            "ice_resistance_kpa": self.ice_resistance_kpa,
            "hull_class_score": self.hull_class_score,
            "available_tonnage": self.available_tonnage,
            "floe_drift_kpa": self.floe_drift_kpa,
            "raw_rank_logit": self.raw_rank_logit,
            "target_priority": self.target_priority,
            "ice_locked": self.ice_locked,
            "is_padding": self.is_padding,
        }


@dataclass(frozen=True)
class IntakePolicy:
    """Epoch-governed intake policy enforcing causal watermark and sentinel masks."""

    epoch_id: str
    watermark_ts: int
    min_tonnage: float = 1e-6
    sentinel_resistance_floor: float = 0.0
    bucket_packing_hint: str = "canonical"


@dataclass(frozen=True)
class EvaluatedLeg:
    """Intake-evaluated leg carrying deterministic mask and canonical key."""

    candidate: LegCandidate
    is_masked: bool
    mask_reason: str | None
    canonical_key: tuple[str, int, str]


@dataclass(frozen=True)
class IntakeMaskSummary:
    """Diagnostic counters for causal watermark and mask filtering."""

    total_received: int
    active_count: int
    masked_count: int
    future_leaked_count: int
    mask_breakdown: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_received": self.total_received,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "future_leaked_count": self.future_leaked_count,
            "mask_breakdown": dict(self.mask_breakdown),
        }


@dataclass(frozen=True)
class FilteredLegBatch:
    """Canonically ordered convoy leg batch ready for alignment and arbitration."""

    epoch_id: str
    watermark_ts: int
    legs: tuple[EvaluatedLeg, ...]
    summary: IntakeMaskSummary
    active_digest: str
