"""Schemas for Phase-2 dynamic mixed-length multi-corridor bucket packing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from icebreak_pair_accum.packice_leg_intake.schemas import EvaluatedLeg


PACKING_MODE_MIXED = "mixed"
PACKING_MODE_CORRIDOR_ISOLATED = "corridor_isolated"
SUPPORTED_PACKING_MODES = (PACKING_MODE_MIXED, PACKING_MODE_CORRIDOR_ISOLATED)


class PackingError(ValueError):
    """Raised when an unsupported bucket packing mode or plan is requested."""


@dataclass(frozen=True)
class CorridorPack:
    """One deterministically ordered corridor sub-batch carved out of a filtered batch.

    The pack reuses already-evaluated legs instead of rebuilding a filtered batch, so planning
    adds no digest or hashing cost on the hot path.
    """

    corridor: str
    legs: tuple[EvaluatedLeg, ...]
    active_count: int
    masked_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor": self.corridor,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "leg_count": len(self.legs),
        }


@dataclass(frozen=True)
class PackingPlan:
    """Result of planning how a mixed-length multi-corridor batch is packed for reduction."""

    packing_mode: str
    corridor_packs: tuple[CorridorPack, ...]
    active_count: int
    masked_count: int
    corridor_count: int

    @property
    def pack_count(self) -> int:
        return len(self.corridor_packs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "packing_mode": self.packing_mode,
            "pack_count": self.pack_count,
            "corridor_count": self.corridor_count,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "corridor_packs": [pack.to_dict() for pack in self.corridor_packs],
        }


@dataclass(frozen=True)
class CorridorRankingEntry:
    """Deterministic per-corridor ranking row; isolated legs always carry zero weight."""

    rank: int
    canonical_key: tuple[str, int, str]
    vessel_id: str
    group_weight: float
    raw_rank_logit: float
    status: str
    isolation_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "canonical_key": list(self.canonical_key),
            "vessel_id": self.vessel_id,
            "group_weight": round(self.group_weight, 12),
            "raw_rank_logit": self.raw_rank_logit,
            "status": self.status,
            "isolation_reason": self.isolation_reason,
        }


@dataclass(frozen=True)
class CorridorRanking:
    """Full ranking ledger for one corridor, keeping isolated rows away from active ranks."""

    corridor: str
    active_rank_count: int
    isolated_count: int
    weight_sum: float
    entries: tuple[CorridorRankingEntry, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor": self.corridor,
            "active_rank_count": self.active_rank_count,
            "isolated_count": self.isolated_count,
            "weight_sum": round(self.weight_sum, 12),
            "entries": [entry.to_dict() for entry in self.entries],
        }
