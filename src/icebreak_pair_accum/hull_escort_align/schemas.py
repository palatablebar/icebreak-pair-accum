"""Schemas for anchor-shifted ice resistance moments and hull escort feature alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HullNormConfig:
    """Epoch-anchored normalization parameters for polar ice resistance and hull matching."""

    epoch_id: str
    baseline_resistance_kpa: float = 1_000_000_000.0
    resistance_scale_kpa: float = 50.0
    hull_class_ref: float = 5.0
    tonnage_scale_mt: float = 2500.0
    drift_scale_kpa: float = 200.0
    variance_eps: float = 1e-12


@dataclass(frozen=True)
class BucketMomentState:
    """Anchor-shifted first and second moments for a polar corridor bucket."""

    corridor: str
    active_count: int
    masked_count: int
    anchor_kpa: float
    sum_shifted_kpa: float
    sum_sq_shifted_kpa: float
    mean_kpa: float
    variance_kpa2: float
    std_kpa: float
    is_degenerate_zero_var: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "corridor": self.corridor,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "anchor_kpa": self.anchor_kpa,
            "mean_kpa": self.mean_kpa,
            "variance_kpa2": self.variance_kpa2,
            "std_kpa": self.std_kpa,
            "is_degenerate_zero_var": self.is_degenerate_zero_var,
        }


@dataclass(frozen=True)
class AlignedLegVector:
    """Normalized escort leg representation with zero-contribution isolation for masked legs."""

    canonical_key: tuple[str, int, str]
    corridor: str
    is_active: bool
    mask_reason: str | None
    shifted_resistance_kpa: float
    bucket_z_score: float
    feature_vector: tuple[float, float, float, float]
    raw_rank_logit: float
    floe_drift_kpa: float
    target_priority: float


@dataclass(frozen=True)
class AlignmentReport:
    """Batch alignment output containing per-leg feature vectors and corridor moment summaries."""

    epoch_id: str
    aligned_legs: tuple[AlignedLegVector, ...]
    corridor_moments: dict[str, BucketMomentState]
    total_active: int
    total_masked: int
