"""Schemas for cargo ranking weight updates, gradient clipping, and version guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


DEFAULT_RANK_WEIGHTS: tuple[float, float, float, float] = (0.35, 0.30, 0.20, 0.15)


class VersionGuardError(RuntimeError):
    """Raised when a micro-batch gradient shard does not match the active epoch version."""


@dataclass(frozen=True)
class MicroStepConfig:
    """Optimizer schedule and clipping parameters bound to a single polar epoch."""

    epoch_id: str
    learning_rate: float = 0.08
    max_grad_norm: float = 2.5
    decay_rate: float = 0.96
    min_learning_rate: float = 1e-4
    initial_weights: tuple[float, float, float, float] = DEFAULT_RANK_WEIGHTS


@dataclass(frozen=True)
class WeightVectorState:
    """Read-only snapshot of current ranking weights and pending micro-batch accumulator."""

    epoch_id: str
    step_count: int
    weights: tuple[float, float, float, float]
    pending_active_count: int
    pending_micro_batches: int
    pending_scaled_grads: tuple[int, int, int, int]
    effective_learning_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "step_count": self.step_count,
            "weights": [round(w, 12) for w in self.weights],
            "pending_active_count": self.pending_active_count,
            "pending_micro_batches": self.pending_micro_batches,
            "effective_learning_rate": round(self.effective_learning_rate, 12),
        }


@dataclass(frozen=True)
class StepUpdateResult:
    """Outcome of flushing accumulated micro-batch gradients into a single optimizer step."""

    epoch_id: str
    applied: bool
    step_count: int
    active_samples: int
    raw_grad_norm: float
    clipped_grad_norm: float
    effective_lr: float
    mean_gradient: tuple[float, float, float, float]
    updated_weights: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "applied": self.applied,
            "step_count": self.step_count,
            "active_samples": self.active_samples,
            "raw_grad_norm": round(self.raw_grad_norm, 12),
            "clipped_grad_norm": round(self.clipped_grad_norm, 12),
            "effective_lr": round(self.effective_lr, 12),
            "mean_gradient": [round(g, 12) for g in self.mean_gradient],
            "updated_weights": [round(w, 12) for w in self.updated_weights],
        }


@dataclass(frozen=True)
class VersionSwitchSummary:
    """Audit record returned when switching or rolling back epochs clears stale gradients."""

    previous_epoch_id: str
    active_epoch_id: str
    cleared_pending_samples: int
    cleared_pending_micro_batches: int
    restored_step_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_epoch_id": self.previous_epoch_id,
            "active_epoch_id": self.active_epoch_id,
            "cleared_pending_samples": self.cleared_pending_samples,
            "cleared_pending_micro_batches": self.cleared_pending_micro_batches,
            "restored_step_count": self.restored_step_count,
        }
