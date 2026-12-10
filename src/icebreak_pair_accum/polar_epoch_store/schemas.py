"""Schemas and error types for SQLite WAL polar epoch and checkpoint persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class StoreError(RuntimeError):
    """Base error for polar epoch store persistence failures."""


class VersionConflictError(StoreError):
    """Raised when optimistic locking detects a stale epoch version or checkpoint revision."""


class EpochNotFoundError(StoreError):
    """Raised when a requested epoch rule version does not exist in storage."""


@dataclass(frozen=True)
class PolarEpochRule:
    """Versioned ice-class convoy pairing rule propagated to downstream modules."""

    epoch_id: str
    version: int
    watermark_ts: int
    baseline_resistance_kpa: float
    max_drift_kpa: float
    temperature: float
    learning_rate: float
    max_grad_norm: float
    decay_rate: float
    is_active: bool = True
    mode: str = "primary"
    parent_epoch_id: str | None = None
    activation_reason: str = "bootstrap"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConvoyCommitRecord:
    """Idempotent audit record for a committed or retracted convoy candidate batch."""

    batch_key: str
    epoch_id: str
    active_digest: str
    active_count: int
    masked_count: int
    quarantined_count: int
    future_leaked_count: int
    retracted: bool
    retract_reason: str | None
    committed_ts: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EscortCheckpoint:
    """Persisted checkpoint capturing ranking weights and corridor reduction digests."""

    revision: int
    epoch_id: str
    step_count: int
    weights: tuple[float, ...]
    corridor_stats: dict[str, dict[str, Any]]
    corridor_digest: str
    checkpoint_digest: str
    created_ts: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class StoreSnapshot:
    """Consolidated audit snapshot of active epoch, latest checkpoint, and recent commits."""

    active_epoch: PolarEpochRule
    latest_checkpoint: EscortCheckpoint | None
    epochs: tuple[PolarEpochRule, ...]
    recent_commits: tuple[ConvoyCommitRecord, ...]
    retracted_count: int
