"""Schemas for 5-mode parity verification, fault replay, and memory/throughput benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParityCheckResult:
    """Comparison across single, micro, full, shuffled, sharded, and padded execution modes."""

    all_passed: bool
    max_weight_delta: float
    max_moment_delta: float
    max_priority_delta: float
    padded_delta: float
    modes_checked: tuple[str, ...]
    active_legs: int
    quarantined_legs: int
    future_leaked_legs: int
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["modes_checked"] = list(self.modes_checked)
        return data


@dataclass(frozen=True)
class BenchReport:
    """Throughput, P95 latency, and tracemalloc peak memory benchmark metrics."""

    total_items: int
    batches: int
    elapsed_seconds: float
    items_per_second: float
    p95_batch_ms: float
    peak_memory_bytes: int
    bytes_per_item: float
    active_corridors: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "batches": self.batches,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "items_per_second": round(self.items_per_second, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_memory_bytes": self.peak_memory_bytes,
            "bytes_per_item": round(self.bytes_per_item, 2),
            "active_corridors": self.active_corridors,
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Combined parity, optimistic-lock, idempotency, retraction, and rollback fault report."""

    all_passed: bool
    parity_passed: bool
    optimistic_lock_caught: bool
    idempotent_replay_verified: bool
    retraction_exact_delta: float
    rollback_cleared_pending: int
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
