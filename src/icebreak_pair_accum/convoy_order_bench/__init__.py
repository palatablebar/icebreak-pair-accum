"""Public facade for 5-mode convoy parity verification, fault replay, and benchmarks."""

from .facade import ConvoyOrderBench
from .schemas import BenchReport, FaultReplayReport, ParityCheckResult

__all__ = [
    "BenchReport",
    "ConvoyOrderBench",
    "FaultReplayReport",
    "ParityCheckResult",
]
