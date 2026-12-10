"""Public facade for batch-invariant convoy shard reduction and canonical pairwise tree folding."""

from .facade import ConvoyRankMerger, compensated_pairwise_fold
from .schemas import (
    CorridorAccumulator,
    LegContribution,
    MergedConvoyStat,
    RetractionDelta,
    ShardAccumulator,
)

__all__ = [
    "ConvoyRankMerger",
    "CorridorAccumulator",
    "LegContribution",
    "MergedConvoyStat",
    "RetractionDelta",
    "ShardAccumulator",
    "compensated_pairwise_fold",
]
