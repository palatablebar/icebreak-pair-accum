"""Public facade for SQLite WAL polar epoch rules, commits, and escort checkpoints."""

from .facade import DEFAULT_INITIAL_RULE, PolarEpochStore
from .schemas import (
    ConvoyCommitRecord,
    EpochNotFoundError,
    EscortCheckpoint,
    PolarEpochRule,
    StoreError,
    StoreSnapshot,
    VersionConflictError,
)

__all__ = [
    "ConvoyCommitRecord",
    "DEFAULT_INITIAL_RULE",
    "EpochNotFoundError",
    "EscortCheckpoint",
    "PolarEpochRule",
    "PolarEpochStore",
    "StoreError",
    "StoreSnapshot",
    "VersionConflictError",
]
