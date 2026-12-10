"""Public facade for micro-batch gradient accumulation, clipping, and epoch isolation."""

from .facade import CargoWeightStepper, config_from_rule
from .schemas import (
    DEFAULT_RANK_WEIGHTS,
    MicroStepConfig,
    StepUpdateResult,
    VersionGuardError,
    VersionSwitchSummary,
    WeightVectorState,
)

__all__ = [
    "CargoWeightStepper",
    "DEFAULT_RANK_WEIGHTS",
    "MicroStepConfig",
    "StepUpdateResult",
    "VersionGuardError",
    "VersionSwitchSummary",
    "WeightVectorState",
    "config_from_rule",
]
