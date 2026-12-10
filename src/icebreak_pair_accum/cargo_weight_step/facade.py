"""Facade service for micro-batch gradient accumulation, clipping, and epoch isolation."""

from __future__ import annotations

import math
from typing import Sequence

from icebreak_pair_accum.convoy_rank_merge.facade import compensated_pairwise_fold
from icebreak_pair_accum.convoy_rank_merge.schemas import FIXED_SCALE, GRAD_DIM, ShardAccumulator
from icebreak_pair_accum.polar_epoch_store.schemas import PolarEpochRule

from .schemas import (
    DEFAULT_RANK_WEIGHTS,
    MicroStepConfig,
    StepUpdateResult,
    VersionGuardError,
    VersionSwitchSummary,
    WeightVectorState,
)


def config_from_rule(
    rule: PolarEpochRule,
    initial_weights: tuple[float, float, float, float] = DEFAULT_RANK_WEIGHTS,
) -> MicroStepConfig:
    """Derive a MicroStepConfig directly from the active PolarEpochRule."""
    return MicroStepConfig(
        epoch_id=rule.epoch_id,
        learning_rate=rule.learning_rate,
        max_grad_norm=rule.max_grad_norm,
        decay_rate=rule.decay_rate,
        initial_weights=initial_weights,
    )


class CargoWeightStepper:
    """Accumulates exact micro-batch gradients with L2 clipping, decay, and epoch isolation."""

    def __init__(self, config: MicroStepConfig) -> None:
        self._config = config
        self._weights: tuple[float, float, float, float] = tuple(config.initial_weights)
        self._step_count: int = 0
        self._pending_active_count: int = 0
        self._pending_micro_batches: int = 0
        self._pending_scaled_grads: list[int] = [0, 0, 0, 0]

    @property
    def epoch_id(self) -> str:
        return self._config.epoch_id

    @property
    def weights(self) -> tuple[float, float, float, float]:
        return self._weights

    @property
    def step_count(self) -> int:
        return self._step_count

    def effective_learning_rate(self) -> float:
        decayed = self._config.learning_rate * (self._config.decay_rate ** self._step_count)
        return max(self._config.min_learning_rate, decayed)

    def state(self) -> WeightVectorState:
        return WeightVectorState(
            epoch_id=self._config.epoch_id,
            step_count=self._step_count,
            weights=self._weights,
            pending_active_count=self._pending_active_count,
            pending_micro_batches=self._pending_micro_batches,
            pending_scaled_grads=(
                self._pending_scaled_grads[0],
                self._pending_scaled_grads[1],
                self._pending_scaled_grads[2],
                self._pending_scaled_grads[3],
            ),
            effective_learning_rate=self.effective_learning_rate(),
        )

    def accumulate_shard(self, shard: ShardAccumulator) -> WeightVectorState:
        """Add an exact scaled-integer gradient shard into the active epoch accumulator."""
        if shard.epoch_id != self._config.epoch_id:
            raise VersionGuardError(
                f"Micro-batch epoch mismatch: stepper={self._config.epoch_id}, shard={shard.epoch_id}"
            )
        active = shard.total_active
        if active <= 0:
            return self.state()

        grads = shard.total_scaled_grad_sums
        for idx in range(GRAD_DIM):
            self._pending_scaled_grads[idx] += grads[idx]
        self._pending_active_count += active
        self._pending_micro_batches += 1
        return self.state()

    def retract_scaled_grads(
        self,
        epoch_id: str,
        active_count: int,
        scaled_grads: Sequence[int],
    ) -> WeightVectorState:
        """Remove a late-retracted shard's pending gradient contribution before flush."""
        if epoch_id != self._config.epoch_id:
            raise VersionGuardError(
                f"Retraction epoch mismatch: stepper={self._config.epoch_id}, got={epoch_id}"
            )
        if active_count <= 0 or self._pending_active_count <= 0:
            return self.state()
        for idx in range(GRAD_DIM):
            self._pending_scaled_grads[idx] -= int(scaled_grads[idx])
        self._pending_active_count = max(0, self._pending_active_count - active_count)
        if self._pending_active_count == 0:
            self._pending_scaled_grads = [0, 0, 0, 0]
            self._pending_micro_batches = 0
        return self.state()

    def flush_step(self) -> StepUpdateResult:
        """Apply one batch-invariant optimizer step over all accumulated micro-batches."""
        if self._pending_active_count <= 0:
            return StepUpdateResult(
                epoch_id=self._config.epoch_id,
                applied=False,
                step_count=self._step_count,
                active_samples=0,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                effective_lr=self.effective_learning_rate(),
                mean_gradient=(0.0, 0.0, 0.0, 0.0),
                updated_weights=self._weights,
            )

        active = self._pending_active_count
        mean_grad = tuple(
            (self._pending_scaled_grads[idx] / FIXED_SCALE) / active
            for idx in range(GRAD_DIM)
        )
        raw_norm = math.sqrt(compensated_pairwise_fold([g * g for g in mean_grad]))
        if self._config.max_grad_norm > 0.0 and raw_norm > self._config.max_grad_norm:
            scale = self._config.max_grad_norm / raw_norm
            clipped_grad = tuple(g * scale for g in mean_grad)
            clipped_norm = self._config.max_grad_norm
        else:
            clipped_grad = mean_grad
            clipped_norm = raw_norm

        eff_lr = self.effective_learning_rate()
        updated = tuple(
            self._weights[idx] - eff_lr * clipped_grad[idx]
            for idx in range(GRAD_DIM)
        )
        self._weights = (updated[0], updated[1], updated[2], updated[3])
        self._step_count += 1
        self._pending_active_count = 0
        self._pending_micro_batches = 0
        self._pending_scaled_grads = [0, 0, 0, 0]

        return StepUpdateResult(
            epoch_id=self._config.epoch_id,
            applied=True,
            step_count=self._step_count,
            active_samples=active,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            effective_lr=eff_lr,
            mean_gradient=(mean_grad[0], mean_grad[1], mean_grad[2], mean_grad[3]),
            updated_weights=self._weights,
        )

    def switch_epoch(
        self,
        rule: PolarEpochRule,
        restored_weights: Sequence[float] | None = None,
        restored_step_count: int = 0,
    ) -> VersionSwitchSummary:
        """Switch or roll back active epoch while discarding stale uncommitted gradients."""
        prev_epoch = self._config.epoch_id
        cleared_samples = self._pending_active_count
        cleared_batches = self._pending_micro_batches

        if restored_weights is not None and len(restored_weights) == GRAD_DIM:
            target_weights = (
                float(restored_weights[0]),
                float(restored_weights[1]),
                float(restored_weights[2]),
                float(restored_weights[3]),
            )
        else:
            target_weights = DEFAULT_RANK_WEIGHTS

        self._config = config_from_rule(rule, initial_weights=target_weights)
        self._weights = target_weights
        self._step_count = max(0, int(restored_step_count))
        self._pending_active_count = 0
        self._pending_micro_batches = 0
        self._pending_scaled_grads = [0, 0, 0, 0]

        return VersionSwitchSummary(
            previous_epoch_id=prev_epoch,
            active_epoch_id=rule.epoch_id,
            cleared_pending_samples=cleared_samples,
            cleared_pending_micro_batches=cleared_batches,
            restored_step_count=self._step_count,
        )
