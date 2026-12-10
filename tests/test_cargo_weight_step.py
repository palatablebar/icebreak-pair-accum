"""Unit tests for cargo_weight_step micro-batch accumulation, clipping, decay, and isolation."""

from __future__ import annotations

import math
import unittest

from icebreak_pair_accum.cargo_weight_step import (
    CargoWeightStepper,
    MicroStepConfig,
    VersionGuardError,
    config_from_rule,
)
from icebreak_pair_accum.convoy_rank_merge import CorridorAccumulator, ShardAccumulator
from icebreak_pair_accum.convoy_rank_merge.schemas import FIXED_SCALE
from icebreak_pair_accum.polar_epoch_store import DEFAULT_INITIAL_RULE, PolarEpochRule


def _shard(
    epoch_id: str,
    active: int,
    grads: tuple[float, float, float, float],
    corridor: str = "ross_east",
) -> ShardAccumulator:
    scaled = tuple(int(round(g * FIXED_SCALE)) for g in grads)
    return ShardAccumulator(
        epoch_id=epoch_id,
        corridors={
            corridor: CorridorAccumulator(
                corridor=corridor,
                anchor_kpa=1_000_000_000.0,
                active_count=active,
                scaled_grad_sums=(scaled[0], scaled[1], scaled[2], scaled[3]),
            )
        },
    )


class TestCargoWeightStep(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MicroStepConfig(
            epoch_id="polar-ep-001",
            learning_rate=0.1,
            max_grad_norm=2.0,
            decay_rate=0.9,
        )

    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        s_full = CargoWeightStepper(self.cfg)
        s_micro = CargoWeightStepper(self.cfg)

        g_a = (0.4, -0.2, 0.3, 0.1)
        g_b = (0.6, 0.5, -0.1, 0.2)
        g_total = tuple(a + b for a, b in zip(g_a, g_b))

        s_full.accumulate_shard(_shard("polar-ep-001", 5, g_total))  # type: ignore[arg-type]
        res_full = s_full.flush_step()

        s_micro.accumulate_shard(_shard("polar-ep-001", 2, g_a))
        s_micro.accumulate_shard(_shard("polar-ep-001", 3, g_b))
        res_micro = s_micro.flush_step()

        self.assertEqual(res_full.active_samples, res_micro.active_samples)
        for w1, w2 in zip(res_full.updated_weights, res_micro.updated_weights):
            self.assertAlmostEqual(w1, w2, places=12)

    def test_l2_norm_clipping_caps_extreme_gradient(self) -> None:
        stepper = CargoWeightStepper(self.cfg)
        stepper.accumulate_shard(_shard("polar-ep-001", 1, (30.0, 40.0, 0.0, 0.0)))
        res = stepper.flush_step()
        self.assertTrue(res.applied)
        self.assertAlmostEqual(res.raw_grad_norm, 50.0, places=9)
        self.assertAlmostEqual(res.clipped_grad_norm, 2.0, places=9)

    def test_learning_rate_decay_schedule_advances_per_step(self) -> None:
        stepper = CargoWeightStepper(self.cfg)
        stepper.accumulate_shard(_shard("polar-ep-001", 1, (0.2, 0.0, 0.0, 0.0)))
        r1 = stepper.flush_step()
        stepper.accumulate_shard(_shard("polar-ep-001", 1, (0.2, 0.0, 0.0, 0.0)))
        r2 = stepper.flush_step()
        self.assertAlmostEqual(r1.effective_lr, 0.1, places=12)
        self.assertAlmostEqual(r2.effective_lr, 0.09, places=12)

    def test_cross_epoch_shard_raises_version_guard_error(self) -> None:
        stepper = CargoWeightStepper(self.cfg)
        with self.assertRaises(VersionGuardError):
            stepper.accumulate_shard(_shard("polar-ep-999", 2, (0.1, 0.1, 0.1, 0.1)))

    def test_switch_epoch_clears_stale_pending_accumulator(self) -> None:
        stepper = CargoWeightStepper(config_from_rule(DEFAULT_INITIAL_RULE))
        stepper.accumulate_shard(_shard(DEFAULT_INITIAL_RULE.epoch_id, 4, (1.0, 1.0, 1.0, 1.0)))
        self.assertEqual(stepper.state().pending_active_count, 4)

        next_rule = PolarEpochRule(
            epoch_id="polar-ep-002",
            version=2,
            watermark_ts=DEFAULT_INITIAL_RULE.watermark_ts + 300,
            baseline_resistance_kpa=DEFAULT_INITIAL_RULE.baseline_resistance_kpa,
            max_drift_kpa=380.0,
            temperature=1.1,
            learning_rate=0.05,
            max_grad_norm=1.5,
            decay_rate=0.95,
        )
        summary = stepper.switch_epoch(next_rule, restored_weights=(0.25, 0.25, 0.25, 0.25), restored_step_count=3)
        self.assertEqual(summary.cleared_pending_samples, 4)
        self.assertEqual(summary.cleared_pending_micro_batches, 1)
        self.assertEqual(stepper.state().pending_active_count, 0)
        self.assertEqual(stepper.weights, (0.25, 0.25, 0.25, 0.25))
        self.assertEqual(stepper.step_count, 3)

    def test_empty_or_zero_active_flush_is_noop(self) -> None:
        stepper = CargoWeightStepper(self.cfg)
        stepper.accumulate_shard(_shard("polar-ep-001", 0, (0.0, 0.0, 0.0, 0.0)))
        res = stepper.flush_step()
        self.assertFalse(res.applied)
        self.assertEqual(res.step_count, 0)
        self.assertEqual(res.updated_weights, self.cfg.initial_weights)

    def test_retract_scaled_grads_removes_pending_contribution(self) -> None:
        stepper = CargoWeightStepper(self.cfg)
        s1 = _shard("polar-ep-001", 2, (0.4, 0.2, 0.0, 0.0))
        s2 = _shard("polar-ep-001", 2, (0.8, 0.6, 0.0, 0.0))
        stepper.accumulate_shard(s1)
        stepper.accumulate_shard(s2)
        stepper.retract_scaled_grads("polar-ep-001", 2, s2.total_scaled_grad_sums)
        res = stepper.flush_step()
        self.assertEqual(res.active_samples, 2)
        self.assertTrue(math.isclose(res.mean_gradient[0], 0.2, rel_tol=0.0, abs_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
