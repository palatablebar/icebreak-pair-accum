"""Unit tests for convoy_rank_merge 5-mode parity, pairwise folding, and retraction."""

from __future__ import annotations

import random
import unittest

from icebreak_pair_accum.convoy_rank_merge import ConvoyRankMerger, compensated_pairwise_fold
from icebreak_pair_accum.floe_drift_arbiter import ArbiterConfig, FloeDriftArbiter
from icebreak_pair_accum.hull_escort_align import HullEscortAligner, HullNormConfig
from icebreak_pair_accum.packice_leg_intake import IntakePolicy, LegCandidate, LegIntakeFacade


def _build_legs(count: int) -> list[LegCandidate]:
    base = 1_000_000_000.0
    return [
        LegCandidate(
            voyage_id=f"ANT-{i // 3:02d}",
            leg_seq=i,
            vessel_id=f"VES-{i % 4}",
            corridor="ross_east" if i % 2 == 0 else "prydz_bay",
            observed_ts=1_735_680_000 + i * 10,
            ice_resistance_kpa=base + (i - 4.5) * 2.25,
            hull_class_score=4.5 + (i % 4) * 0.8,
            available_tonnage=800.0 + i * 120.0,
            floe_drift_kpa=90.0 + i * 12.0,
            raw_rank_logit=1200.0 if i == 1 else (-1200.0 if i == 2 else (i - 5.0)),
            target_priority=0.2 + (i % 5) * 0.15,
        )
        for i in range(count)
    ]


class TestConvoyRankMerge(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = LegIntakeFacade()
        self.aligner = HullEscortAligner()
        self.arbiter = FloeDriftArbiter()
        self.merger = ConvoyRankMerger(self.arbiter)
        self.policy = IntakePolicy(epoch_id="ep-1", watermark_ts=1_735_689_600)
        self.norm_cfg = HullNormConfig(epoch_id="ep-1", baseline_resistance_kpa=1_000_000_000.0)
        self.arb_cfg = ArbiterConfig(epoch_id="ep-1", max_drift_kpa=420.0, temperature=1.25)
        self.weights = (0.35, 0.30, 0.20, 0.15)

    def _reduce_subset(self, subset: list[LegCandidate]):
        batch = self.intake.filter_and_order(subset, self.policy)
        align = self.aligner.align_batch(batch, self.norm_cfg)
        drift = self.arbiter.arbitrate_batch(batch, self.arb_cfg)
        contribs = self.merger.build_contributions(
            align, drift, self.weights, self.norm_cfg.baseline_resistance_kpa
        )
        return contribs, self.merger.reduce_contributions("ep-1", contribs)

    def test_compensated_pairwise_fold_precision(self) -> None:
        vals = [1e16] + [1.0] * 100 + [-1e16]
        self.assertAlmostEqual(compensated_pairwise_fold(vals), 100.0, places=9)

    def test_single_micro_full_shuffled_sharded_exact_parity(self) -> None:
        legs = _build_legs(12)
        _, full_acc = self._reduce_subset(legs)

        single_shards = [self._reduce_subset([leg])[1] for leg in legs]
        single_acc = self.merger.merge_shards(single_shards, "ep-1")

        micro_shards = [self._reduce_subset(legs[i : i + 3])[1] for i in range(0, len(legs), 3)]
        micro_acc = self.merger.merge_shards(micro_shards, "ep-1")

        shuffled = list(legs)
        random.Random(99).shuffle(shuffled)
        _, shuf_acc = self._reduce_subset(shuffled)

        split = self.intake.split_into_shards(legs, shard_count=4)
        part_shards = [self._reduce_subset(list(s))[1] for s in split]
        sharded_acc = self.merger.merge_shards(part_shards, "ep-1")

        full_stats = full_acc.to_stats_dict()
        for acc in (single_acc, micro_acc, shuf_acc, sharded_acc):
            self.assertEqual(acc.total_scaled_grad_sums, full_acc.total_scaled_grad_sums)
            stats = acc.to_stats_dict()
            for cor in full_stats:
                self.assertAlmostEqual(
                    stats[cor]["mean_resistance_kpa"],
                    full_stats[cor]["mean_resistance_kpa"],
                    places=12,
                )
                self.assertAlmostEqual(
                    stats[cor]["variance_kpa2"],
                    full_stats[cor]["variance_kpa2"],
                    places=12,
                )
                self.assertAlmostEqual(
                    stats[cor]["weighted_priority"],
                    full_stats[cor]["weighted_priority"],
                    places=12,
                )

    def test_late_shard_retraction_restores_exact_prior_state(self) -> None:
        legs = _build_legs(10)
        _, base_acc = self._reduce_subset(legs[:6])
        late_contribs, late_acc = self._reduce_subset(legs[6:])
        merged = self.merger.merge_shards((base_acc, late_acc), "ep-1")
        retracted, delta = self.merger.retract_contributions(merged, late_contribs)
        self.assertEqual(delta.retracted_active_count, 4)
        self.assertEqual(retracted.total_scaled_grad_sums, base_acc.total_scaled_grad_sums)
        base_stats = base_acc.to_stats_dict()
        ret_stats = retracted.to_stats_dict()
        for cor in base_stats:
            self.assertAlmostEqual(
                ret_stats[cor]["mean_resistance_kpa"],
                base_stats[cor]["mean_resistance_kpa"],
                places=12,
            )

    def test_cross_epoch_shard_merge_raises(self) -> None:
        legs = _build_legs(4)
        _, acc = self._reduce_subset(legs)
        with self.assertRaises(ValueError):
            self.merger.merge_shards((acc,), epoch_id="ep-other")

    def test_masked_and_quarantined_legs_contribute_zero_gradients(self) -> None:
        legs = _build_legs(4)
        extra = [
            LegCandidate(
                voyage_id="PAD-1",
                leg_seq=99,
                vessel_id="PAD",
                corridor="ross_east",
                observed_ts=1_735_680_000,
                ice_resistance_kpa=1_000_000_500.0,
                hull_class_score=1.0,
                available_tonnage=1000.0,
                floe_drift_kpa=900.0,
                raw_rank_logit=50.0,
                target_priority=1.0,
            ),
            LegCandidate(
                voyage_id="PAD-2",
                leg_seq=100,
                vessel_id="PAD",
                corridor="ross_east",
                observed_ts=1_735_680_000,
                ice_resistance_kpa=1_000_000_500.0,
                hull_class_score=1.0,
                available_tonnage=0.0,
                floe_drift_kpa=50.0,
                raw_rank_logit=50.0,
                target_priority=1.0,
                is_padding=True,
            ),
        ]
        _, clean_acc = self._reduce_subset(legs)
        _, noisy_acc = self._reduce_subset(legs + extra)
        self.assertEqual(clean_acc.total_scaled_grad_sums, noisy_acc.total_scaled_grad_sums)
        self.assertEqual(noisy_acc.total_quarantined, 1)
        self.assertEqual(noisy_acc.total_masked, 1)

    def test_retract_all_legs_resets_corridor_cleanly(self) -> None:
        legs = _build_legs(2)
        contribs, acc = self._reduce_subset(legs)
        retracted, delta = self.merger.retract_contributions(acc, contribs)
        self.assertEqual(delta.retracted_active_count, 2)
        self.assertEqual(retracted.total_active, 0)
        self.assertEqual(retracted.total_scaled_grad_sums, (0, 0, 0, 0))

    def test_empty_contributions_produces_empty_shard(self) -> None:
        acc = self.merger.reduce_contributions("ep-1", ())
        self.assertEqual(acc.total_active, 0)
        self.assertEqual(acc.to_stats_dict(), {})


if __name__ == "__main__":
    unittest.main()
