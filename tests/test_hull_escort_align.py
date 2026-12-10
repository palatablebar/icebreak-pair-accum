"""Unit tests for hull_escort_align high-baseline centering and degenerate bucket guards."""

from __future__ import annotations

import math
import unittest

from icebreak_pair_accum.hull_escort_align import HullEscortAligner, HullNormConfig
from icebreak_pair_accum.packice_leg_intake import IntakePolicy, LegCandidate, LegIntakeFacade


def _leg(seq: int, resistance: float, corridor: str = "ross_east", masked: bool = False) -> LegCandidate:
    return LegCandidate(
        voyage_id="ANT-10",
        leg_seq=seq,
        vessel_id=f"VES-{seq}",
        corridor=corridor,
        observed_ts=1_735_680_000,
        ice_resistance_kpa=resistance,
        hull_class_score=6.0,
        available_tonnage=0.0 if masked else 1500.0,
        floe_drift_kpa=90.0,
        raw_rank_logit=0.5,
        target_priority=0.7,
        is_padding=masked,
    )


class TestHullEscortAlign(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = LegIntakeFacade()
        self.aligner = HullEscortAligner()
        self.policy = IntakePolicy(epoch_id="ep-1", watermark_ts=1_735_689_600)
        self.config = HullNormConfig(epoch_id="ep-1", baseline_resistance_kpa=1_000_000_000.0)

    def test_large_offset_catastrophic_cancellation_protection(self) -> None:
        base = 1_000_000_000.0
        deltas = [0.001, 0.002, 0.003, 0.004, 0.005]
        legs = [_leg(i, base + d) for i, d in enumerate(deltas)]
        batch = self.intake.filter_and_order(legs, self.policy)
        report = self.aligner.align_batch(batch, self.config)
        moment = report.corridor_moments["ross_east"]
        expected_var = 0.000002
        self.assertAlmostEqual(moment.mean_kpa, base + 0.003, places=9)
        self.assertAlmostEqual(moment.variance_kpa2, expected_var, places=12)
        self.assertAlmostEqual(moment.std_kpa, math.sqrt(expected_var), places=11)

    def test_zero_variance_bucket_guards_against_nan(self) -> None:
        base = 1_000_000_025.0
        legs = [_leg(i, base) for i in range(4)]
        batch = self.intake.filter_and_order(legs, self.policy)
        report = self.aligner.align_batch(batch, self.config)
        moment = report.corridor_moments["ross_east"]
        self.assertTrue(moment.is_degenerate_zero_var)
        self.assertEqual(moment.variance_kpa2, 0.0)
        for item in report.aligned_legs:
            self.assertEqual(item.bucket_z_score, 0.0)
            self.assertTrue(all(math.isfinite(v) for v in item.feature_vector))

    def test_empty_or_all_masked_bucket_returns_safe_zero_moment(self) -> None:
        legs = [_leg(i, 1_000_000_010.0 + i, masked=True) for i in range(3)]
        batch = self.intake.filter_and_order(legs, self.policy)
        report = self.aligner.align_batch(batch, self.config)
        moment = report.corridor_moments["ross_east"]
        self.assertEqual(moment.active_count, 0)
        self.assertEqual(moment.masked_count, 3)
        self.assertEqual(moment.mean_kpa, 0.0)
        self.assertEqual(moment.variance_kpa2, 0.0)
        for item in report.aligned_legs:
            self.assertEqual(item.feature_vector, (0.0, 0.0, 0.0, 0.0))

    def test_masked_legs_have_zero_influence_on_corridor_moments(self) -> None:
        clean = [_leg(1, 1_000_000_010.0), _leg(2, 1_000_000_030.0)]
        with_mask = clean + [_leg(3, 1_000_050_000.0, masked=True)]
        rep_clean = self.aligner.align_batch(
            self.intake.filter_and_order(clean, self.policy), self.config
        )
        rep_mask = self.aligner.align_batch(
            self.intake.filter_and_order(with_mask, self.policy), self.config
        )
        m1 = rep_clean.corridor_moments["ross_east"]
        m2 = rep_mask.corridor_moments["ross_east"]
        self.assertEqual(m1.active_count, m2.active_count)
        self.assertAlmostEqual(m1.mean_kpa, m2.mean_kpa, places=12)
        self.assertAlmostEqual(m1.variance_kpa2, m2.variance_kpa2, places=12)

    def test_combine_bucket_moments_matches_full_batch_across_distinct_anchors(self) -> None:
        legs = [_leg(i, 1_000_000_000.0 + i * 3.5) for i in range(6)]
        full_rep = self.aligner.align_batch(
            self.intake.filter_and_order(legs, self.policy), self.config
        )
        cfg_a = HullNormConfig(epoch_id="ep-1", baseline_resistance_kpa=1_000_000_000.0)
        cfg_b = HullNormConfig(epoch_id="ep-1", baseline_resistance_kpa=1_000_000_010.0)
        rep_a = self.aligner.align_batch(
            self.intake.filter_and_order(legs[:3], self.policy), cfg_a
        )
        rep_b = self.aligner.align_batch(
            self.intake.filter_and_order(legs[3:], self.policy), cfg_b
        )
        merged = self.aligner.combine_bucket_moments(
            rep_a.corridor_moments["ross_east"],
            rep_b.corridor_moments["ross_east"],
        )
        full_m = full_rep.corridor_moments["ross_east"]
        self.assertAlmostEqual(merged.mean_kpa, full_m.mean_kpa, places=12)
        self.assertAlmostEqual(merged.variance_kpa2, full_m.variance_kpa2, places=12)

    def test_epoch_feature_vector_is_batch_size_invariant(self) -> None:
        legs = [_leg(i, 1_000_000_005.0 + i * 4.0) for i in range(5)]
        full_rep = self.aligner.align_batch(
            self.intake.filter_and_order(legs, self.policy), self.config
        )
        single_rep = self.aligner.align_batch(
            self.intake.filter_and_order([legs[2]], self.policy), self.config
        )
        full_vec = [x for x in full_rep.aligned_legs if x.canonical_key == legs[2].canonical_key][0]
        self.assertEqual(full_vec.feature_vector, single_rep.aligned_legs[0].feature_vector)

    def test_far_baseline_fallback_anchor_avoids_cancellation(self) -> None:
        legs = [_leg(1, 5_000_000_000.0 + 0.1), _leg(2, 5_000_000_000.0 + 0.3)]
        batch = self.intake.filter_and_order(legs, self.policy)
        report = self.aligner.align_batch(batch, self.config)
        moment = report.corridor_moments["ross_east"]
        self.assertAlmostEqual(moment.variance_kpa2, 0.01, places=12)


if __name__ == "__main__":
    unittest.main()
