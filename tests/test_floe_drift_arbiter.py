"""Unit tests for floe_drift_arbiter overflow/underflow safety and outlier quarantine."""

from __future__ import annotations

import math
import unittest

from icebreak_pair_accum.floe_drift_arbiter import ArbiterConfig, FloeDriftArbiter
from icebreak_pair_accum.packice_leg_intake import IntakePolicy, LegCandidate, LegIntakeFacade


def _leg(
    seq: int,
    logit: float,
    drift: float = 120.0,
    corridor: str = "weddell_arc",
    masked: bool = False,
) -> LegCandidate:
    return LegCandidate(
        voyage_id="ANT-20",
        leg_seq=seq,
        vessel_id=f"VES-{seq}",
        corridor=corridor,
        observed_ts=1_735_680_000,
        ice_resistance_kpa=1_000_000_010.0,
        hull_class_score=6.0,
        available_tonnage=0.0 if masked else 1200.0,
        floe_drift_kpa=drift,
        raw_rank_logit=logit,
        target_priority=0.6,
        is_padding=masked,
    )


class TestFloeDriftArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = LegIntakeFacade()
        self.arbiter = FloeDriftArbiter()
        self.policy = IntakePolicy(epoch_id="ep-1", watermark_ts=1_735_689_600)
        self.config = ArbiterConfig(epoch_id="ep-1", max_drift_kpa=400.0, temperature=1.0)

    def test_extreme_positive_and_negative_logits_no_overflow_or_underflow(self) -> None:
        weights = self.arbiter.compute_safe_weights([1400.0, 1400.0, -1400.0], temperature=1.0)
        self.assertTrue(all(math.isfinite(w) for w in weights))
        self.assertAlmostEqual(weights[0], 0.5, places=12)
        self.assertAlmostEqual(weights[1], 0.5, places=12)
        self.assertEqual(weights[2], 0.0)
        self.assertAlmostEqual(sum(weights), 1.0, places=12)

    def test_all_extreme_negative_logits_stay_normalized(self) -> None:
        weights = self.arbiter.compute_safe_weights([-1500.0, -1500.0], temperature=1.0)
        self.assertAlmostEqual(weights[0], 0.5, places=12)
        self.assertAlmostEqual(weights[1], 0.5, places=12)

    def test_outlier_floe_drift_quarantined_with_zero_weight(self) -> None:
        legs = [
            _leg(1, logit=2.0, drift=150.0),
            _leg(2, logit=2.0, drift=200.0),
            _leg(3, logit=500.0, drift=650.0),
        ]
        batch = self.intake.filter_and_order(legs, self.policy)
        report = self.arbiter.arbitrate_batch(batch, self.config)
        self.assertEqual(report.eligible_count, 2)
        self.assertEqual(report.quarantined_count, 1)
        by_seq = {d.canonical_key[1]: d for d in report.decisions}
        self.assertTrue(by_seq[3].quarantined)
        self.assertEqual(by_seq[3].group_weight, 0.0)
        self.assertAlmostEqual(by_seq[1].group_weight, 0.5, places=12)
        self.assertAlmostEqual(by_seq[2].group_weight, 0.5, places=12)

    def test_masked_legs_receive_zero_weight_and_do_not_bias_group(self) -> None:
        legs = [
            _leg(1, logit=1.0, drift=100.0),
            _leg(2, logit=1.0, drift=100.0),
            _leg(3, logit=1200.0, drift=100.0, masked=True),
        ]
        batch = self.intake.filter_and_order(legs, self.policy)
        report = self.arbiter.arbitrate_batch(batch, self.config)
        by_seq = {d.canonical_key[1]: d for d in report.decisions}
        self.assertEqual(by_seq[3].group_weight, 0.0)
        self.assertAlmostEqual(by_seq[1].group_weight, 0.5, places=12)
        self.assertAlmostEqual(report.corridor_weight_sums["weddell_arc"], 1.0, places=12)

    def test_all_quarantined_or_masked_group_handles_empty_safely(self) -> None:
        legs = [
            _leg(1, logit=1.0, drift=800.0),
            _leg(2, logit=math.nan, drift=100.0),
            _leg(3, logit=1.0, drift=100.0, masked=True),
        ]
        batch = self.intake.filter_and_order(legs, self.policy)
        report = self.arbiter.arbitrate_batch(batch, self.config)
        self.assertEqual(report.eligible_count, 0)
        self.assertEqual(report.quarantined_count, 2)
        self.assertTrue(all(d.group_weight == 0.0 for d in report.decisions))

    def test_reroute_flag_triggers_above_warn_ratio(self) -> None:
        legs = [_leg(1, logit=1.0, drift=360.0), _leg(2, logit=1.0, drift=100.0)]
        batch = self.intake.filter_and_order(legs, self.policy)
        report = self.arbiter.arbitrate_batch(batch, self.config)
        by_seq = {d.canonical_key[1]: d for d in report.decisions}
        self.assertTrue(by_seq[1].reroute_recommended)
        self.assertFalse(by_seq[2].reroute_recommended)

    def test_combine_shifted_exp_pair_is_order_invariant(self) -> None:
        m_ab, d_ab, _, _ = self.arbiter.combine_shifted_exp_pair(1200.0, 1.0, 1199.0, 1.0)
        m_ba, d_ba, _, _ = self.arbiter.combine_shifted_exp_pair(1199.0, 1.0, 1200.0, 1.0)
        self.assertEqual(m_ab, m_ba)
        self.assertAlmostEqual(d_ab, d_ba, places=12)


if __name__ == "__main__":
    unittest.main()
