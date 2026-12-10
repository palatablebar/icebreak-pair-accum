"""Unit tests for packice_leg_intake causal watermarking, masking, and canonical ordering."""

from __future__ import annotations

import math
import unittest

from icebreak_pair_accum.packice_leg_intake import (
    IntakeError,
    IntakePolicy,
    LegCandidate,
    LegIntakeFacade,
)


def _make_leg(
    voyage_id: str = "ANT-01",
    leg_seq: int = 1,
    vessel_id: str = "XUELONG-2",
    corridor: str = "ross_east",
    observed_ts: int = 1_735_680_000,
    ice_resistance_kpa: float = 1_000_000_010.0,
    available_tonnage: float = 1200.0,
    ice_locked: bool = False,
    is_padding: bool = False,
) -> LegCandidate:
    return LegCandidate(
        voyage_id=voyage_id,
        leg_seq=leg_seq,
        vessel_id=vessel_id,
        corridor=corridor,
        observed_ts=observed_ts,
        ice_resistance_kpa=ice_resistance_kpa,
        hull_class_score=6.0,
        available_tonnage=available_tonnage,
        floe_drift_kpa=120.0,
        raw_rank_logit=1.2,
        target_priority=0.8,
        ice_locked=ice_locked,
        is_padding=is_padding,
    )


class TestPackiceLegIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.facade = LegIntakeFacade()
        self.policy = IntakePolicy(epoch_id="ep-1", watermark_ts=1_735_689_600)

    def test_canonical_ordering_is_order_invariant(self) -> None:
        legs = [
            _make_leg("ANT-02", 2, "VES-B"),
            _make_leg("ANT-01", 3, "VES-A"),
            _make_leg("ANT-01", 1, "VES-C"),
        ]
        batch_a = self.facade.filter_and_order(legs, self.policy)
        batch_b = self.facade.filter_and_order(list(reversed(legs)), self.policy)
        keys_a = [item.canonical_key for item in batch_a.legs]
        keys_b = [item.canonical_key for item in batch_b.legs]
        self.assertEqual(keys_a, keys_b)
        self.assertEqual(keys_a[0], ("ANT-01", 1, "VES-C"))
        self.assertEqual(batch_a.active_digest, batch_b.active_digest)

    def test_causal_watermark_fences_future_observations(self) -> None:
        legs = [
            _make_leg("ANT-01", 1, observed_ts=self.policy.watermark_ts),
            _make_leg("ANT-01", 2, observed_ts=self.policy.watermark_ts + 1),
            _make_leg("ANT-01", 3, observed_ts=self.policy.watermark_ts + 600),
        ]
        batch = self.facade.filter_and_order(legs, self.policy)
        self.assertEqual(batch.summary.active_count, 1)
        self.assertEqual(batch.summary.future_leaked_count, 2)
        self.assertEqual(len(batch.legs), 1)

    def test_padding_ice_locked_and_zero_tonnage_masked(self) -> None:
        legs = [
            _make_leg("ANT-01", 1),
            _make_leg("ANT-01", 2, is_padding=True),
            _make_leg("ANT-01", 3, ice_locked=True),
            _make_leg("ANT-01", 4, available_tonnage=0.0),
            _make_leg("ANT-01", 5, ice_resistance_kpa=-5.0),
        ]
        batch = self.facade.filter_and_order(legs, self.policy)
        self.assertEqual(batch.summary.active_count, 1)
        self.assertEqual(batch.summary.masked_count, 4)
        self.assertEqual(batch.summary.mask_breakdown["padding_slot"], 1)
        self.assertEqual(batch.summary.mask_breakdown["ice_locked_corridor"], 1)
        self.assertEqual(batch.summary.mask_breakdown["zero_tonnage"], 1)
        self.assertEqual(batch.summary.mask_breakdown["sentinel_resistance"], 1)

    def test_padding_does_not_change_active_digest(self) -> None:
        clean = [_make_leg("ANT-01", 1), _make_leg("ANT-01", 2)]
        padded = clean + [_make_leg("PAD-9", 99, is_padding=True)]
        batch_clean = self.facade.filter_and_order(clean, self.policy)
        batch_padded = self.facade.filter_and_order(padded, self.policy)
        self.assertEqual(batch_clean.active_digest, batch_padded.active_digest)

    def test_non_finite_metrics_and_duplicate_keys_are_masked(self) -> None:
        legs = [
            _make_leg("ANT-01", 1, vessel_id="VES-1"),
            _make_leg("ANT-01", 1, vessel_id="VES-1"),
            _make_leg("ANT-01", 2, ice_resistance_kpa=math.nan),
        ]
        batch = self.facade.filter_and_order(legs, self.policy)
        self.assertEqual(batch.summary.active_count, 1)
        self.assertEqual(batch.summary.mask_breakdown["duplicate_leg_key"], 1)
        self.assertEqual(batch.summary.mask_breakdown["sentinel_resistance"], 1)

    def test_parse_candidates_validation_errors(self) -> None:
        with self.assertRaises(IntakeError):
            self.facade.parse_candidates([{"voyage_id": "ANT-01"}])
        with self.assertRaises(IntakeError):
            self.facade.parse_candidates("not-a-list")  # type: ignore[arg-type]

    def test_partition_and_deterministic_sharding(self) -> None:
        legs = [
            _make_leg("ANT-01", i, corridor="ross_east" if i % 2 == 0 else "prydz_bay")
            for i in range(8)
        ]
        batch = self.facade.filter_and_order(legs, self.policy)
        corridors = self.facade.partition_by_corridor(batch)
        self.assertEqual(sorted(corridors.keys()), ["prydz_bay", "ross_east"])
        shards = self.facade.split_into_shards(legs, shard_count=3)
        self.assertEqual(len(shards), 3)
        self.assertEqual(sum(len(s) for s in shards), len(legs))


if __name__ == "__main__":
    unittest.main()
