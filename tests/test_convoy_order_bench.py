"""Unit tests for convoy_order_bench 5-mode parity verifier, fault replay, and benchmarks."""

from __future__ import annotations

import unittest

from icebreak_pair_accum.convoy_order_bench import ConvoyOrderBench
from icebreak_pair_accum.polar_epoch_store import DEFAULT_INITIAL_RULE


class TestConvoyOrderBench(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = ConvoyOrderBench()

    def test_generate_synthetic_legs_includes_domain_edge_cases(self) -> None:
        legs = self.bench.generate_synthetic_legs(20, seed=7, rule=DEFAULT_INITIAL_RULE)
        self.assertEqual(len(legs), 20)
        self.assertTrue(any(leg.raw_rank_logit > 1000.0 for leg in legs))
        self.assertTrue(any(leg.raw_rank_logit < -1000.0 for leg in legs))
        self.assertTrue(any(leg.observed_ts > DEFAULT_INITIAL_RULE.watermark_ts for leg in legs))
        self.assertTrue(any(leg.floe_drift_kpa > DEFAULT_INITIAL_RULE.max_drift_kpa for leg in legs))

    def test_verify_five_mode_parity_strict_tolerance(self) -> None:
        legs = self.bench.generate_synthetic_legs(24, seed=42, rule=DEFAULT_INITIAL_RULE)
        result = self.bench.verify_five_mode_parity(legs, rule=DEFAULT_INITIAL_RULE, tolerance=1e-12)
        self.assertTrue(result.all_passed)
        self.assertLessEqual(result.max_weight_delta, 1e-12)
        self.assertLessEqual(result.max_moment_delta, 1e-12)
        self.assertLessEqual(result.max_priority_delta, 1e-12)
        self.assertLessEqual(result.padded_delta, 1e-12)
        self.assertEqual(len(result.modes_checked), 6)

    def test_verify_five_mode_parity_multiple_seeds(self) -> None:
        for seed in (11, 103):
            legs = self.bench.generate_synthetic_legs(18, seed=seed, rule=DEFAULT_INITIAL_RULE)
            result = self.bench.verify_five_mode_parity(legs, rule=DEFAULT_INITIAL_RULE, seed=seed)
            self.assertTrue(result.all_passed)

    def test_memory_throughput_bench_reports_bounded_linear_metrics(self) -> None:
        report = self.bench.run_memory_throughput_bench(items=160, batches=4, seed=42)
        self.assertEqual(report.total_items, 160)
        self.assertEqual(report.batches, 4)
        self.assertGreater(report.items_per_second, 0.0)
        self.assertGreater(report.peak_memory_bytes, 0)
        self.assertLess(report.peak_memory_bytes, 50 * 1024 * 1024)
        self.assertEqual(report.active_corridors, 4)

    def test_fault_replay_verifies_all_consistency_invariants(self) -> None:
        report = self.bench.run_fault_replay(seed=42)
        self.assertTrue(report.all_passed)
        self.assertTrue(report.parity_passed)
        self.assertTrue(report.optimistic_lock_caught)
        self.assertTrue(report.idempotent_replay_verified)
        self.assertLessEqual(report.retraction_exact_delta, 1e-12)
        self.assertGreater(report.rollback_cleared_pending, 0)

    def test_bench_report_serialization_contains_required_keys(self) -> None:
        report = self.bench.run_memory_throughput_bench(items=80, batches=2, seed=5)
        payload = report.to_dict()
        for key in ("total_items", "items_per_second", "p95_batch_ms", "peak_memory_bytes", "bytes_per_item"):
            self.assertIn(key, payload)


if __name__ == "__main__":
    unittest.main()
