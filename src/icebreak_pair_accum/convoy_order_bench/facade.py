"""Facade service for 5-mode batch parity checks, fault replay, and tracemalloc benchmarks."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Any, Sequence

from icebreak_pair_accum.cargo_weight_step.facade import CargoWeightStepper, config_from_rule
from icebreak_pair_accum.convoy_rank_merge.facade import ConvoyRankMerger
from icebreak_pair_accum.convoy_rank_merge.schemas import ShardAccumulator
from icebreak_pair_accum.floe_drift_arbiter.facade import FloeDriftArbiter
from icebreak_pair_accum.floe_drift_arbiter.schemas import ArbiterConfig
from icebreak_pair_accum.hull_escort_align.facade import HullEscortAligner
from icebreak_pair_accum.hull_escort_align.schemas import HullNormConfig
from icebreak_pair_accum.packice_leg_intake.facade import LegIntakeFacade
from icebreak_pair_accum.packice_leg_intake.schemas import IntakePolicy, LegCandidate
from icebreak_pair_accum.polar_epoch_store.facade import DEFAULT_INITIAL_RULE, PolarEpochStore
from icebreak_pair_accum.polar_epoch_store.schemas import PolarEpochRule, VersionConflictError

from .schemas import BenchReport, FaultReplayReport, ParityCheckResult


CORRIDORS = ("ross_east", "prydz_bay", "weddell_arc", "amundsen_pass")
VESSELS = ("XUELONG-2", "POLARSTERN", "NORDEN-7", "AURORA-4", "SIRIUS-9")


class ConvoyOrderBench:
    """Verifies 5-mode numerical equivalence, fault isolation, and linear memory scaling."""

    def __init__(self) -> None:
        self._intake = LegIntakeFacade()
        self._aligner = HullEscortAligner()
        self._arbiter = FloeDriftArbiter()
        self._merger = ConvoyRankMerger(self._arbiter)

    def generate_synthetic_legs(
        self, count: int, seed: int = 42, rule: PolarEpochRule = DEFAULT_INITIAL_RULE,
        include_edge_cases: bool = True,
    ) -> tuple[LegCandidate, ...]:
        """Generate realistic polar icebreaker supply legs including high-baseline and extreme logits."""
        rng = random.Random(seed)
        legs: list[LegCandidate] = []
        for idx in range(count):
            observed_ts = rule.watermark_ts - rng.randint(10, 3600)
            resistance = rule.baseline_resistance_kpa + rng.uniform(-28.0, 42.0)
            tonnage = rng.uniform(450.0, 3200.0)
            drift_kpa = rng.uniform(45.0, rule.max_drift_kpa * 0.92)
            raw_logit = rng.uniform(-4.0, 4.0)
            ice_locked = False
            if include_edge_cases:
                if idx == 1:
                    raw_logit = 1180.0
                elif idx == 2:
                    raw_logit = -1180.0
                elif idx == 5:
                    drift_kpa = rule.max_drift_kpa + 160.0
                elif idx == 7:
                    observed_ts = rule.watermark_ts + 900
                elif idx == 9:
                    ice_locked = True
                elif idx == 11:
                    tonnage = 0.0
            legs.append(
                LegCandidate(
                    voyage_id=f"ANT-26-{idx // 4:03d}", leg_seq=idx,
                    vessel_id=VESSELS[idx % len(VESSELS)], corridor=CORRIDORS[idx % len(CORRIDORS)],
                    observed_ts=observed_ts, ice_resistance_kpa=resistance,
                    hull_class_score=rng.uniform(2.5, 8.5), available_tonnage=tonnage,
                    floe_drift_kpa=drift_kpa, raw_rank_logit=raw_logit,
                    target_priority=rng.uniform(0.15, 0.95), ice_locked=ice_locked,
                )
            )
        return tuple(legs)

    def _process_chunk(
        self, chunk: Sequence[LegCandidate], rule: PolarEpochRule,
        weights: tuple[float, float, float, float],
    ) -> tuple[ShardAccumulator, tuple[Any, ...], int, int]:
        batch = self._intake.filter_and_order(chunk, IntakePolicy(rule.epoch_id, rule.watermark_ts))
        alignment = self._aligner.align_batch(batch, HullNormConfig(rule.epoch_id, rule.baseline_resistance_kpa))
        drift = self._arbiter.arbitrate_batch(batch, ArbiterConfig(rule.epoch_id, rule.max_drift_kpa, rule.temperature))
        contribs = self._merger.build_contributions(alignment, drift, weights, rule.baseline_resistance_kpa)
        shard = self._merger.reduce_contributions(rule.epoch_id, contribs)
        return shard, contribs, drift.quarantined_count, batch.summary.future_leaked_count

    def _run_mode(
        self, legs: Sequence[LegCandidate], rule: PolarEpochRule, mode: str,
        micro_size: int = 3, shard_count: int = 4, seed: int = 42,
    ) -> tuple[tuple[float, float, float, float], dict[str, dict[str, Any]], int, int, int]:
        stepper = CargoWeightStepper(config_from_rule(rule))
        ref_weights = stepper.weights
        if mode == "full":
            chunks: list[Sequence[LegCandidate]] = [legs]
        elif mode == "single":
            chunks = [(leg,) for leg in legs]
        elif mode == "micro":
            chunks = [legs[i : i + micro_size] for i in range(0, len(legs), micro_size)]
        elif mode == "shuffled":
            shuffled = list(legs)
            random.Random(seed + 17).shuffle(shuffled)
            chunks = [shuffled[i : i + micro_size] for i in range(0, len(shuffled), micro_size)]
        elif mode == "sharded":
            chunks = list(self._intake.split_into_shards(legs, shard_count))
        else:
            raise ValueError(f"Unsupported parity mode: {mode}")

        shards: list[ShardAccumulator] = []
        total_q, total_f = 0, 0
        for chunk in chunks:
            shard, _, q_cnt, f_cnt = self._process_chunk(chunk, rule, ref_weights)
            shards.append(shard)
            total_q += q_cnt
            total_f += f_cnt
            if mode != "sharded":
                stepper.accumulate_shard(shard)
        merged = self._merger.merge_shards(shards, rule.epoch_id)
        if mode == "sharded":
            stepper.accumulate_shard(merged)
        res = stepper.flush_step()
        return res.updated_weights, merged.to_stats_dict(), merged.total_active, total_q, total_f

    def _compare_outputs(
        self, bw: tuple[float, float, float, float], bs: dict[str, dict[str, Any]],
        cw: tuple[float, float, float, float], cs: dict[str, dict[str, Any]],
    ) -> tuple[float, float, float]:
        w_delta = max(abs(a - b) for a, b in zip(bw, cw))
        m_delta, p_delta = 0.0, 0.0
        for cor in sorted(set(bs) | set(cs)):
            m_delta = max(
                m_delta,
                abs(bs[cor]["mean_resistance_kpa"] - cs[cor]["mean_resistance_kpa"]),
                abs(bs[cor]["variance_kpa2"] - cs[cor]["variance_kpa2"]),
            )
            p_delta = max(p_delta, abs(bs[cor]["weighted_priority"] - cs[cor]["weighted_priority"]))
        return w_delta, m_delta, p_delta

    def verify_five_mode_parity(
        self, legs: Sequence[LegCandidate], rule: PolarEpochRule = DEFAULT_INITIAL_RULE,
        tolerance: float = 1e-12, seed: int = 42,
    ) -> ParityCheckResult:
        """Verify numerical parity across full, single, micro, shuffled, sharded, and padded modes."""
        full_w, full_stats, active_cnt, q_cnt, f_cnt = self._run_mode(legs, rule, mode="full", seed=seed)
        modes = ("full", "single", "micro", "shuffled", "sharded")
        max_w = max_m = max_p = 0.0
        mode_deltas: dict[str, dict[str, float]] = {}
        for mode in modes[1:]:
            cw, cstats, _, _, _ = self._run_mode(legs, rule, mode=mode, seed=seed)
            wd, md, pd = self._compare_outputs(full_w, full_stats, cw, cstats)
            max_w, max_m, max_p = max(max_w, wd), max(max_m, md), max(max_p, pd)
            mode_deltas[mode] = {"weight_delta": wd, "moment_delta": md, "priority_delta": pd}

        padding = tuple(
            LegCandidate(
                voyage_id=f"PAD-{i}", leg_seq=9000 + i, vessel_id="PAD-SLOT",
                corridor=CORRIDORS[i % len(CORRIDORS)], observed_ts=rule.watermark_ts - 50,
                ice_resistance_kpa=rule.baseline_resistance_kpa + 5000.0, hull_class_score=1.0,
                available_tonnage=0.0 if i % 2 == 0 else 900.0, floe_drift_kpa=120.0,
                raw_rank_logit=999.0, target_priority=1.0, ice_locked=(i % 3 == 0), is_padding=(i % 2 == 1),
            )
            for i in range(6)
        )
        pad_w, pad_stats, _, _, _ = self._run_mode(tuple(legs) + padding, rule, mode="micro", seed=seed)
        padded_delta = max(self._compare_outputs(full_w, full_stats, pad_w, pad_stats))
        return ParityCheckResult(
            all_passed=max(max_w, max_m, max_p, padded_delta) <= tolerance,
            max_weight_delta=max_w, max_moment_delta=max_m, max_priority_delta=max_p,
            padded_delta=padded_delta, modes_checked=modes + ("padded",),
            active_legs=active_cnt, quarantined_legs=q_cnt, future_leaked_legs=f_cnt, details=mode_deltas,
        )

    def run_memory_throughput_bench(
        self, items: int = 400, batches: int = 4, seed: int = 42,
        rule: PolarEpochRule = DEFAULT_INITIAL_RULE,
    ) -> BenchReport:
        """Benchmark streaming throughput, P95 latency, and tracemalloc peak memory."""
        batch_count = max(1, int(batches))
        per_batch = max(1, max(batch_count, int(items)) // batch_count)
        stepper = CargoWeightStepper(config_from_rule(rule))
        latencies_ms: list[float] = []
        running_acc = ShardAccumulator(epoch_id=rule.epoch_id)

        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            for b_idx in range(batch_count):
                legs = self.generate_synthetic_legs(per_batch, seed=seed + b_idx * 31, rule=rule, include_edge_cases=(b_idx == 0))
                b_start = time.perf_counter()
                shard, _, _, _ = self._process_chunk(legs, rule, stepper.weights)
                running_acc = self._merger.merge_shards((running_acc, shard), rule.epoch_id)
                stepper.accumulate_shard(shard)
                stepper.flush_step()
                latencies_ms.append((time.perf_counter() - b_start) * 1000.0)
            elapsed = max(time.perf_counter() - t_start, 1e-9)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)
        processed = per_batch * batch_count
        return BenchReport(
            total_items=processed, batches=batch_count, elapsed_seconds=elapsed,
            items_per_second=processed / elapsed, p95_batch_ms=latencies_ms[p95_idx],
            peak_memory_bytes=peak_bytes, bytes_per_item=peak_bytes / max(1, processed),
            active_corridors=len(running_acc.corridors),
        )

    def run_fault_replay(self, seed: int = 42) -> FaultReplayReport:
        """Exercise 5-mode parity, optimistic lock, idempotency, retraction, and rollback isolation."""
        store = PolarEpochStore(":memory:")
        try:
            rule_v1 = store.get_active_epoch()
            legs = self.generate_synthetic_legs(28, seed=seed, rule=rule_v1)
            parity = self.verify_five_mode_parity(legs, rule=rule_v1, seed=seed)

            rule_v2 = PolarEpochRule(
                epoch_id="polar-ep-002", version=2, watermark_ts=rule_v1.watermark_ts + 1800,
                baseline_resistance_kpa=rule_v1.baseline_resistance_kpa, max_drift_kpa=380.0,
                temperature=1.1, learning_rate=0.06, max_grad_norm=2.0, decay_rate=0.95,
                parent_epoch_id=rule_v1.epoch_id, activation_reason="winter_ridge_update",
            )
            store.publish_epoch(rule_v2, expected_version=1, activate=True)
            optimistic_lock_caught = False
            try:
                store.publish_epoch(
                    PolarEpochRule(
                        epoch_id="polar-ep-003-stale", version=3, watermark_ts=rule_v1.watermark_ts + 2400,
                        baseline_resistance_kpa=rule_v1.baseline_resistance_kpa, max_drift_kpa=390.0,
                        temperature=1.2, learning_rate=0.05, max_grad_norm=2.0, decay_rate=0.95,
                    ),
                    expected_version=1, activate=True,
                )
            except VersionConflictError:
                optimistic_lock_caught = True

            _, first_applied = store.record_convoy_commit("fault-batch-1", rule_v2.epoch_id, "abc", 8, 1, 1, 1)
            _, replay_applied = store.record_convoy_commit("fault-batch-1", rule_v2.epoch_id, "abc", 8, 1, 1, 1)
            idempotent_ok = (not first_applied) and replay_applied

            stepper = CargoWeightStepper(config_from_rule(rule_v1))
            acc_base, _, _, _ = self._process_chunk(legs[:14], rule_v1, stepper.weights)
            acc_late, late_contribs, _, _ = self._process_chunk(legs[14:22], rule_v1, stepper.weights)
            retracted_acc, _ = self._merger.retract_contributions(
                self._merger.merge_shards((acc_base, acc_late), rule_v1.epoch_id), late_contribs
            )
            _, retraction_delta, _ = self._compare_outputs(
                stepper.weights, acc_base.to_stats_dict(), stepper.weights, retracted_acc.to_stats_dict()
            )

            stepper_v2 = CargoWeightStepper(config_from_rule(rule_v2))
            shard_v2, _, _, _ = self._process_chunk(legs[:10], rule_v2, stepper_v2.weights)
            stepper_v2.accumulate_shard(shard_v2)
            switch_summary = stepper_v2.switch_epoch(
                store.rollback_to_epoch(rule_v1.epoch_id, reason="fault_replay_rollback")
            )
            cleared = switch_summary.cleared_pending_samples
            return FaultReplayReport(
                all_passed=parity.all_passed and optimistic_lock_caught and idempotent_ok and retraction_delta <= 1e-12 and cleared > 0,
                parity_passed=parity.all_passed, optimistic_lock_caught=optimistic_lock_caught,
                idempotent_replay_verified=idempotent_ok, retraction_exact_delta=retraction_delta,
                rollback_cleared_pending=cleared,
                details={"parity": parity.to_dict(), "switch_summary": switch_summary.to_dict()},
            )
        finally:
            store.close()
