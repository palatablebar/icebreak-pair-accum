"""Unit tests for Phase-2 dynamic mixed-length multi-corridor bucket packing."""

from __future__ import annotations

import json
import os
import random
import tempfile
import unittest

from icebreak_pair_accum.bucket_packing import (
    PACKING_MODE_CORRIDOR_ISOLATED,
    PACKING_MODE_MIXED,
    BucketPackingPlanner,
    PackingError,
)
from icebreak_pair_accum.convoy_order_bench import ConvoyOrderBench
from icebreak_pair_accum.floe_drift_arbiter import ArbiterConfig, FloeDriftArbiter
from icebreak_pair_accum.http_api import PolarApiRouter
from icebreak_pair_accum.packice_leg_intake import IntakePolicy, LegCandidate, LegIntakeFacade
from icebreak_pair_accum.polar_epoch_store import DEFAULT_INITIAL_RULE
from icebreak_pair_accum.workflow import PolarConvoyWorkflow

CORRIDORS = ("ross_east", "prydz_bay", "weddell_arc", "amundsen_pass")


def _make_leg(idx: int, corridor: str, **overrides) -> LegCandidate:
    payload = dict(
        voyage_id=f"ANT-X-{idx // 3:03d}",
        leg_seq=idx,
        vessel_id=f"VES-{idx % 5}",
        corridor=corridor,
        observed_ts=DEFAULT_INITIAL_RULE.watermark_ts - 100 - idx,
        ice_resistance_kpa=DEFAULT_INITIAL_RULE.baseline_resistance_kpa + (idx % 7) - 3.0,
        hull_class_score=4.0 + (idx % 4),
        available_tonnage=900.0 + idx * 37.0,
        floe_drift_kpa=80.0 + (idx % 6) * 20.0,
        raw_rank_logit=((idx * 37) % 13) - 6.0,
        target_priority=0.3 + (idx % 5) * 0.12,
    )
    payload.update(overrides)
    return LegCandidate(**payload)


def _mixed_length_legs(seed: int = 11) -> list[LegCandidate]:
    """Uneven corridor populations: one fat lane, one thin lane, plus noise rows."""
    rng = random.Random(seed)
    legs: list[LegCandidate] = []
    idx = 0
    lane_sizes = (13, 3, 7, 1)
    for corridor, size in zip(CORRIDORS, lane_sizes):
        for _ in range(size):
            legs.append(
                _make_leg(
                    idx,
                    corridor,
                    raw_rank_logit=rng.uniform(-900.0, 900.0),
                    ice_resistance_kpa=DEFAULT_INITIAL_RULE.baseline_resistance_kpa + rng.uniform(-8.0, 9.0),
                )
            )
            idx += 1
    # Noise that must never touch rankings or moments.
    legs.append(_make_leg(idx, CORRIDORS[0], ice_locked=True, raw_rank_logit=999.0))
    idx += 1
    legs.append(_make_leg(idx, CORRIDORS[1], is_padding=True, raw_rank_logit=-999.0))
    idx += 1
    legs.append(_make_leg(idx, CORRIDORS[2], available_tonnage=0.0))
    idx += 1
    legs.append(_make_leg(idx, CORRIDORS[3], floe_drift_kpa=DEFAULT_INITIAL_RULE.max_drift_kpa + 250.0))
    idx += 1
    legs.append(_make_leg(idx, CORRIDORS[0], observed_ts=DEFAULT_INITIAL_RULE.watermark_ts + 5))
    return legs


class TestBucketPackingPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = LegIntakeFacade()
        self.arbiter = FloeDriftArbiter()
        self.planner = BucketPackingPlanner(self.intake)
        self.rule = DEFAULT_INITIAL_RULE
        self.policy = IntakePolicy(self.rule.epoch_id, self.rule.watermark_ts)
        self.arb_cfg = ArbiterConfig(self.rule.epoch_id, self.rule.max_drift_kpa, self.rule.temperature)

    def _filter(self, legs):
        return self.intake.filter_and_order(legs, self.policy)

    def test_plan_modes_partition_correctly(self) -> None:
        filtered = self._filter(_mixed_length_legs())
        mixed = self.planner.plan_packing(filtered, PACKING_MODE_MIXED)
        self.assertEqual(mixed.pack_count, 1)
        self.assertEqual(mixed.corridor_count, 4)
        self.assertEqual(mixed.active_count, filtered.summary.active_count)

        isolated = self.planner.plan_packing(filtered, PACKING_MODE_CORRIDOR_ISOLATED)
        self.assertEqual(isolated.pack_count, 4)
        self.assertEqual([p.corridor for p in isolated.corridor_packs], sorted(CORRIDORS))
        packed_legs = sum(len(p.legs) for p in isolated.corridor_packs)
        self.assertEqual(packed_legs, len(filtered.legs))
        self.assertEqual(sum(p.active_count for p in isolated.corridor_packs), filtered.summary.active_count)
        self.assertEqual(sum(p.masked_count for p in isolated.corridor_packs), filtered.summary.masked_count)

    def test_unknown_packing_mode_rejected(self) -> None:
        filtered = self._filter(_mixed_length_legs())
        with self.assertRaises(PackingError):
            self.planner.plan_packing(filtered, "lane_hopping")

    def test_sub_batch_recomposition_digest_matches_standalone_filtering(self) -> None:
        legs = _mixed_length_legs()
        filtered = self._filter(legs)
        plan = self.planner.plan_packing(filtered, PACKING_MODE_CORRIDOR_ISOLATED)
        for pack in plan.corridor_packs:
            sub_batch = self.intake.recompose_sub_batch(
                filtered.epoch_id, filtered.watermark_ts, pack.legs
            )
            standalone = self.intake.filter_and_order(
                [leg.candidate for leg in pack.legs], self.policy
            )
            self.assertEqual(sub_batch.active_digest, standalone.active_digest)

    def test_rankings_are_per_corridor_and_exclude_isolated_rows(self) -> None:
        legs = _mixed_length_legs()
        filtered = self._filter(legs)
        drift = self.arbiter.arbitrate_batch(filtered, self.arb_cfg)
        rankings = self.planner.build_corridor_rankings(filtered, drift.decisions)

        self.assertEqual(sorted(rankings), sorted(CORRIDORS))
        total_active = total_isolated = 0
        for corridor, ranking in rankings.items():
            active = [e for e in ranking.entries if e.status == "active"]
            isolated = [e for e in ranking.entries if e.status != "active"]
            self.assertEqual([e.rank for e in active], list(range(1, len(active) + 1)))
            self.assertTrue(all(e.rank == 0 and e.group_weight == 0.0 for e in isolated))
            # Weight-desc ordering within the lane.
            weights = [e.group_weight for e in active]
            self.assertEqual(weights, sorted(weights, reverse=True))
            for entry in active:
                # No key may leak across lanes.
                own_corridor = next(
                    leg.candidate.corridor
                    for leg in filtered.legs
                    if leg.canonical_key == entry.canonical_key
                )
                self.assertEqual(own_corridor, corridor)
            self.assertAlmostEqual(ranking.weight_sum, 1.0, places=12)
            total_active += len(active)
            total_isolated += len(isolated)
        # Ranking rows cover arbiter-eligible legs; intake-active but quarantined legs
        # are intentionally parked outside the ranking.
        self.assertEqual(total_active, drift.eligible_count)
        self.assertEqual(total_isolated, drift.quarantined_count + filtered.summary.masked_count)

    def test_ranking_order_invariant_to_arrival_shuffle(self) -> None:
        legs = _mixed_length_legs(seed=23)
        f1 = self._filter(legs)
        d1 = self.arbiter.arbitrate_batch(f1, self.arb_cfg)
        r1 = self.planner.build_corridor_rankings(f1, d1.decisions)

        shuffled = list(legs)
        random.Random(7).shuffle(shuffled)
        f2 = self._filter(shuffled)
        d2 = self.arbiter.arbitrate_batch(f2, self.arb_cfg)
        r2 = self.planner.build_corridor_rankings(f2, d2.decisions)

        for corridor in r1:
            keys1 = [(e.rank, e.canonical_key, e.status) for e in r1[corridor].entries]
            keys2 = [(e.rank, e.canonical_key, e.status) for e in r2[corridor].entries]
            self.assertEqual(keys1, keys2)

    def test_isolation_summary_counts_all_noise_classes(self) -> None:
        legs = _mixed_length_legs()
        filtered = self._filter(legs)
        drift = self.arbiter.arbitrate_batch(filtered, self.arb_cfg)
        plan = self.planner.plan_packing(filtered, PACKING_MODE_CORRIDOR_ISOLATED)
        isolation = self.planner.summarize_isolation(filtered, drift.decisions, plan)

        self.assertEqual(isolation["future_leaked_count"], 1)
        breakdown = isolation["mask_breakdown"]
        self.assertGreaterEqual(breakdown.get("ice_locked_corridor", 0), 1)
        self.assertGreaterEqual(breakdown.get("padding_slot", 0), 1)
        self.assertGreaterEqual(breakdown.get("zero_tonnage", 0), 1)
        self.assertGreaterEqual(isolation["quarantine_breakdown"].get("extreme_floe_pressure", 0), 1)
        per_corridor = isolation["per_corridor"]
        self.assertEqual(
            sum(row["masked_count"] for row in per_corridor.values()),
            isolation["masked_count"],
        )
        self.assertEqual(
            sum(row["quarantined_count"] for row in per_corridor.values()),
            isolation["quarantined_count"],
        )


class TestWorkflowPackingParity(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = ConvoyOrderBench()

    def _fresh_workflow(self) -> PolarConvoyWorkflow:
        return PolarConvoyWorkflow(":memory:")

    def test_mixed_and_isolated_packing_achieve_identical_results(self) -> None:
        legs = _mixed_length_legs(seed=31)
        wf_mixed = self._fresh_workflow()
        wf_iso = self._fresh_workflow()
        try:
            res_mixed = wf_mixed.submit_convoy_batch("b-mixed", legs, flush=True, packing_mode=PACKING_MODE_MIXED)
            res_iso = wf_iso.submit_convoy_batch(
                "b-iso", legs, flush=True, packing_mode=PACKING_MODE_CORRIDOR_ISOLATED
            )
            self.assertEqual(res_mixed["corridor_stats"], res_iso["corridor_stats"])
            self.assertEqual(
                res_mixed["stepper_state"]["weights"],
                res_iso["stepper_state"]["weights"],
            )
            self.assertEqual(res_mixed["active_digest"], res_iso["active_digest"])
            self.assertEqual(
                res_mixed["stepper_state"]["step_count"],
                res_iso["stepper_state"]["step_count"],
            )
        finally:
            wf_mixed.close()
            wf_iso.close()

    def test_isolated_mixed_batch_matches_independent_per_corridor_batches(self) -> None:
        legs = _mixed_length_legs(seed=47)
        # Reference: submit each corridor independently, one whole batch per lane.
        wf_ref = self._fresh_workflow()
        wf_mix = self._fresh_workflow()
        try:
            by_lane: dict[str, list[LegCandidate]] = {c: [] for c in CORRIDORS}
            for leg in legs:
                by_lane[leg.corridor].append(leg)
            ref_rankings: dict[str, list] = {}
            for i, corridor in enumerate(CORRIDORS):
                res = wf_ref.submit_convoy_batch(
                    f"lane-{i}", by_lane[corridor], flush=False,
                    packing_mode=PACKING_MODE_CORRIDOR_ISOLATED,
                )
                ref_rankings[corridor] = res["corridor_rankings"][corridor]["entries"]
            wf_ref.submit_convoy_batch("lane-flush", [], flush=True)

            mix = wf_mix.submit_convoy_batch(
                "mixed-once", legs, flush=True, packing_mode=PACKING_MODE_CORRIDOR_ISOLATED
            )
            for corridor in CORRIDORS:
                got = mix["corridor_rankings"][corridor]["entries"]
                self.assertEqual(
                    [(e["rank"], e["canonical_key"], e["status"], e["group_weight"]) for e in got],
                    [(e["rank"], e["canonical_key"], e["status"], e["group_weight"]) for e in ref_rankings[corridor]],
                )
            # Same final weights: one optimizer step over the same total active population.
            self.assertEqual(
                mix["stepper_state"]["weights"],
                wf_ref.get_state()["stepper_state"]["weights"],
            )
            self.assertEqual(mix["corridor_stats"], wf_ref.get_state()["corridor_stats"])
        finally:
            wf_ref.close()
            wf_mix.close()

    def test_single_commit_record_despite_multi_corridor_packs(self) -> None:
        legs = _mixed_length_legs(seed=53)
        wf = self._fresh_workflow()
        try:
            res = wf.submit_convoy_batch(
                "one-record", legs, packing_mode=PACKING_MODE_CORRIDOR_ISOLATED
            )
            self.assertEqual(res["packing"]["pack_count"], 4)
            audit = wf.get_audit()
            keys = [c["batch_key"] for c in audit["recent_commits"]]
            self.assertEqual(keys.count("one-record"), 1)
        finally:
            wf.close()

    def test_replay_out_of_order_and_rerun_are_idempotent_without_new_records(self) -> None:
        legs = _mixed_length_legs(seed=59)
        wf = self._fresh_workflow()
        try:
            first = wf.submit_convoy_batch("dup-key", legs, flush=False)
            shuffled = list(legs)
            random.Random(3).shuffle(shuffled)
            replay = wf.submit_convoy_batch("dup-key", shuffled, flush=False)
            rerun = wf.submit_convoy_batch("dup-key", legs, flush=False)
            self.assertTrue(replay["idempotent_replay"])
            self.assertTrue(rerun["idempotent_replay"])
            audit = wf.get_audit()
            self.assertEqual(len([c for c in audit["recent_commits"] if c["batch_key"] == "dup-key"]), 1)
            self.assertEqual(
                replay["corridor_rankings"].keys(), first["corridor_rankings"].keys()
            )
            self.assertEqual(
                wf.get_state()["stepper_state"]["pending_active_count"],
                first["stepper_state"]["pending_active_count"],
            )
        finally:
            wf.close()

    def test_retraction_after_packing_restores_exact_state(self) -> None:
        legs = _mixed_length_legs(seed=67)
        wf = self._fresh_workflow()
        try:
            base = wf.submit_convoy_batch("base", legs[:12], flush=False)
            late = wf.submit_convoy_batch("late-shard", legs[12:], flush=False)
            retract = wf.retract_batch("late-shard")
            restored = wf.get_state()["corridor_stats"]
            # Only arbiter-eligible legs are retractable; quarantined rows carry zero contribution.
            self.assertEqual(retract["retracted_active_count"], late["drift"]["eligible_count"])
            # Every corridor present before the late shard must return to its exact numeric state.
            for corridor, base_stat in base["corridor_stats"].items():
                got = restored[corridor]
                self.assertEqual(got["active_count"], base_stat["active_count"])
                for field in ("mean_resistance_kpa", "variance_kpa2", "weighted_priority"):
                    self.assertAlmostEqual(got[field], base_stat[field], places=12)
                self.assertEqual(got["mean_gradient"], base_stat["mean_gradient"])
            # Lanes touched only by the retracted shard remain zero-count buckets, never negative.
            for corridor, stat in restored.items():
                self.assertGreaterEqual(stat["active_count"], 0)
        finally:
            wf.close()

    def test_invalid_packing_mode_is_bad_request_over_http(self) -> None:
        wf = self._fresh_workflow()
        router = PolarApiRouter(wf)
        try:
            legs = [leg.to_dict() for leg in _mixed_length_legs(seed=71)]
            req = json.dumps(
                {"batch_key": "bad-mode", "legs": legs, "packing_mode": "lane_hopping"}
            ).encode("utf-8")
            status, body = router.dispatch("POST", "/api/v1/polar/convoys", req)
            self.assertEqual(status, 400)
            self.assertEqual(body["error"], "bad_request")
        finally:
            wf.close()

    def test_http_packing_modes_return_rankings_and_isolation(self) -> None:
        wf = self._fresh_workflow()
        router = PolarApiRouter(wf)
        try:
            legs = [leg.to_dict() for leg in _mixed_length_legs(seed=83)]
            for mode in (PACKING_MODE_MIXED, PACKING_MODE_CORRIDOR_ISOLATED):
                req = json.dumps(
                    {"batch_key": f"http-{mode}", "legs": legs, "packing_mode": mode}
                ).encode("utf-8")
                status, body = router.dispatch("POST", "/api/v1/polar/convoys", req)
                self.assertEqual(status, 200)
                self.assertEqual(body["packing_mode"], mode)
                self.assertIn("corridor_rankings", body)
                self.assertIn("isolation", body)
                self.assertEqual(body["isolation"]["future_leaked_count"], 1)
        finally:
            wf.close()

    def test_out_of_order_shard_arrival_reconciles_to_same_state(self) -> None:
        legs = _mixed_length_legs(seed=97)
        rng = random.Random(2024)
        shuffled = list(legs)
        rng.shuffle(shuffled)
        shards = [shuffled[i : i + 5] for i in range(0, len(shuffled), 5)]
        rng.shuffle(shards)

        wf = self._fresh_workflow()
        try:
            for idx, shard in enumerate(shards):
                last = idx == len(shards) - 1
                wf.submit_convoy_batch(f"shard-{idx}", shard, flush=last)
            disordered = wf.get_state()

            wf2 = self._fresh_workflow()
            try:
                for idx, shard in enumerate(
                    [legs[i : i + 5] for i in range(0, len(legs), 5)]
                ):
                    last = idx == len(legs) // 5
                    wf2.submit_convoy_batch(f"ref-{idx}", shard, flush=last)
                ordered = wf2.get_state()
                self.assertEqual(
                    disordered["stepper_state"]["weights"],
                    ordered["stepper_state"]["weights"],
                )
                self.assertEqual(disordered["corridor_stats"], ordered["corridor_stats"])
            finally:
                wf2.close()
        finally:
            wf.close()

    def test_resume_after_service_interruption_reconciles_without_duplicate_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = os.path.join(tmp_dir, "polar_resume.db")
            legs = _mixed_length_legs(seed=101)

            wf = PolarConvoyWorkflow(db_path)
            try:
                first = wf.submit_convoy_batch("durable-1", legs[:14], flush=True)
                first_weights = first["stepper_state"]["weights"]
            finally:
                wf.close()

            # Simulate service interruption: a brand-new workflow reopens the same WAL database.
            resumed = PolarConvoyWorkflow(db_path)
            try:
                state = resumed.get_state()
                self.assertEqual(state["stepper_state"]["weights"], first_weights)
                self.assertEqual(state["stepper_state"]["step_count"], 1)

                # Replaying the already committed batch after restart must not add a record.
                replay = resumed.submit_convoy_batch("durable-1", legs[:14], flush=True)
                self.assertTrue(replay["idempotent_replay"])
                audit = resumed.get_audit()
                self.assertEqual(
                    len([c for c in audit["recent_commits"] if c["batch_key"] == "durable-1"]),
                    1,
                )
                self.assertEqual(resumed.get_state()["stepper_state"]["step_count"], 1)

                second = resumed.submit_convoy_batch("durable-2", legs[14:], flush=True)
                self.assertFalse(second["idempotent_replay"])
                self.assertEqual(second["stepper_state"]["step_count"], 2)
                audit = resumed.get_audit()
                self.assertEqual(
                    sorted(c["batch_key"] for c in audit["recent_commits"]),
                    ["durable-1", "durable-2"],
                )
            finally:
                resumed.close()


if __name__ == "__main__":
    unittest.main()
