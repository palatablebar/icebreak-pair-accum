"""Top-level workflow orchestrating all polar convoy pairing and gradient accumulation modules."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import threading
from typing import Any, Sequence

from .bucket_packing import (
    PACKING_MODE_CORRIDOR_ISOLATED,
    SUPPORTED_PACKING_MODES,
    BucketPackingPlanner,
)
from .cargo_weight_step import CargoWeightStepper, config_from_rule
from .convoy_rank_merge import ConvoyRankMerger, LegContribution, ShardAccumulator
from .floe_drift_arbiter import ArbiterConfig, FloeDriftArbiter
from .hull_escort_align import HullEscortAligner, HullNormConfig
from .packice_leg_intake import IntakeError, IntakePolicy, LegCandidate, LegIntakeFacade
from .polar_epoch_store import DEFAULT_INITIAL_RULE, PolarEpochRule, PolarEpochStore


class PolarConvoyWorkflow:
    """End-to-end stateful workflow propagating active epoch rules across downstream modules."""

    def __init__(
        self,
        db_path: str = ":memory:",
        initial_rule: PolarEpochRule = DEFAULT_INITIAL_RULE,
        max_retract_cache: int = 64,
    ) -> None:
        self._lock = threading.RLock()
        self._store = PolarEpochStore(db_path=db_path, initial_rule=initial_rule)
        self._intake = LegIntakeFacade()
        self._aligner = HullEscortAligner()
        self._arbiter = FloeDriftArbiter()
        self._planner = BucketPackingPlanner(self._intake)
        self._merger = ConvoyRankMerger(self._arbiter)
        active_rule = self._store.get_active_epoch()
        self._stepper = CargoWeightStepper(config_from_rule(active_rule))
        self._accumulator = ShardAccumulator(epoch_id=active_rule.epoch_id)
        self._max_retract_cache = max(1, int(max_retract_cache))
        self._retract_cache: OrderedDict[str, tuple[str, tuple[LegContribution, ...], tuple[int, int, int, int], int]] = OrderedDict()

        latest = self._store.get_latest_checkpoint(active_rule.epoch_id)
        if latest is not None:
            self._stepper.switch_epoch(active_rule, restored_weights=latest.weights, restored_step_count=latest.step_count)

    @property
    def store(self) -> PolarEpochStore:
        return self._store

    def close(self) -> None:
        with self._lock:
            self._store.close()

    def _coerce_candidates(self, raw_legs: Sequence[LegCandidate | dict[str, Any]]) -> tuple[LegCandidate, ...]:
        if not raw_legs:
            return ()
        if isinstance(raw_legs[0], LegCandidate):
            return tuple(item for item in raw_legs if isinstance(item, LegCandidate))
        return self._intake.parse_candidates(raw_legs)  # type: ignore[arg-type]

    def _cache_for_retraction(
        self, batch_key: str, epoch_id: str, contribs: tuple[LegContribution, ...], shard: ShardAccumulator
    ) -> None:
        self._retract_cache[batch_key] = (epoch_id, contribs, shard.total_scaled_grad_sums, shard.total_active)
        while len(self._retract_cache) > self._max_retract_cache:
            self._retract_cache.popitem(last=False)

    @staticmethod
    def _alignment_for_pack(alignment, pack_corridor: str | None):
        """Project a whole-batch alignment report onto one corridor pack.

        Feature vectors and shifted resistance are leg-local epoch-anchored values, and softmax
        verdicts are grouped per corridor upstream, so projecting never changes a contribution;
        it only enforces that each pack reduces against its own lane state.
        """
        if pack_corridor is None:
            return alignment
        legs = tuple(leg for leg in alignment.aligned_legs if leg.corridor == pack_corridor)
        return replace(
            alignment,
            aligned_legs=legs,
            corridor_moments={pack_corridor: alignment.corridor_moments[pack_corridor]},
            total_active=sum(1 for leg in legs if leg.is_active),
            total_masked=sum(1 for leg in legs if not leg.is_active),
        )

    def submit_convoy_batch(
        self,
        batch_key: str,
        raw_legs: Sequence[LegCandidate | dict[str, Any]],
        flush: bool = True,
        packing_mode: str = PACKING_MODE_CORRIDOR_ISOLATED,
    ) -> dict[str, Any]:
        """Execute intake -> packing -> align -> arbitrate -> merge -> weight step -> WAL checkpoint.

        Corridor-isolated packing (default) reduces every corridor as its own whole batch inside
        one idempotent submission, so mixed-length multi-corridor input yields exactly the same
        per-corridor rankings as independent per-corridor submissions, without extra commit rows.
        """
        if not isinstance(batch_key, str) or not batch_key.strip():
            raise IntakeError("batch_key must be a non-empty string")
        if packing_mode not in SUPPORTED_PACKING_MODES:
            raise IntakeError(
                f"Unsupported packing_mode {packing_mode!r}; expected one of {SUPPORTED_PACKING_MODES}"
            )
        candidates = self._coerce_candidates(raw_legs)

        with self._lock:
            rule = self._store.get_active_epoch()
            if self._stepper.epoch_id != rule.epoch_id:
                self._stepper.switch_epoch(rule)
                self._accumulator = ShardAccumulator(epoch_id=rule.epoch_id)

            # Intake stays whole-batch: watermark fencing, masking, digest and commit counters
            # are computed once and are identical for every packing layout.
            filtered = self._intake.filter_and_order(candidates, IntakePolicy(rule.epoch_id, rule.watermark_ts))
            # Alignment and arbitration run exactly once over the full batch. Moments are
            # corridor buckets anyway, softmax groups are per corridor, and leg-local feature
            # vectors are epoch-anchored, so pack projections below reproduce standalone results.
            alignment = self._aligner.align_batch(filtered, HullNormConfig(rule.epoch_id, rule.baseline_resistance_kpa))
            drift = self._arbiter.arbitrate_batch(filtered, ArbiterConfig(rule.epoch_id, rule.max_drift_kpa, rule.temperature))
            # One shared corridor partition feeds packing plan, ranking ledgers, and isolation audit.
            plan, rankings, isolation = self._planner.plan_rank_and_isolate(
                filtered, drift.decisions, packing_mode
            )

            commit_rec, already_applied = self._store.record_convoy_commit(
                batch_key=batch_key, epoch_id=rule.epoch_id, active_digest=filtered.active_digest,
                active_count=filtered.summary.active_count, masked_count=filtered.summary.masked_count,
                quarantined_count=drift.quarantined_count, future_leaked_count=filtered.summary.future_leaked_count,
            )
            if already_applied:
                latest_ckpt = self._store.get_latest_checkpoint(rule.epoch_id)
                return {
                    "batch_key": batch_key, "epoch_id": rule.epoch_id, "idempotent_replay": True,
                    "packing_mode": packing_mode, "packing": plan.to_dict(),
                    "commit": commit_rec.to_dict(), "stepper_state": self._stepper.state().to_dict(),
                    "corridor_stats": self._accumulator.to_stats_dict(),
                    "corridor_rankings": {cor: ranking.to_dict() for cor, ranking in sorted(rankings.items())},
                    "isolation": isolation,
                    "checkpoint": latest_ckpt.to_dict() if latest_ckpt else None,
                }

            # Build contributions per corridor pack so each lane is reduced in isolation, then
            # fold once. Scaled-integer addition is associative/commutative, so a single grouped
            # reduction is bit-identical to reducing every pack separately and merging shards.
            all_contribs: list[LegContribution] = []
            for pack in plan.corridor_packs:
                pack_corridor = None if packing_mode == "mixed" else pack.corridor
                pack_alignment = self._alignment_for_pack(alignment, pack_corridor)
                all_contribs.extend(
                    self._merger.build_contributions(
                        pack_alignment, drift, self._stepper.weights, rule.baseline_resistance_kpa
                    )
                )

            shard = self._merger.reduce_contributions(rule.epoch_id, all_contribs)
            self._accumulator = self._merger.merge_shards((self._accumulator, shard), rule.epoch_id)
            self._stepper.accumulate_shard(shard)
            self._cache_for_retraction(batch_key, rule.epoch_id, tuple(all_contribs), shard)

            step_payload = self._stepper.flush_step().to_dict() if flush else None
            checkpoint = self._store.save_checkpoint(
                epoch_id=rule.epoch_id, step_count=self._stepper.step_count,
                weights=self._stepper.weights, corridor_stats=self._accumulator.to_stats_dict(),
            )
            return {
                "batch_key": batch_key, "epoch_id": rule.epoch_id, "idempotent_replay": False,
                "packing_mode": packing_mode, "packing": plan.to_dict(),
                "active_digest": filtered.active_digest, "intake": filtered.summary.to_dict(),
                "drift": drift.to_dict(), "step": step_payload,
                "stepper_state": self._stepper.state().to_dict(),
                "corridor_stats": self._accumulator.to_stats_dict(),
                "corridor_rankings": {cor: ranking.to_dict() for cor, ranking in sorted(rankings.items())},
                "isolation": isolation,
                "checkpoint": checkpoint.to_dict(),
            }

    def retract_batch(self, batch_key: str, reason: str = "late_shard_retraction") -> dict[str, Any]:
        """Idempotently retract a late convoy shard and restore corridor accumulator state."""
        with self._lock:
            commit_rec, already_retracted = self._store.retract_convoy_commit(batch_key=batch_key, reason=reason)
            retracted_active = 0
            if not already_retracted and batch_key in self._retract_cache:
                cached_epoch, contribs, scaled_grads, active_cnt = self._retract_cache.pop(batch_key)
                if cached_epoch == self._accumulator.epoch_id:
                    self._accumulator, delta = self._merger.retract_contributions(self._accumulator, contribs)
                    retracted_active = delta.retracted_active_count
                    self._stepper.retract_scaled_grads(cached_epoch, active_cnt, scaled_grads)
                    self._store.save_checkpoint(
                        cached_epoch, self._stepper.step_count, self._stepper.weights, self._accumulator.to_stats_dict()
                    )
            return {
                "batch_key": batch_key, "already_retracted": already_retracted,
                "retracted_active_count": retracted_active, "commit": commit_rec.to_dict(),
                "corridor_stats": self._accumulator.to_stats_dict(),
            }

    def publish_epoch(self, rule: PolarEpochRule, expected_version: int, activate: bool = True) -> dict[str, Any]:
        """Publish a new ice-class rule with optimistic lock and isolate pending accumulators."""
        with self._lock:
            created = self._store.publish_epoch(rule=rule, expected_version=expected_version, activate=activate)
            switch_summary = None
            if activate:
                switch_summary = self._stepper.switch_epoch(created)
                self._accumulator = ShardAccumulator(epoch_id=created.epoch_id)
                self._retract_cache.clear()
            return {"epoch": created.to_dict(), "switch_summary": switch_summary.to_dict() if switch_summary else None}

    def rollback_epoch(self, target_epoch_id: str, reason: str = "api_rollback") -> dict[str, Any]:
        """Atomically roll back active epoch and discard stale pending micro-batch gradients."""
        with self._lock:
            rolled = self._store.rollback_to_epoch(target_epoch_id, reason=reason)
            target_ckpt = self._store.get_latest_checkpoint(rolled.epoch_id)
            switch_summary = self._stepper.switch_epoch(
                rolled,
                restored_weights=target_ckpt.weights if target_ckpt else None,
                restored_step_count=target_ckpt.step_count if target_ckpt else 0,
            )
            self._accumulator = ShardAccumulator(epoch_id=rolled.epoch_id)
            self._retract_cache.clear()
            return {
                "active_epoch": rolled.to_dict(), "switch_summary": switch_summary.to_dict(),
                "restored_checkpoint": target_ckpt.to_dict() if target_ckpt else None,
                "stepper_state": self._stepper.state().to_dict(),
            }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            active = self._store.get_active_epoch()
            latest = self._store.get_latest_checkpoint(active.epoch_id)
            return {
                "active_epoch": active.to_dict(), "stepper_state": self._stepper.state().to_dict(),
                "corridor_stats": self._accumulator.to_stats_dict(),
                "latest_checkpoint": latest.to_dict() if latest else None,
            }

    def get_audit(self, limit: int = 25) -> dict[str, Any]:
        with self._lock:
            snap = self._store.snapshot(commit_limit=limit)
            return {
                "active_epoch": snap.active_epoch.to_dict(),
                "epochs": [e.to_dict() for e in snap.epochs],
                "recent_commits": [c.to_dict() for c in snap.recent_commits],
                "retracted_count": snap.retracted_count,
                "latest_checkpoint": snap.latest_checkpoint.to_dict() if snap.latest_checkpoint else None,
            }

    def health(self) -> dict[str, Any]:
        with self._lock:
            active = self._store.get_active_epoch()
            latest = self._store.get_latest_checkpoint()
            return {
                "status": "ok", "service": "icebreak_pair_accum",
                "active_epoch": active.epoch_id, "active_version": active.version,
                "checkpoint_digest": latest.checkpoint_digest if latest else None,
            }
