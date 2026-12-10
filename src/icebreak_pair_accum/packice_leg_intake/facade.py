"""Facade service for pack-ice convoy leg intake, watermark fencing, and masking."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from typing import Any, Sequence

from .schemas import (
    EvaluatedLeg,
    FilteredLegBatch,
    IntakeError,
    IntakeMaskSummary,
    IntakePolicy,
    LegCandidate,
)


class LegIntakeFacade:
    """Validates, fences by causal watermark, masks inactive legs, and canonically orders batches."""

    def parse_candidates(self, raw_items: Sequence[dict[str, Any]]) -> tuple[LegCandidate, ...]:
        if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
            raise IntakeError("legs payload must be a sequence of leg objects")
        parsed: list[LegCandidate] = []
        for item in raw_items:
            if not isinstance(item, dict):
                raise IntakeError("Each leg entry must be a JSON object")
            parsed.append(LegCandidate.from_dict(item))
        return tuple(parsed)

    def _classify_mask(self, leg: LegCandidate, policy: IntakePolicy) -> str | None:
        if leg.is_padding:
            return "padding_slot"
        if leg.ice_locked:
            return "ice_locked_corridor"
        if not math.isfinite(leg.available_tonnage) or leg.available_tonnage <= policy.min_tonnage:
            return "zero_tonnage"
        if (
            not math.isfinite(leg.ice_resistance_kpa)
            or leg.ice_resistance_kpa < policy.sentinel_resistance_floor
        ):
            return "sentinel_resistance"
        if not math.isfinite(leg.hull_class_score) or not math.isfinite(leg.target_priority):
            return "non_finite_metric"
        return None

    def _compute_active_digest(
        self,
        epoch_id: str,
        active_legs: Sequence[EvaluatedLeg],
    ) -> str:
        hasher = hashlib.sha256()
        hasher.update(epoch_id.encode("utf-8"))
        for item in active_legs:
            cand = item.candidate
            row = [
                cand.voyage_id,
                cand.leg_seq,
                cand.vessel_id,
                cand.corridor,
                cand.observed_ts,
                round(cand.ice_resistance_kpa, 9),
                round(cand.hull_class_score, 9),
                round(cand.available_tonnage, 9),
                round(cand.floe_drift_kpa, 9),
                round(cand.raw_rank_logit, 9),
                round(cand.target_priority, 9),
            ]
            hasher.update(json.dumps(row, separators=(",", ":")).encode("utf-8"))
        return hasher.hexdigest()[:16]

    def filter_and_order(
        self,
        candidates: Sequence[LegCandidate],
        policy: IntakePolicy,
    ) -> FilteredLegBatch:
        """Apply causal watermark fence, zero-contribution masking, and canonical ordering."""
        total_received = len(candidates)
        future_leaked = 0
        mask_counts: Counter[str] = Counter()
        evaluated: list[EvaluatedLeg] = []

        # Sort canonically before evaluating so duplicate/shuffled inputs yield deterministic order.
        ordered_candidates = sorted(
            candidates,
            key=lambda item: (
                item.voyage_id,
                item.leg_seq,
                item.vessel_id,
                item.corridor,
                item.observed_ts,
                1 if item.is_padding else 0,
            ),
        )

        seen_active_keys: set[tuple[str, int, str]] = set()
        for cand in ordered_candidates:
            if cand.observed_ts > policy.watermark_ts:
                future_leaked += 1
                continue
            reason = self._classify_mask(cand, policy)
            if reason is None and cand.canonical_key in seen_active_keys:
                reason = "duplicate_leg_key"
            is_masked = reason is not None
            if is_masked:
                mask_counts[str(reason)] += 1
            else:
                seen_active_keys.add(cand.canonical_key)
            evaluated.append(
                EvaluatedLeg(
                    candidate=cand,
                    is_masked=is_masked,
                    mask_reason=reason,
                    canonical_key=cand.canonical_key,
                )
            )

        active_legs = [item for item in evaluated if not item.is_masked]
        active_digest = self._compute_active_digest(policy.epoch_id, active_legs)
        summary = IntakeMaskSummary(
            total_received=total_received,
            active_count=len(active_legs),
            masked_count=len(evaluated) - len(active_legs),
            future_leaked_count=future_leaked,
            mask_breakdown=dict(sorted(mask_counts.items())),
        )
        return FilteredLegBatch(
            epoch_id=policy.epoch_id,
            watermark_ts=policy.watermark_ts,
            legs=tuple(evaluated),
            summary=summary,
            active_digest=active_digest,
        )

    def partition_by_corridor(
        self,
        batch: FilteredLegBatch,
    ) -> dict[str, tuple[EvaluatedLeg, ...]]:
        """Group canonically ordered legs by polar sea-ice corridor."""
        grouped: dict[str, list[EvaluatedLeg]] = defaultdict(list)
        for leg in batch.legs:
            grouped[leg.candidate.corridor].append(leg)
        return {corridor: tuple(grouped[corridor]) for corridor in sorted(grouped)}

    def recompose_sub_batch(
        self,
        epoch_id: str,
        watermark_ts: int,
        legs: Sequence[EvaluatedLeg],
    ) -> FilteredLegBatch:
        """Rebuild a self-contained filtered batch for a corridor pack without re-validation.

        Packing happens strictly after causal/mask evaluation, so the sub-batch reuses the
        existing verdicts and only recomputes the bounded summary and active digest. The
        active digest matches what filtering the same legs standalone would produce, which
        keeps cross-checks between mixed and isolated packing exact.
        """
        mask_counts: Counter[str] = Counter()
        active_legs: list[EvaluatedLeg] = []
        for leg in legs:
            if leg.is_masked:
                mask_counts[str(leg.mask_reason)] += 1
            else:
                active_legs.append(leg)
        active_digest = self._compute_active_digest(epoch_id, active_legs)
        summary = IntakeMaskSummary(
            total_received=len(legs),
            active_count=len(active_legs),
            masked_count=len(legs) - len(active_legs),
            future_leaked_count=0,
            mask_breakdown=dict(sorted(mask_counts.items())),
        )
        return FilteredLegBatch(
            epoch_id=epoch_id,
            watermark_ts=watermark_ts,
            legs=tuple(legs),
            summary=summary,
            active_digest=active_digest,
        )

    def split_into_shards(
        self,
        candidates: Sequence[LegCandidate],
        shard_count: int,
    ) -> tuple[tuple[LegCandidate, ...], ...]:
        """Deterministically partition candidates across escort dispatch shards."""
        if shard_count <= 0:
            raise IntakeError("shard_count must be positive")
        buckets: list[list[LegCandidate]] = [[] for _ in range(shard_count)]
        for cand in candidates:
            key_bytes = f"{cand.voyage_id}:{cand.leg_seq}:{cand.vessel_id}".encode("utf-8")
            slot = int(hashlib.sha256(key_bytes).hexdigest()[:8], 16) % shard_count
            buckets[slot].append(cand)
        return tuple(tuple(bucket) for bucket in buckets)
