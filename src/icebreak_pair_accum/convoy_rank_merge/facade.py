"""Facade service for canonical-key pairwise compensated folding and shard merging."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from decimal import Decimal
import math
from typing import Sequence

from icebreak_pair_accum.floe_drift_arbiter.facade import FloeDriftArbiter
from icebreak_pair_accum.floe_drift_arbiter.schemas import DriftAuditReport
from icebreak_pair_accum.hull_escort_align.schemas import AlignmentReport

from .schemas import (
    FIXED_SCALE,
    GRAD_DIM,
    CorridorAccumulator,
    LegContribution,
    RetractionDelta,
    ShardAccumulator,
)


def _two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def compensated_pairwise_fold(values: Sequence[float]) -> float:
    """Binary-tree pairwise fold with error-free compensation for order-stable float summation."""
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])

    def _fold(seq: Sequence[float]) -> tuple[float, float]:
        if len(seq) == 1:
            return float(seq[0]), 0.0
        if len(seq) == 2:
            return _two_sum(float(seq[0]), float(seq[1]))
        mid = len(seq) // 2
        ls, le = _fold(seq[:mid])
        rs, re = _fold(seq[mid:])
        s, e = _two_sum(ls, rs)
        return s, (le + re + e)

    total, residual = _fold(values)
    return total + residual


def _safe_sigmoid(score: float) -> float:
    if score >= 0.0:
        return 1.0 if score > 700.0 else 1.0 / (1.0 + math.exp(-score))
    if score < -700.0:
        return 0.0
    exp_s = math.exp(score)
    return exp_s / (1.0 + exp_s)


def _quantize(value: float) -> int:
    return int(round(value * FIXED_SCALE))


class ConvoyRankMerger:
    """Reduces convoy leg contributions with exact 5-mode batch parity and retraction support."""

    def __init__(self, arbiter: FloeDriftArbiter | None = None) -> None:
        self._arbiter = arbiter or FloeDriftArbiter()

    def build_contributions(
        self,
        alignment: AlignmentReport,
        drift_report: DriftAuditReport,
        weights: tuple[float, float, float, float],
        anchor_kpa: float,
    ) -> tuple[LegContribution, ...]:
        """Combine aligned features and floe verdicts into canonically ordered contributions."""
        verdicts = {d.canonical_key: d for d in drift_report.decisions}
        contributions: list[LegContribution] = []
        for leg in alignment.aligned_legs:
            verdict = verdicts.get(leg.canonical_key)
            if not leg.is_active or verdict is None or not verdict.is_eligible:
                contributions.append(
                    LegContribution(
                        canonical_key=leg.canonical_key, corridor=leg.corridor,
                        is_eligible=False, is_masked=not leg.is_active,
                        quarantined=bool(verdict and verdict.quarantined),
                        anchor_kpa=anchor_kpa, shifted_resistance_kpa=0.0,
                        scaled_logit=0.0, target_priority=0.0, gradient=(0.0, 0.0, 0.0, 0.0),
                    )
                )
                continue
            feats = leg.feature_vector
            score = compensated_pairwise_fold([weights[i] * feats[i] for i in range(GRAD_DIM)])
            target = min(1.0, max(0.0, leg.target_priority))
            residual = _safe_sigmoid(score) - target
            grad = (residual * feats[0], residual * feats[1], residual * feats[2], residual * feats[3])
            contributions.append(
                LegContribution(
                    canonical_key=leg.canonical_key, corridor=leg.corridor,
                    is_eligible=True, is_masked=False, quarantined=False,
                    anchor_kpa=anchor_kpa, shifted_resistance_kpa=leg.shifted_resistance_kpa,
                    scaled_logit=verdict.scaled_logit, target_priority=target, gradient=grad,
                )
            )
        contributions.sort(key=lambda item: item.canonical_key)
        return tuple(contributions)

    def _recenter_corridor(self, acc: CorridorAccumulator, target_anchor: float) -> CorridorAccumulator:
        if acc.active_count == 0 or acc.anchor_kpa == target_anchor:
            return replace(acc, anchor_kpa=target_anchor)
        scale_dec = Decimal(FIXED_SCALE)
        delta = Decimal(str(acc.anchor_kpa)) - Decimal(str(target_anchor))
        s1 = Decimal(acc.scaled_sum_d) / scale_dec
        s2 = Decimal(acc.scaled_sum_d2) / scale_dec
        n_dec = Decimal(acc.active_count)
        new_s1 = s1 + n_dec * delta
        new_s2 = s2 + Decimal("2") * delta * s1 + n_dec * delta * delta
        return replace(
            acc,
            anchor_kpa=target_anchor,
            scaled_sum_d=int((new_s1 * scale_dec).to_integral_value()),
            scaled_sum_d2=int((new_s2 * scale_dec).to_integral_value()),
        )

    def merge_corridor_accumulators(
        self, left: CorridorAccumulator, right: CorridorAccumulator
    ) -> CorridorAccumulator:
        """Associative and commutative merge of two corridor shard accumulators."""
        target_anchor = (
            left.anchor_kpa if right.active_count == 0
            else right.anchor_kpa if left.active_count == 0
            else min(left.anchor_kpa, right.anchor_kpa)
        )
        l_acc = self._recenter_corridor(left, target_anchor)
        r_acc = self._recenter_corridor(right, target_anchor)
        merged_max, merged_denom, scale_l, scale_r = self._arbiter.combine_shifted_exp_pair(
            l_acc.max_scaled_logit, l_acc.exp_denom, r_acc.max_scaled_logit, r_acc.exp_denom
        )
        grads = tuple(l_acc.scaled_grad_sums[i] + r_acc.scaled_grad_sums[i] for i in range(GRAD_DIM))
        return CorridorAccumulator(
            corridor=l_acc.corridor, anchor_kpa=target_anchor,
            active_count=l_acc.active_count + r_acc.active_count,
            masked_count=l_acc.masked_count + r_acc.masked_count,
            quarantined_count=l_acc.quarantined_count + r_acc.quarantined_count,
            scaled_sum_d=l_acc.scaled_sum_d + r_acc.scaled_sum_d,
            scaled_sum_d2=l_acc.scaled_sum_d2 + r_acc.scaled_sum_d2,
            scaled_grad_sums=(grads[0], grads[1], grads[2], grads[3]),
            max_scaled_logit=merged_max, exp_denom=merged_denom,
            weighted_priority_num=l_acc.weighted_priority_num * scale_l + r_acc.weighted_priority_num * scale_r,
        )

    def reduce_contributions(
        self, epoch_id: str, contributions: Sequence[LegContribution]
    ) -> ShardAccumulator:
        """Fold contributions into a bounded per-corridor ShardAccumulator."""
        grouped: dict[str, list[LegContribution]] = defaultdict(list)
        for item in sorted(contributions, key=lambda c: c.canonical_key):
            grouped[item.corridor].append(item)

        corridors: dict[str, CorridorAccumulator] = {}
        for corridor in sorted(grouped):
            items = grouped[corridor]
            acc = CorridorAccumulator(corridor=corridor, anchor_kpa=items[0].anchor_kpa)
            for item in items:
                if not item.is_eligible:
                    acc = replace(
                        acc,
                        masked_count=acc.masked_count + (1 if item.is_masked else 0),
                        quarantined_count=acc.quarantined_count + (1 if item.quarantined else 0),
                    )
                    continue
                single = CorridorAccumulator(
                    corridor=corridor, anchor_kpa=item.anchor_kpa, active_count=1,
                    scaled_sum_d=_quantize(item.shifted_resistance_kpa),
                    scaled_sum_d2=_quantize(item.shifted_resistance_kpa * item.shifted_resistance_kpa),
                    scaled_grad_sums=(
                        _quantize(item.gradient[0]), _quantize(item.gradient[1]),
                        _quantize(item.gradient[2]), _quantize(item.gradient[3]),
                    ),
                    max_scaled_logit=item.scaled_logit, exp_denom=1.0,
                    weighted_priority_num=item.target_priority,
                )
                acc = self.merge_corridor_accumulators(acc, single)
            corridors[corridor] = acc
        return ShardAccumulator(epoch_id=epoch_id, corridors=corridors)

    def merge_shards(self, shards: Sequence[ShardAccumulator], epoch_id: str) -> ShardAccumulator:
        """Merge multiple shard accumulators regardless of partition layout or arrival order."""
        merged: dict[str, CorridorAccumulator] = {}
        for shard in shards:
            if shard.epoch_id != epoch_id:
                raise ValueError(f"Cross-epoch shard merge forbidden: expected {epoch_id}, got {shard.epoch_id}")
            for corridor in sorted(shard.corridors):
                incoming = shard.corridors[corridor]
                merged[corridor] = (
                    incoming if corridor not in merged
                    else self.merge_corridor_accumulators(merged[corridor], incoming)
                )
        return ShardAccumulator(epoch_id=epoch_id, corridors=merged)

    def retract_contributions(
        self, accumulator: ShardAccumulator, retracted: Sequence[LegContribution]
    ) -> tuple[ShardAccumulator, RetractionDelta]:
        """Subtract a previously merged late shard's exact scaled contributions."""
        updated = dict(accumulator.corridors)
        retracted_active = 0
        touched: set[str] = set()
        retracted_grads = [0.0, 0.0, 0.0, 0.0]

        for item in retracted:
            if not item.is_eligible or item.corridor not in updated:
                continue
            cur = self._recenter_corridor(updated[item.corridor], item.anchor_kpa)
            if cur.active_count <= 0:
                continue
            new_count = cur.active_count - 1
            retracted_active += 1
            touched.add(item.corridor)
            for idx in range(GRAD_DIM):
                retracted_grads[idx] += item.gradient[idx]
            if new_count <= 0:
                updated[item.corridor] = CorridorAccumulator(
                    corridor=item.corridor, anchor_kpa=cur.anchor_kpa,
                    masked_count=cur.masked_count, quarantined_count=cur.quarantined_count,
                )
            else:
                grads = tuple(cur.scaled_grad_sums[i] - _quantize(item.gradient[i]) for i in range(GRAD_DIM))
                updated[item.corridor] = replace(
                    cur,
                    active_count=new_count,
                    scaled_sum_d=cur.scaled_sum_d - _quantize(item.shifted_resistance_kpa),
                    scaled_sum_d2=max(0, cur.scaled_sum_d2 - _quantize(item.shifted_resistance_kpa ** 2)),
                    scaled_grad_sums=(grads[0], grads[1], grads[2], grads[3]),
                )

        delta = RetractionDelta(
            epoch_id=accumulator.epoch_id,
            retracted_active_count=retracted_active,
            retracted_corridors=tuple(sorted(touched)),
            retracted_grad_l2=math.sqrt(compensated_pairwise_fold([g * g for g in retracted_grads])),
        )
        return ShardAccumulator(epoch_id=accumulator.epoch_id, corridors=updated), delta
