"""Facade service for floe drift anomaly quarantine and max-shifted weight normalization."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Sequence

from icebreak_pair_accum.packice_leg_intake.schemas import EvaluatedLeg, FilteredLegBatch

from .schemas import ArbiterConfig, DriftAuditReport, FloeWeightDecision


def _pairwise_tree_sum(values: Sequence[float]) -> float:
    """Deterministic binary tree sum avoiding left-fold drift on normalized weight denominators."""
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(values[0])
    mid = n // 2
    return _pairwise_tree_sum(values[:mid]) + _pairwise_tree_sum(values[mid:])


class FloeDriftArbiter:
    """Quarantines extreme floe-drift legs and computes overflow/underflow-safe ranking weights."""

    def _quarantine_reason(self, leg: EvaluatedLeg, config: ArbiterConfig) -> str | None:
        cand = leg.candidate
        if not math.isfinite(cand.floe_drift_kpa) or cand.floe_drift_kpa < 0.0:
            return "invalid_floe_drift"
        if cand.floe_drift_kpa > config.max_drift_kpa:
            return "extreme_floe_pressure"
        if not math.isfinite(cand.raw_rank_logit):
            return "non_finite_rank_logit"
        return None

    def compute_safe_weights(
        self,
        logits: Sequence[float],
        temperature: float = 1.0,
        underflow_floor: float = -700.0,
    ) -> tuple[float, ...]:
        """Compute max-shifted exponential weights safe for logits beyond +/-1000."""
        if not logits:
            return ()
        temp = max(float(temperature), 1e-9)
        scaled = [float(v) / temp for v in logits]
        max_val = max(scaled)
        raw_exps = [
            0.0 if (val - max_val) < underflow_floor else math.exp(val - max_val)
            for val in scaled
        ]
        denom = _pairwise_tree_sum(raw_exps)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(logits)
            return tuple(uniform for _ in logits)
        return tuple(val / denom for val in raw_exps)

    def combine_shifted_exp_pair(
        self,
        max_a: float,
        denom_a: float,
        max_b: float,
        denom_b: float,
        underflow_floor: float = -700.0,
    ) -> tuple[float, float, float, float]:
        """Merge two shifted-max exponential accumulators without overflow or underflow.

        Returns (merged_max, merged_denom, scale_a, scale_b).
        """
        if denom_a <= 0.0 and denom_b <= 0.0:
            return (0.0, 0.0, 0.0, 0.0)
        if denom_a <= 0.0:
            return (max_b, denom_b, 0.0, 1.0)
        if denom_b <= 0.0:
            return (max_a, denom_a, 1.0, 0.0)
        merged_max = max(max_a, max_b)
        diff_a = max_a - merged_max
        diff_b = max_b - merged_max
        scale_a = 0.0 if diff_a < underflow_floor else math.exp(diff_a)
        scale_b = 0.0 if diff_b < underflow_floor else math.exp(diff_b)
        merged_denom = denom_a * scale_a + denom_b * scale_b
        return (merged_max, merged_denom, scale_a, scale_b)

    def arbitrate_batch(
        self,
        batch: FilteredLegBatch,
        config: ArbiterConfig,
    ) -> DriftAuditReport:
        """Quarantine anomalous floe legs and compute group weights for eligible convoy legs."""
        temp = max(float(config.temperature), 1e-9)
        warn_threshold = config.max_drift_kpa * config.drift_warn_ratio

        masked_count = 0
        quarantine_counts: Counter[str] = Counter()
        eligible_by_corridor: dict[str, list[EvaluatedLeg]] = defaultdict(list)
        prelim_status: dict[tuple[str, int, str], tuple[bool, bool, str | None]] = {}

        for leg in batch.legs:
            if leg.is_masked:
                masked_count += 1
                prelim_status[leg.canonical_key] = (False, False, None)
                continue
            q_reason = self._quarantine_reason(leg, config)
            if q_reason is not None:
                quarantine_counts[q_reason] += 1
                prelim_status[leg.canonical_key] = (False, True, q_reason)
                continue
            prelim_status[leg.canonical_key] = (True, False, None)
            eligible_by_corridor[leg.candidate.corridor].append(leg)

        corridor_weights: dict[tuple[str, int, str], float] = {}
        corridor_max_logits: dict[str, float] = {}
        corridor_weight_sums: dict[str, float] = {}

        for corridor in sorted(eligible_by_corridor):
            group = eligible_by_corridor[corridor]
            logits = [item.candidate.raw_rank_logit for item in group]
            weights = self.compute_safe_weights(
                logits,
                temperature=temp,
                underflow_floor=config.underflow_floor,
            )
            corridor_max_logits[corridor] = max(v / temp for v in logits)
            corridor_weight_sums[corridor] = _pairwise_tree_sum(weights)
            for item, weight in zip(group, weights):
                corridor_weights[item.canonical_key] = weight

        decisions: list[FloeWeightDecision] = []
        eligible_count = 0
        quarantined_count = 0

        for leg in batch.legs:
            is_eligible, quarantined, q_reason = prelim_status[leg.canonical_key]
            if is_eligible:
                eligible_count += 1
                scaled_logit = leg.candidate.raw_rank_logit / temp
                weight = corridor_weights.get(leg.canonical_key, 0.0)
                reroute = leg.candidate.floe_drift_kpa >= warn_threshold
            else:
                if quarantined:
                    quarantined_count += 1
                scaled_logit = 0.0
                weight = 0.0
                reroute = quarantined

            decisions.append(
                FloeWeightDecision(
                    canonical_key=leg.canonical_key,
                    corridor=leg.candidate.corridor,
                    is_eligible=is_eligible,
                    quarantined=quarantined,
                    quarantine_reason=q_reason,
                    scaled_logit=scaled_logit,
                    group_weight=weight,
                    reroute_recommended=reroute,
                )
            )

        return DriftAuditReport(
            epoch_id=config.epoch_id,
            decisions=tuple(decisions),
            eligible_count=eligible_count,
            quarantined_count=quarantined_count,
            masked_count=masked_count,
            corridor_max_logits=corridor_max_logits,
            corridor_weight_sums=corridor_weight_sums,
            quarantine_breakdown=dict(sorted(quarantine_counts.items())),
        )
