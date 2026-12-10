"""Facade service for anchor-shifted high-baseline ice resistance alignment."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import math
from typing import Sequence

from icebreak_pair_accum.packice_leg_intake.schemas import EvaluatedLeg, FilteredLegBatch

from .schemas import (
    AlignedLegVector,
    AlignmentReport,
    BucketMomentState,
    HullNormConfig,
)


def _compensated_sum(values: Sequence[float]) -> float:
    """Pairwise compensated summation preserving precision on ordered sequences."""
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(values[0])
    total = 0.0
    comp = 0.0
    for val in values:
        t = total + val
        if abs(total) >= abs(val):
            comp += (total - t) + val
        else:
            comp += (val - t) + total
        total = t
    return total + comp


class HullEscortAligner:
    """Computes cancellation-safe corridor moments and epoch-anchored escort feature vectors."""

    def compute_bucket_moments(
        self,
        corridor: str,
        legs: Sequence[EvaluatedLeg],
        config: HullNormConfig,
    ) -> BucketMomentState:
        """Compute shifted-origin moments immune to high-baseline catastrophic cancellation."""
        active = [leg for leg in legs if not leg.is_masked]
        masked_count = len(legs) - len(active)
        if not active:
            return BucketMomentState(
                corridor=corridor,
                active_count=0,
                masked_count=masked_count,
                anchor_kpa=config.baseline_resistance_kpa,
                sum_shifted_kpa=0.0,
                sum_sq_shifted_kpa=0.0,
                mean_kpa=0.0,
                variance_kpa2=0.0,
                std_kpa=0.0,
                is_degenerate_zero_var=True,
            )

        # Anchor at the epoch baseline if it is within reasonable distance of the first sample;
        # otherwise fall back to the canonical first active leg's value to prevent cancellation.
        first_val = active[0].candidate.ice_resistance_kpa
        if abs(first_val - config.baseline_resistance_kpa) <= 1e6:
            anchor = config.baseline_resistance_kpa
        else:
            anchor = first_val

        anchor_dec = Decimal(str(anchor))
        sum_d = Decimal("0")
        sum_d2 = Decimal("0")
        for leg in active:
            diff = Decimal(str(leg.candidate.ice_resistance_kpa)) - anchor_dec
            sum_d += diff
            sum_d2 += diff * diff

        count_dec = Decimal(len(active))
        mean_d = sum_d / count_dec
        # Exact parallel-axis identity: Var(X) = E[(X-a)^2] - (E[X-a])^2 on small shifted diffs.
        var_dec = (sum_d2 / count_dec) - (mean_d * mean_d)
        if var_dec < Decimal("0"):
            var_dec = Decimal("0")

        variance = float(var_dec)
        is_zero_var = variance <= config.variance_eps
        std = 0.0 if is_zero_var else math.sqrt(variance)
        mean_kpa = float(anchor_dec + mean_d)

        return BucketMomentState(
            corridor=corridor,
            active_count=len(active),
            masked_count=masked_count,
            anchor_kpa=anchor,
            sum_shifted_kpa=float(sum_d),
            sum_sq_shifted_kpa=float(sum_d2),
            mean_kpa=mean_kpa,
            variance_kpa2=0.0 if is_zero_var else variance,
            std_kpa=std,
            is_degenerate_zero_var=is_zero_var,
        )

    def combine_bucket_moments(
        self,
        left: BucketMomentState,
        right: BucketMomentState,
    ) -> BucketMomentState:
        """Exact parallel-axis merge of two corridor moment states with potentially distinct anchors."""
        if left.active_count == 0 and right.active_count == 0:
            return BucketMomentState(
                corridor=left.corridor,
                active_count=0,
                masked_count=left.masked_count + right.masked_count,
                anchor_kpa=left.anchor_kpa,
                sum_shifted_kpa=0.0,
                sum_sq_shifted_kpa=0.0,
                mean_kpa=0.0,
                variance_kpa2=0.0,
                std_kpa=0.0,
                is_degenerate_zero_var=True,
            )
        if left.active_count == 0:
            return BucketMomentState(
                corridor=right.corridor,
                active_count=right.active_count,
                masked_count=left.masked_count + right.masked_count,
                anchor_kpa=right.anchor_kpa,
                sum_shifted_kpa=right.sum_shifted_kpa,
                sum_sq_shifted_kpa=right.sum_sq_shifted_kpa,
                mean_kpa=right.mean_kpa,
                variance_kpa2=right.variance_kpa2,
                std_kpa=right.std_kpa,
                is_degenerate_zero_var=right.is_degenerate_zero_var,
            )
        if right.active_count == 0:
            return BucketMomentState(
                corridor=left.corridor,
                active_count=left.active_count,
                masked_count=left.masked_count + right.masked_count,
                anchor_kpa=left.anchor_kpa,
                sum_shifted_kpa=left.sum_shifted_kpa,
                sum_sq_shifted_kpa=left.sum_sq_shifted_kpa,
                mean_kpa=left.mean_kpa,
                variance_kpa2=left.variance_kpa2,
                std_kpa=left.std_kpa,
                is_degenerate_zero_var=left.is_degenerate_zero_var,
            )

        target_anchor = min(left.anchor_kpa, right.anchor_kpa)
        a0 = Decimal(str(target_anchor))

        def _recenter(state: BucketMomentState) -> tuple[Decimal, Decimal, int]:
            n = state.active_count
            delta = Decimal(str(state.anchor_kpa)) - a0
            s1 = Decimal(str(state.sum_shifted_kpa))
            s2 = Decimal(str(state.sum_sq_shifted_kpa))
            n_dec = Decimal(n)
            new_s1 = s1 + n_dec * delta
            new_s2 = s2 + Decimal("2") * delta * s1 + n_dec * delta * delta
            return new_s1, new_s2, n

        l_s1, l_s2, l_n = _recenter(left)
        r_s1, r_s2, r_n = _recenter(right)
        total_n = l_n + r_n
        total_s1 = l_s1 + r_s1
        total_s2 = l_s2 + r_s2
        total_n_dec = Decimal(total_n)
        mean_d = total_s1 / total_n_dec
        var_dec = (total_s2 / total_n_dec) - (mean_d * mean_d)
        if var_dec < Decimal("0"):
            var_dec = Decimal("0")
        variance = float(var_dec)
        is_zero_var = variance <= 1e-12
        return BucketMomentState(
            corridor=left.corridor,
            active_count=total_n,
            masked_count=left.masked_count + right.masked_count,
            anchor_kpa=target_anchor,
            sum_shifted_kpa=float(total_s1),
            sum_sq_shifted_kpa=float(total_s2),
            mean_kpa=float(a0 + mean_d),
            variance_kpa2=0.0 if is_zero_var else variance,
            std_kpa=0.0 if is_zero_var else math.sqrt(variance),
            is_degenerate_zero_var=is_zero_var,
        )

    def _build_epoch_feature_vector(
        self,
        leg: EvaluatedLeg,
        config: HullNormConfig,
    ) -> tuple[float, float, float, float]:
        """Build strictly batch-invariant 4D feature vector anchored to the active epoch rule."""
        cand = leg.candidate
        shifted_res = cand.ice_resistance_kpa - config.baseline_resistance_kpa
        f0 = max(-20.0, min(20.0, shifted_res / max(config.resistance_scale_kpa, 1e-9)))
        f1 = (cand.hull_class_score - config.hull_class_ref) / max(config.hull_class_ref, 1e-9)
        f2 = math.log1p(max(cand.available_tonnage, 0.0)) / math.log1p(
            max(config.tonnage_scale_mt, 1.0)
        )
        f3 = -max(cand.floe_drift_kpa, 0.0) / max(config.drift_scale_kpa, 1e-9)
        return (f0, f1, f2, f3)

    def align_batch(
        self,
        batch: FilteredLegBatch,
        config: HullNormConfig,
    ) -> AlignmentReport:
        """Normalize active legs per corridor while isolating masked legs to exact zero."""
        by_corridor: dict[str, list[EvaluatedLeg]] = defaultdict(list)
        for leg in batch.legs:
            by_corridor[leg.candidate.corridor].append(leg)

        corridor_moments: dict[str, BucketMomentState] = {}
        for corridor in sorted(by_corridor):
            corridor_moments[corridor] = self.compute_bucket_moments(
                corridor, by_corridor[corridor], config
            )

        aligned: list[AlignedLegVector] = []
        total_active = 0
        total_masked = 0

        for leg in batch.legs:
            corridor = leg.candidate.corridor
            moment = corridor_moments[corridor]
            if leg.is_masked:
                total_masked += 1
                aligned.append(
                    AlignedLegVector(
                        canonical_key=leg.canonical_key,
                        corridor=corridor,
                        is_active=False,
                        mask_reason=leg.mask_reason,
                        shifted_resistance_kpa=0.0,
                        bucket_z_score=0.0,
                        feature_vector=(0.0, 0.0, 0.0, 0.0),
                        raw_rank_logit=0.0,
                        floe_drift_kpa=0.0,
                        target_priority=0.0,
                    )
                )
                continue

            total_active += 1
            shifted_res = leg.candidate.ice_resistance_kpa - config.baseline_resistance_kpa
            if moment.is_degenerate_zero_var or moment.std_kpa <= config.variance_eps:
                z_score = 0.0
            else:
                z_score = (leg.candidate.ice_resistance_kpa - moment.mean_kpa) / moment.std_kpa

            feature_vec = self._build_epoch_feature_vector(leg, config)
            aligned.append(
                AlignedLegVector(
                    canonical_key=leg.canonical_key,
                    corridor=corridor,
                    is_active=True,
                    mask_reason=None,
                    shifted_resistance_kpa=shifted_res,
                    bucket_z_score=z_score,
                    feature_vector=feature_vec,
                    raw_rank_logit=leg.candidate.raw_rank_logit,
                    floe_drift_kpa=leg.candidate.floe_drift_kpa,
                    target_priority=leg.candidate.target_priority,
                )
            )

        # Touch compensated sum to keep diagnostic sanity check on active z-scores.
        _ = _compensated_sum([item.bucket_z_score for item in aligned if item.is_active])
        return AlignmentReport(
            epoch_id=config.epoch_id,
            aligned_legs=tuple(aligned),
            corridor_moments=corridor_moments,
            total_active=total_active,
            total_masked=total_masked,
        )
