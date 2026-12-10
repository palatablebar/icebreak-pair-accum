"""Facade service for Phase-2 dynamic mixed-length multi-corridor bucket packing.

The planner never changes numerical semantics: it only carves a canonically filtered
batch into deterministic corridor sub-batches that the existing batch-invariant
pipeline reduces independently before exact associative re-merging. A single
submission therefore keeps one idempotent commit record while every corridor is
computed in full isolation from its peers.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from icebreak_pair_accum.convoy_rank_merge.facade import compensated_pairwise_fold
from icebreak_pair_accum.floe_drift_arbiter.schemas import FloeWeightDecision
from icebreak_pair_accum.packice_leg_intake.facade import LegIntakeFacade
from icebreak_pair_accum.packice_leg_intake.schemas import EvaluatedLeg, FilteredLegBatch

from .schemas import (
    PACKING_MODE_CORRIDOR_ISOLATED,
    PACKING_MODE_MIXED,
    SUPPORTED_PACKING_MODES,
    CorridorPack,
    CorridorRanking,
    CorridorRankingEntry,
    PackingError,
    PackingPlan,
)

MIXED_PACK_LABEL = "*"


class BucketPackingPlanner:
    """Plans mixed vs corridor-isolated packing and builds per-corridor ranking ledgers."""

    def __init__(self, intake: LegIntakeFacade | None = None) -> None:
        self._intake = intake or LegIntakeFacade()

    def _grouped(self, batch: FilteredLegBatch) -> dict[str, tuple[EvaluatedLeg, ...]]:
        return self._intake.partition_by_corridor(batch)

    def plan_packing(
        self,
        batch: FilteredLegBatch,
        packing_mode: str = PACKING_MODE_CORRIDOR_ISOLATED,
    ) -> PackingPlan:
        """Split a filtered batch into deterministic packs according to the requested mode."""
        if packing_mode not in SUPPORTED_PACKING_MODES:
            raise PackingError(
                f"Unsupported packing_mode {packing_mode!r}; expected one of {SUPPORTED_PACKING_MODES}"
            )

        if packing_mode == PACKING_MODE_MIXED:
            return PackingPlan(
                packing_mode=packing_mode,
                corridor_packs=(
                    CorridorPack(
                        corridor=MIXED_PACK_LABEL,
                        legs=batch.legs,
                        active_count=batch.summary.active_count,
                        masked_count=batch.summary.masked_count,
                    ),
                ),
                active_count=batch.summary.active_count,
                masked_count=batch.summary.masked_count,
                corridor_count=len(self._grouped(batch)),
            )

        packs: list[CorridorPack] = []
        for corridor, legs in self._grouped(batch).items():
            active_count = sum(1 for leg in legs if not leg.is_masked)
            packs.append(
                CorridorPack(
                    corridor=corridor,
                    legs=legs,
                    active_count=active_count,
                    masked_count=len(legs) - active_count,
                )
            )
        return PackingPlan(
            packing_mode=packing_mode,
            corridor_packs=tuple(packs),
            active_count=batch.summary.active_count,
            masked_count=batch.summary.masked_count,
            corridor_count=len(packs),
        )

    def _build_ranking(
        self,
        corridor: str,
        legs: Sequence[EvaluatedLeg],
        verdicts: dict[tuple[str, int, str], FloeWeightDecision],
    ) -> CorridorRanking:
        active_rows: list[tuple[EvaluatedLeg, float]] = []
        isolated_entries: list[CorridorRankingEntry] = []

        for leg in legs:
            verdict = verdicts.get(leg.canonical_key)
            if verdict is not None and verdict.is_eligible:
                active_rows.append((leg, verdict.group_weight))
                continue
            if leg.is_masked:
                status, reason = "masked", leg.mask_reason
            else:
                status, reason = "quarantined", verdict.quarantine_reason if verdict else None
            isolated_entries.append(
                CorridorRankingEntry(
                    rank=0,
                    canonical_key=leg.canonical_key,
                    vessel_id=leg.candidate.vessel_id,
                    group_weight=0.0,
                    raw_rank_logit=leg.candidate.raw_rank_logit,
                    status=status,
                    isolation_reason=reason,
                )
            )

        # Weight-desc primary order, canonical key tie-break -> ranking independent of arrival order.
        active_rows.sort(key=lambda row: (-row[1], row[0].canonical_key))
        entries: list[CorridorRankingEntry] = []
        for idx, (leg, weight) in enumerate(active_rows, start=1):
            entries.append(
                CorridorRankingEntry(
                    rank=idx,
                    canonical_key=leg.canonical_key,
                    vessel_id=leg.candidate.vessel_id,
                    group_weight=weight,
                    raw_rank_logit=leg.candidate.raw_rank_logit,
                    status="active",
                    isolation_reason=None,
                )
            )
        entries.extend(isolated_entries)
        return CorridorRanking(
            corridor=corridor,
            active_rank_count=len(active_rows),
            isolated_count=len(isolated_entries),
            weight_sum=compensated_pairwise_fold([row[1] for row in active_rows]),
            entries=tuple(entries),
        )

    def build_corridor_rankings(
        self,
        filtered: FilteredLegBatch,
        decisions: Sequence[FloeWeightDecision],
    ) -> dict[str, CorridorRanking]:
        """Build deterministic per-corridor ranking ledgers with isolated rows excluded from ranks."""
        verdicts = {decision.canonical_key: decision for decision in decisions}
        return {
            corridor: self._build_ranking(corridor, legs, verdicts)
            for corridor, legs in self._grouped(filtered).items()
        }

    def _isolation_from_grouping(
        self,
        filtered: FilteredLegBatch,
        grouped: dict[str, tuple[EvaluatedLeg, ...]],
        verdicts: dict[tuple[str, int, str], FloeWeightDecision],
    ) -> dict[str, object]:
        per_corridor: dict[str, dict[str, object]] = {}
        total_quarantined = 0
        quarantine_totals: Counter[str] = Counter()
        for corridor, legs in grouped.items():
            masked_breakdown: Counter[str] = Counter()
            quarantine_breakdown: Counter[str] = Counter()
            active_count = 0
            quarantined = 0
            for leg in legs:
                if leg.is_masked:
                    masked_breakdown[leg.mask_reason or "unknown_mask"] += 1
                    continue
                verdict = verdicts.get(leg.canonical_key)
                if verdict is not None and verdict.quarantined:
                    quarantined += 1
                    reason = verdict.quarantine_reason or "unknown_quarantine"
                    quarantine_breakdown[reason] += 1
                    quarantine_totals[reason] += 1
                else:
                    active_count += 1
            total_quarantined += quarantined
            per_corridor[corridor] = {
                "active_count": active_count,
                "masked_count": sum(masked_breakdown.values()),
                "quarantined_count": quarantined,
                "mask_breakdown": dict(sorted(masked_breakdown.items())),
                "quarantine_breakdown": dict(sorted(quarantine_breakdown.items())),
            }

        return {
            "future_leaked_count": filtered.summary.future_leaked_count,
            "masked_count": filtered.summary.masked_count,
            "mask_breakdown": dict(filtered.summary.mask_breakdown),
            "quarantined_count": total_quarantined,
            "quarantine_breakdown": dict(sorted(quarantine_totals.items())),
            "per_corridor": per_corridor,
        }

    def summarize_isolation(
        self,
        filtered: FilteredLegBatch,
        decisions: Sequence[FloeWeightDecision],
        plan: PackingPlan,
    ) -> dict[str, object]:
        """Aggregate watermark, mask, padding, ice-lock, and quarantine counters per corridor and in total.

        Counters are derived from the original filtered batch, so they stay truthful regardless
        of whether packs were mixed or corridor-isolated.
        """
        verdicts = {decision.canonical_key: decision for decision in decisions}
        return self._isolation_from_grouping(filtered, self._grouped(filtered), verdicts)

    def plan_rank_and_isolate(
        self,
        filtered: FilteredLegBatch,
        decisions: Sequence[FloeWeightDecision],
        packing_mode: str,
    ) -> tuple[PackingPlan, dict[str, CorridorRanking], dict[str, object]]:
        """Produce packing plan, ranking ledgers, and isolation summary with one shared partition.

        The hot submission path calls this so the batch is partitioned by corridor only once and
        the arbiter decision index is built only once.
        """
        if packing_mode not in SUPPORTED_PACKING_MODES:
            raise PackingError(
                f"Unsupported packing_mode {packing_mode!r}; expected one of {SUPPORTED_PACKING_MODES}"
            )
        grouped = self._grouped(filtered)
        verdicts = {decision.canonical_key: decision for decision in decisions}

        if packing_mode == PACKING_MODE_MIXED:
            plan = PackingPlan(
                packing_mode=packing_mode,
                corridor_packs=(
                    CorridorPack(
                        corridor=MIXED_PACK_LABEL,
                        legs=filtered.legs,
                        active_count=filtered.summary.active_count,
                        masked_count=filtered.summary.masked_count,
                    ),
                ),
                active_count=filtered.summary.active_count,
                masked_count=filtered.summary.masked_count,
                corridor_count=len(grouped),
            )
        else:
            packs: list[CorridorPack] = []
            for corridor, legs in grouped.items():
                active_count = sum(1 for leg in legs if not leg.is_masked)
                packs.append(
                    CorridorPack(
                        corridor=corridor,
                        legs=legs,
                        active_count=active_count,
                        masked_count=len(legs) - active_count,
                    )
                )
            plan = PackingPlan(
                packing_mode=packing_mode,
                corridor_packs=tuple(packs),
                active_count=filtered.summary.active_count,
                masked_count=filtered.summary.masked_count,
                corridor_count=len(packs),
            )

        rankings = {
            corridor: self._build_ranking(corridor, legs, verdicts)
            for corridor, legs in grouped.items()
        }
        isolation = self._isolation_from_grouping(filtered, grouped, verdicts)
        return plan, rankings, isolation
