"""Unit tests for polar_epoch_store SQLite WAL locking, idempotency, retraction, and rollback."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from icebreak_pair_accum.polar_epoch_store import (
    DEFAULT_INITIAL_RULE,
    EpochNotFoundError,
    PolarEpochRule,
    PolarEpochStore,
    VersionConflictError,
)


def _rule(epoch_id: str, version: int, watermark_delta: int = 600) -> PolarEpochRule:
    return PolarEpochRule(
        epoch_id=epoch_id,
        version=version,
        watermark_ts=DEFAULT_INITIAL_RULE.watermark_ts + watermark_delta,
        baseline_resistance_kpa=1_000_000_000.0,
        max_drift_kpa=390.0,
        temperature=1.15,
        learning_rate=0.06,
        max_grad_norm=2.0,
        decay_rate=0.95,
        parent_epoch_id=DEFAULT_INITIAL_RULE.epoch_id,
    )


class TestPolarEpochStore(unittest.TestCase):
    def test_bootstrap_and_wal_file_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(pathlib.Path(tmpdir) / "polar_epochs.db")
            store = PolarEpochStore(db_path)
            try:
                active = store.get_active_epoch()
                self.assertEqual(active.epoch_id, DEFAULT_INITIAL_RULE.epoch_id)
                self.assertEqual(active.version, 1)
            finally:
                store.close()

            reopened = PolarEpochStore(db_path)
            try:
                self.assertEqual(reopened.get_active_epoch().epoch_id, DEFAULT_INITIAL_RULE.epoch_id)
            finally:
                reopened.close()

    def test_publish_epoch_optimistic_lock_rejects_stale_version(self) -> None:
        store = PolarEpochStore(":memory:")
        try:
            created = store.publish_epoch(_rule("polar-ep-002", 2), expected_version=1, activate=True)
            self.assertEqual(created.version, 2)
            self.assertEqual(store.get_active_epoch().epoch_id, "polar-ep-002")

            with self.assertRaises(VersionConflictError):
                store.publish_epoch(_rule("polar-ep-003", 3), expected_version=1, activate=True)
        finally:
            store.close()

    def test_record_convoy_commit_is_idempotent(self) -> None:
        store = PolarEpochStore(":memory:")
        try:
            rec1, applied1 = store.record_convoy_commit("batch-k1", "polar-ep-001", "dig1", 10, 2, 1, 1)
            rec2, applied2 = store.record_convoy_commit("batch-k1", "polar-ep-001", "dig1", 10, 2, 1, 1)
            self.assertFalse(applied1)
            self.assertTrue(applied2)
            self.assertEqual(rec1.batch_key, rec2.batch_key)
            self.assertEqual(len(store.snapshot().recent_commits), 1)
        finally:
            store.close()

    def test_retract_convoy_commit_marks_retracted_idempotently(self) -> None:
        store = PolarEpochStore(":memory:")
        try:
            store.record_convoy_commit("batch-late", "polar-ep-001", "dig2", 5, 0, 0, 0)
            rec1, already1 = store.retract_convoy_commit("batch-late", reason="delayed_satellite")
            rec2, already2 = store.retract_convoy_commit("batch-late", reason="delayed_satellite")
            self.assertTrue(rec1.retracted)
            self.assertFalse(already1)
            self.assertTrue(already2)
            self.assertEqual(rec2.retract_reason, "delayed_satellite")
            self.assertEqual(store.snapshot().retracted_count, 1)
        finally:
            store.close()

    def test_rollback_to_earlier_epoch_atomically_switches_active(self) -> None:
        store = PolarEpochStore(":memory:")
        try:
            store.publish_epoch(_rule("polar-ep-002", 2), expected_version=1, activate=True)
            rolled = store.rollback_to_epoch(DEFAULT_INITIAL_RULE.epoch_id, reason="drift_regression")
            self.assertEqual(rolled.epoch_id, DEFAULT_INITIAL_RULE.epoch_id)
            self.assertEqual(rolled.activation_reason, "drift_regression")
            self.assertEqual(store.get_active_epoch().epoch_id, DEFAULT_INITIAL_RULE.epoch_id)
        finally:
            store.close()

    def test_rollback_unknown_epoch_raises_not_found(self) -> None:
        store = PolarEpochStore(":memory:")
        try:
            with self.assertRaises(EpochNotFoundError):
                store.rollback_to_epoch("polar-ep-missing")
        finally:
            store.close()

    def test_checkpoint_save_and_optimistic_revision_guard(self) -> None:
        store = PolarEpochStore(":memory:")
        try:
            ckpt1 = store.save_checkpoint(
                epoch_id="polar-ep-001",
                step_count=1,
                weights=(0.34, 0.31, 0.20, 0.15),
                corridor_stats={"ross_east": {"active_count": 4}},
                expected_revision=0,
            )
            self.assertEqual(ckpt1.revision, 1)
            with self.assertRaises(VersionConflictError):
                store.save_checkpoint(
                    epoch_id="polar-ep-001",
                    step_count=2,
                    weights=(0.33, 0.31, 0.20, 0.16),
                    corridor_stats={},
                    expected_revision=0,
                )
            latest = store.get_latest_checkpoint("polar-ep-001")
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest.checkpoint_digest, ckpt1.checkpoint_digest)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
