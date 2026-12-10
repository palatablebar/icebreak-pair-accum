"""SQLite WAL storage facade for polar epoch rules, commits, and checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import sqlite3
import threading
import time
from typing import Any, Iterator

from .schemas import (
    ConvoyCommitRecord,
    EpochNotFoundError,
    EscortCheckpoint,
    PolarEpochRule,
    StoreError,
    StoreSnapshot,
    VersionConflictError,
)


DEFAULT_INITIAL_RULE = PolarEpochRule(
    epoch_id="polar-ep-001",
    version=1,
    watermark_ts=1_735_689_600,
    baseline_resistance_kpa=1_000_000_000.0,
    max_drift_kpa=420.0,
    temperature=1.25,
    learning_rate=0.08,
    max_grad_norm=2.5,
    decay_rate=0.96,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS polar_epochs (
    epoch_id TEXT PRIMARY KEY, version INTEGER NOT NULL UNIQUE, watermark_ts INTEGER NOT NULL,
    baseline_resistance_kpa REAL NOT NULL, max_drift_kpa REAL NOT NULL, temperature REAL NOT NULL,
    learning_rate REAL NOT NULL, max_grad_norm REAL NOT NULL, decay_rate REAL NOT NULL,
    is_active INTEGER NOT NULL, mode TEXT NOT NULL DEFAULT 'primary', parent_epoch_id TEXT,
    activation_reason TEXT NOT NULL DEFAULT 'bootstrap', created_ts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS convoy_commits (
    batch_key TEXT PRIMARY KEY, epoch_id TEXT NOT NULL, active_digest TEXT NOT NULL,
    active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL, quarantined_count INTEGER NOT NULL,
    future_leaked_count INTEGER NOT NULL, retracted INTEGER NOT NULL DEFAULT 0,
    retract_reason TEXT, committed_ts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS escort_checkpoints (
    revision INTEGER PRIMARY KEY, epoch_id TEXT NOT NULL, step_count INTEGER NOT NULL,
    weights_json TEXT NOT NULL, corridor_stats_json TEXT NOT NULL, corridor_digest TEXT NOT NULL,
    checkpoint_digest TEXT NOT NULL, created_ts INTEGER NOT NULL
);
"""

_INSERT_EPOCH_SQL = (
    "INSERT INTO polar_epochs (epoch_id, version, watermark_ts, baseline_resistance_kpa,"
    " max_drift_kpa, temperature, learning_rate, max_grad_norm, decay_rate, is_active,"
    " mode, parent_epoch_id, activation_reason, created_ts)"
    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);"
)


class PolarEpochStore:
    """Thread-safe SQLite WAL store with BEGIN IMMEDIATE optimistic locking and idempotency."""

    def __init__(self, db_path: str = ":memory:", initial_rule: PolarEpochRule = DEFAULT_INITIAL_RULE) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "busy_timeout=5000", "foreign_keys=ON"):
                self._conn.execute(f"PRAGMA {pragma};")
            self._conn.executescript(_SCHEMA_SQL)
        with self._immediate_tx() as cur:
            if int(cur.execute("SELECT COUNT(*) AS cnt FROM polar_epochs;").fetchone()["cnt"]) == 0:
                cur.execute(_INSERT_EPOCH_SQL, self._epoch_params(initial_rule, initial_rule.version, True))

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                yield cur
            except Exception:
                cur.execute("ROLLBACK;")
                raise
            else:
                cur.execute("COMMIT;")

    def _epoch_params(self, rule: PolarEpochRule, version: int, activate: bool) -> tuple[Any, ...]:
        return (
            rule.epoch_id, version, rule.watermark_ts, rule.baseline_resistance_kpa,
            rule.max_drift_kpa, rule.temperature, rule.learning_rate, rule.max_grad_norm,
            rule.decay_rate, 1 if activate else 0, rule.mode, rule.parent_epoch_id,
            rule.activation_reason, int(time.time()),
        )

    def _row_to_epoch(self, row: sqlite3.Row) -> PolarEpochRule:
        return PolarEpochRule(
            epoch_id=str(row["epoch_id"]), version=int(row["version"]),
            watermark_ts=int(row["watermark_ts"]),
            baseline_resistance_kpa=float(row["baseline_resistance_kpa"]),
            max_drift_kpa=float(row["max_drift_kpa"]), temperature=float(row["temperature"]),
            learning_rate=float(row["learning_rate"]), max_grad_norm=float(row["max_grad_norm"]),
            decay_rate=float(row["decay_rate"]), is_active=bool(row["is_active"]),
            mode=str(row["mode"]), parent_epoch_id=row["parent_epoch_id"],
            activation_reason=str(row["activation_reason"]),
        )

    def _row_to_commit(self, row: sqlite3.Row) -> ConvoyCommitRecord:
        return ConvoyCommitRecord(
            batch_key=str(row["batch_key"]), epoch_id=str(row["epoch_id"]),
            active_digest=str(row["active_digest"]), active_count=int(row["active_count"]),
            masked_count=int(row["masked_count"]), quarantined_count=int(row["quarantined_count"]),
            future_leaked_count=int(row["future_leaked_count"]), retracted=bool(row["retracted"]),
            retract_reason=row["retract_reason"], committed_ts=int(row["committed_ts"]),
        )

    def _row_to_checkpoint(self, row: sqlite3.Row) -> EscortCheckpoint:
        return EscortCheckpoint(
            revision=int(row["revision"]), epoch_id=str(row["epoch_id"]),
            step_count=int(row["step_count"]),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            corridor_stats=json.loads(row["corridor_stats_json"]),
            corridor_digest=str(row["corridor_digest"]),
            checkpoint_digest=str(row["checkpoint_digest"]), created_ts=int(row["created_ts"]),
        )

    def get_active_epoch(self) -> PolarEpochRule:
        with self._lock:
            row = self._conn.execute("SELECT * FROM polar_epochs WHERE is_active = 1 LIMIT 1;").fetchone()
            if row is None:
                raise EpochNotFoundError("No active polar epoch rule configured")
            return self._row_to_epoch(row)

    def get_epoch(self, epoch_id: str) -> PolarEpochRule:
        with self._lock:
            row = self._conn.execute("SELECT * FROM polar_epochs WHERE epoch_id = ?;", (epoch_id,)).fetchone()
            if row is None:
                raise EpochNotFoundError(f"Epoch rule not found: {epoch_id}")
            return self._row_to_epoch(row)

    def publish_epoch(self, rule: PolarEpochRule, expected_version: int, activate: bool = True) -> PolarEpochRule:
        """Publish a new epoch rule using BEGIN IMMEDIATE optimistic version locking."""
        with self._immediate_tx() as cur:
            current_max = int(cur.execute("SELECT COALESCE(MAX(version), 0) AS v FROM polar_epochs;").fetchone()["v"])
            if current_max != expected_version:
                raise VersionConflictError(f"Epoch version conflict: expected {expected_version}, actual {current_max}")
            if activate:
                cur.execute("UPDATE polar_epochs SET is_active = 0 WHERE is_active = 1;")
            try:
                cur.execute(_INSERT_EPOCH_SQL, self._epoch_params(rule, current_max + 1, activate))
            except sqlite3.IntegrityError as exc:
                raise VersionConflictError(f"Duplicate epoch id or version: {exc}") from exc
            created = cur.execute("SELECT * FROM polar_epochs WHERE epoch_id = ?;", (rule.epoch_id,)).fetchone()
            return self._row_to_epoch(created)

    def rollback_to_epoch(self, target_epoch_id: str, reason: str = "manual_rollback") -> PolarEpochRule:
        """Atomically activate an earlier polar epoch rule."""
        with self._immediate_tx() as cur:
            if cur.execute("SELECT 1 FROM polar_epochs WHERE epoch_id = ?;", (target_epoch_id,)).fetchone() is None:
                raise EpochNotFoundError(f"Cannot rollback to unknown epoch: {target_epoch_id}")
            cur.execute("UPDATE polar_epochs SET is_active = 0 WHERE is_active = 1;")
            cur.execute(
                "UPDATE polar_epochs SET is_active = 1, activation_reason = ? WHERE epoch_id = ?;",
                (reason, target_epoch_id),
            )
            updated = cur.execute("SELECT * FROM polar_epochs WHERE epoch_id = ?;", (target_epoch_id,)).fetchone()
            return self._row_to_epoch(updated)

    def record_convoy_commit(
        self, batch_key: str, epoch_id: str, active_digest: str,
        active_count: int, masked_count: int, quarantined_count: int, future_leaked_count: int,
    ) -> tuple[ConvoyCommitRecord, bool]:
        """Idempotently record a convoy batch commit; returns (record, already_applied)."""
        if not batch_key.strip():
            raise StoreError("batch_key must be non-empty")
        with self._immediate_tx() as cur:
            existing = cur.execute("SELECT * FROM convoy_commits WHERE batch_key = ?;", (batch_key,)).fetchone()
            if existing is not None:
                return self._row_to_commit(existing), True
            cur.execute(
                "INSERT INTO convoy_commits VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL, ?);",
                (batch_key, epoch_id, active_digest, active_count, masked_count, quarantined_count, future_leaked_count, int(time.time())),
            )
            created = cur.execute("SELECT * FROM convoy_commits WHERE batch_key = ?;", (batch_key,)).fetchone()
            return self._row_to_commit(created), False

    def retract_convoy_commit(self, batch_key: str, reason: str = "late_shard_retraction") -> tuple[ConvoyCommitRecord, bool]:
        """Idempotently mark a previously committed batch as retracted."""
        with self._immediate_tx() as cur:
            existing = cur.execute("SELECT * FROM convoy_commits WHERE batch_key = ?;", (batch_key,)).fetchone()
            if existing is None:
                raise StoreError(f"Cannot retract unknown batch_key: {batch_key}")
            if int(existing["retracted"]) == 1:
                return self._row_to_commit(existing), True
            cur.execute("UPDATE convoy_commits SET retracted = 1, retract_reason = ? WHERE batch_key = ?;", (reason, batch_key))
            updated = cur.execute("SELECT * FROM convoy_commits WHERE batch_key = ?;", (batch_key,)).fetchone()
            return self._row_to_commit(updated), False

    def save_checkpoint(
        self, epoch_id: str, step_count: int, weights: tuple[float, ...],
        corridor_stats: dict[str, dict[str, Any]], expected_revision: int | None = None,
    ) -> EscortCheckpoint:
        """Persist an escort checkpoint with optional optimistic revision checking."""
        weights_json = json.dumps([round(float(w), 12) for w in weights], separators=(",", ":"))
        corridor_json = json.dumps(corridor_stats, sort_keys=True, separators=(",", ":"))
        corridor_digest = hashlib.sha256(corridor_json.encode("utf-8")).hexdigest()[:16]
        checkpoint_digest = hashlib.sha256(
            f"{epoch_id}|{step_count}|{weights_json}|{corridor_digest}".encode("utf-8")
        ).hexdigest()[:16]

        with self._immediate_tx() as cur:
            current_rev = int(cur.execute("SELECT COALESCE(MAX(revision), 0) AS r FROM escort_checkpoints;").fetchone()["r"])
            if expected_revision is not None and current_rev != expected_revision:
                raise VersionConflictError(f"Checkpoint revision conflict: expected {expected_revision}, actual {current_rev}")
            next_rev = current_rev + 1
            cur.execute(
                "INSERT INTO escort_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?);",
                (next_rev, epoch_id, step_count, weights_json, corridor_json, corridor_digest, checkpoint_digest, int(time.time())),
            )
            created = cur.execute("SELECT * FROM escort_checkpoints WHERE revision = ?;", (next_rev,)).fetchone()
            return self._row_to_checkpoint(created)

    def get_latest_checkpoint(self, epoch_id: str | None = None) -> EscortCheckpoint | None:
        with self._lock:
            if epoch_id is None:
                row = self._conn.execute("SELECT * FROM escort_checkpoints ORDER BY revision DESC LIMIT 1;").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM escort_checkpoints WHERE epoch_id = ? ORDER BY revision DESC LIMIT 1;",
                    (epoch_id,),
                ).fetchone()
            return None if row is None else self._row_to_checkpoint(row)

    def snapshot(self, commit_limit: int = 25) -> StoreSnapshot:
        """Return bounded audit snapshot without materializing unbounded history."""
        with self._lock:
            epoch_rows = self._conn.execute("SELECT * FROM polar_epochs ORDER BY version ASC;").fetchall()
            commit_rows = self._conn.execute(
                "SELECT * FROM convoy_commits ORDER BY rowid DESC LIMIT ?;", (max(1, int(commit_limit)),)
            ).fetchall()
            retracted_cnt = int(
                self._conn.execute("SELECT COUNT(*) AS c FROM convoy_commits WHERE retracted = 1;").fetchone()["c"]
            )
            return StoreSnapshot(
                active_epoch=self.get_active_epoch(),
                latest_checkpoint=self.get_latest_checkpoint(),
                epochs=tuple(self._row_to_epoch(r) for r in epoch_rows),
                recent_commits=tuple(self._row_to_commit(r) for r in commit_rows),
                retracted_count=retracted_cnt,
            )
