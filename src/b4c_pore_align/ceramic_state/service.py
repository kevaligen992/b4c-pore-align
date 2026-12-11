"""SQLite WAL state store for rule versioning, idempotency, checkpoints, and shard rollback."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import sqlite3
from typing import Any

from .contracts import (
    AdmissionRosterSnapshot,
    BatchReceipt,
    CeramicStateError,
    CheckpointSnapshot,
    IdempotencyConflictError,
    RevisionConflictError,
    RuleVersionConflictError,
    ShardLedgerEntry,
    SinterRuleRecord,
)


def compute_payload_digest(payload: Any) -> str:
    """Compute canonical SHA-256 hex digest for idempotent batch verification."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS sinter_rules (rule_version TEXT PRIMARY KEY, profile_version TEXT NOT NULL, "
    "ridge_lambda REAL NOT NULL, learning_rate REAL NOT NULL, max_grad_norm REAL NOT NULL, "
    "is_active INTEGER NOT NULL DEFAULT 0, activated_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS model_checkpoints (rule_version TEXT PRIMARY KEY, profile_version TEXT NOT NULL, "
    "revision INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, total_weight REAL NOT NULL, "
    "aligned_billets INTEGER NOT NULL, quarantined_billets INTEGER NOT NULL, metadata_json TEXT NOT NULL, updated_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS checkpoint_history (id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version TEXT NOT NULL, "
    "revision INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL, total_weight REAL NOT NULL, "
    "aligned_billets INTEGER NOT NULL, quarantined_billets INTEGER NOT NULL, event_type TEXT NOT NULL, updated_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_receipts (batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, "
    "rule_version TEXT NOT NULL, checkpoint_revision INTEGER NOT NULL, result_json TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS shard_records (id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, "
    "die_id TEXT NOT NULL, rule_version TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active', "
    "billet_count INTEGER NOT NULL, payload_json TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE(batch_id, die_id));"
    "CREATE TABLE IF NOT EXISTS retraction_log (id INTEGER PRIMARY KEY AUTOINCREMENT, die_id TEXT NOT NULL, "
    "rule_version TEXT NOT NULL, reason TEXT NOT NULL, affected_batches INTEGER NOT NULL, "
    "rebuilt_revision INTEGER NOT NULL, retracted_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS admission_roster_entries (id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "rule_version TEXT NOT NULL, billet_id TEXT NOT NULL, profile_version TEXT NOT NULL DEFAULT '', "
    "source_batch_id TEXT NOT NULL DEFAULT '', ordinal INTEGER NOT NULL DEFAULT 0, "
    "canonical_key_json TEXT NOT NULL DEFAULT '[]', die_id TEXT NOT NULL DEFAULT '', "
    "additive_grade TEXT NOT NULL DEFAULT 'standard', nano_aid INTEGER NOT NULL DEFAULT 0, "
    "action TEXT NOT NULL, reason_code TEXT NOT NULL DEFAULT '', original_weight REAL NOT NULL DEFAULT 0.0, "
    "effective_weight REAL NOT NULL DEFAULT 0.0, entry_json TEXT NOT NULL DEFAULT '{}', updated_at TEXT NOT NULL, "
    "UNIQUE(rule_version, billet_id));"
    "CREATE INDEX IF NOT EXISTS idx_admission_roster_rule ON admission_roster_entries(rule_version, id);"
    "CREATE TABLE IF NOT EXISTS admission_roster_meta (rule_version TEXT PRIMARY KEY, "
    "profile_version TEXT NOT NULL, roster_digest TEXT NOT NULL, scope TEXT NOT NULL DEFAULT 'full', "
    "reconciliation_json TEXT NOT NULL DEFAULT '{}', updated_at TEXT NOT NULL);"
)


class CeramicStateStore:
    """Thread-safe SQLite WAL repository for ceramic sintering state."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._closed = False
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        if self._db_path != ":memory:":
            cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._conn.close()

    def activate_rule(
        self, rule_version: str, profile_version: str, ridge_lambda: float = 0.08,
        learning_rate: float = 0.15, max_grad_norm: float = 2.5, feature_dim: int = 4,
    ) -> tuple[SinterRuleRecord, CheckpointSnapshot]:
        """Register or switch active sintering rule and initialize checkpoint if absent."""
        now = _utc_now()
        with self._conn:
            self._conn.execute("UPDATE sinter_rules SET is_active = 0")
            self._conn.execute(
                "INSERT INTO sinter_rules VALUES (?, ?, ?, ?, ?, 1, ?) "
                "ON CONFLICT(rule_version) DO UPDATE SET profile_version=excluded.profile_version, "
                "ridge_lambda=excluded.ridge_lambda, learning_rate=excluded.learning_rate, "
                "max_grad_norm=excluded.max_grad_norm, is_active=1, activated_at=excluded.activated_at",
                (rule_version, profile_version, ridge_lambda, learning_rate, max_grad_norm, now),
            )
            exists = self._conn.execute(
                "SELECT 1 FROM model_checkpoints WHERE rule_version = ?", (rule_version,)
            ).fetchone()
            if exists is None:
                zeros = json.dumps([0.0] * feature_dim)
                meta = json.dumps({"origin": "rule_activation"})
                self._conn.execute(
                    "INSERT INTO model_checkpoints VALUES (?, ?, 0, ?, 0.0, 0.0, 0, 0, ?, ?)",
                    (rule_version, profile_version, zeros, meta, now),
                )
                self._conn.execute(
                    "INSERT INTO checkpoint_history (rule_version, revision, weights_json, bias, "
                    "total_weight, aligned_billets, quarantined_billets, event_type, updated_at) "
                    "VALUES (?, 0, ?, 0.0, 0.0, 0, 0, 'init', ?)",
                    (rule_version, zeros, now),
                )
        rule, ckpt = self.get_active_rule(), self.get_checkpoint(rule_version)
        assert rule is not None and ckpt is not None
        return rule, ckpt

    def get_active_rule(self) -> SinterRuleRecord | None:
        row = self._conn.execute("SELECT * FROM sinter_rules WHERE is_active = 1").fetchone()
        if row is None:
            return None
        return SinterRuleRecord(
            row["rule_version"], row["profile_version"], float(row["ridge_lambda"]),
            float(row["learning_rate"]), float(row["max_grad_norm"]),
            bool(row["is_active"]), row["activated_at"],
        )

    def ensure_rule_active(self, rule_version: str) -> SinterRuleRecord:
        active = self.get_active_rule()
        if active is None or active.rule_version != rule_version:
            current = active.rule_version if active else "none"
            raise RuleVersionConflictError(
                f"Requested rule_version '{rule_version}' does not match active rule '{current}'"
            )
        return active

    def get_checkpoint(self, rule_version: str) -> CheckpointSnapshot | None:
        row = self._conn.execute(
            "SELECT * FROM model_checkpoints WHERE rule_version = ?", (rule_version,)
        ).fetchone()
        if row is None:
            return None
        return CheckpointSnapshot(
            rule_version=row["rule_version"], profile_version=row["profile_version"],
            revision=int(row["revision"]),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            bias=float(row["bias"]), total_weight=float(row["total_weight"]),
            aligned_billets=int(row["aligned_billets"]),
            quarantined_billets=int(row["quarantined_billets"]),
            metadata=json.loads(row["metadata_json"]), updated_at=row["updated_at"],
        )

    def list_checkpoint_history(self, rule_version: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM checkpoint_history " + (
            "WHERE rule_version = ? ORDER BY id ASC" if rule_version else "ORDER BY id ASC"
        )
        rows = self._conn.execute(sql, (rule_version,) if rule_version else ()).fetchall()
        return [
            {
                "rule_version": r["rule_version"], "revision": int(r["revision"]),
                "weights": json.loads(r["weights_json"]), "bias": float(r["bias"]),
                "total_weight": float(r["total_weight"]), "aligned_billets": int(r["aligned_billets"]),
                "quarantined_billets": int(r["quarantined_billets"]),
                "event_type": r["event_type"], "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def lookup_receipt(self, batch_id: str, payload_digest: str) -> BatchReceipt | None:
        row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        if row["payload_digest"] != payload_digest:
            raise IdempotencyConflictError(
                f"Batch '{batch_id}' already committed with a different payload digest"
            )
        return BatchReceipt(
            row["batch_id"], row["payload_digest"], row["rule_version"],
            int(row["checkpoint_revision"]), True, json.loads(row["result_json"]),
        )

    def _update_checkpoint_locked(
        self, rule_version: str, profile_version: str, expected_rev: int, weights: tuple[float, ...],
        bias: float, total_weight: float, aligned: int, quarantined: int,
        metadata: dict[str, Any], event_type: str, now: str,
    ) -> int:
        new_rev = expected_rev + 1
        w_json = json.dumps(list(weights))
        m_json = json.dumps(metadata, sort_keys=True, ensure_ascii=False)
        cur = self._conn.execute(
            "UPDATE model_checkpoints SET profile_version=?, revision=?, weights_json=?, bias=?, "
            "total_weight=?, aligned_billets=?, quarantined_billets=?, metadata_json=?, updated_at=? "
            "WHERE rule_version=? AND revision=?",
            (profile_version, new_rev, w_json, bias, total_weight, aligned, quarantined,
             m_json, now, rule_version, expected_rev),
        )
        if cur.rowcount != 1:
            current = self.get_checkpoint(rule_version)
            actual = current.revision if current else -1
            raise RevisionConflictError(
                f"Optimistic lock conflict for rule '{rule_version}': expected {expected_rev}, actual {actual}"
            )
        self._conn.execute(
            "INSERT INTO checkpoint_history (rule_version, revision, weights_json, bias, total_weight, "
            "aligned_billets, quarantined_billets, event_type, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (rule_version, new_rev, w_json, bias, total_weight, aligned, quarantined, event_type, now),
        )
        return new_rev

    def commit_checkpoint_and_receipt(
        self, *, batch_id: str, payload_digest: str, rule_version: str, profile_version: str,
        expected_revision: int, weights: tuple[float, ...], bias: float, total_weight: float,
        aligned_billets: int, quarantined_billets: int, shard_payloads: dict[str, list[dict[str, Any]]],
        result_payload: dict[str, Any], metadata: dict[str, Any] | None = None,
        event_type: str = "align_commit",
    ) -> CheckpointSnapshot:
        """Atomically advance checkpoint with optimistic lock and persist idempotent receipt."""
        now = _utc_now()
        with self._conn:
            new_rev = self._update_checkpoint_locked(
                rule_version, profile_version, expected_revision, weights, bias,
                total_weight, aligned_billets, quarantined_billets, metadata or {}, event_type, now,
            )
            stored_result = {**result_payload, "checkpoint_revision": new_rev}
            self._conn.execute(
                "INSERT INTO batch_receipts VALUES (?, ?, ?, ?, ?, ?)",
                (batch_id, payload_digest, rule_version, new_rev,
                 json.dumps(stored_result, sort_keys=True, ensure_ascii=False), now),
            )
            for die_id, rows in sorted(shard_payloads.items()):
                self._conn.execute(
                    "INSERT OR REPLACE INTO shard_records (batch_id, die_id, rule_version, status, "
                    "billet_count, payload_json, created_at) VALUES (?, ?, ?, 'active', ?, ?, ?)",
                    (batch_id, die_id, rule_version, len(rows),
                     json.dumps(rows, sort_keys=True, ensure_ascii=False), now),
                )
        updated = self.get_checkpoint(rule_version)
        assert updated is not None
        return updated

    def mark_die_retracted(self, rule_version: str, die_id: str) -> tuple[int, list[ShardLedgerEntry]]:
        """Mark all stored shard rows for a defective graphite die as retracted and return active shards."""
        with self._conn:
            affected = self._conn.execute(
                "UPDATE shard_records SET status='retracted' "
                "WHERE rule_version=? AND die_id=? AND status='active'",
                (rule_version, die_id),
            ).rowcount
        rows = self._conn.execute(
            "SELECT batch_id, die_id, rule_version, status, billet_count, payload_json "
            "FROM shard_records WHERE rule_version=? AND status='active' ORDER BY id ASC",
            (rule_version,),
        ).fetchall()
        entries = [
            ShardLedgerEntry(
                r["batch_id"], r["die_id"], r["rule_version"], r["status"],
                int(r["billet_count"]), json.loads(r["payload_json"]),
            )
            for r in rows
        ]
        return affected, entries

    def commit_rebuilt_checkpoint(
        self, *, rule_version: str, profile_version: str, die_id: str, reason: str,
        affected_batches: int, weights: tuple[float, ...], bias: float, total_weight: float,
        aligned_billets: int, quarantined_billets: int,
    ) -> CheckpointSnapshot:
        """Persist checkpoint state reconstructed after retracting a late-flagged graphite die."""
        current = self.get_checkpoint(rule_version)
        if current is None:
            raise CeramicStateError(f"No checkpoint found for rule '{rule_version}'")
        now = _utc_now()
        meta = {"retracted_die_id": die_id, "reason": reason, "affected_batches": affected_batches}
        with self._conn:
            new_rev = self._update_checkpoint_locked(
                rule_version, profile_version, current.revision, weights, bias, total_weight,
                aligned_billets, quarantined_billets, meta, "shard_retract_rebuild", now,
            )
            self._conn.execute(
                "INSERT INTO retraction_log (die_id, rule_version, reason, affected_batches, "
                "rebuilt_revision, retracted_at) VALUES (?, ?, ?, ?, ?, ?)",
                (die_id, rule_version, reason, affected_batches, new_rev, now),
            )
        rebuilt = self.get_checkpoint(rule_version)
        assert rebuilt is not None
        return rebuilt

    @staticmethod
    def _roster_row_values(
        rule_version: str, profile_version: str, entry: dict[str, Any],
        ordinal: int, now: str, source_batch_id: str = "",
    ) -> tuple[Any, ...]:
        key = entry.get("canonical_key") or []
        return (
            rule_version,
            str(entry.get("billet_id", "")),
            str(entry.get("profile_version") or profile_version or ""),
            str(entry.get("batch_id") or source_batch_id or ""),
            int(ordinal),
            json.dumps(list(key), sort_keys=True, ensure_ascii=False),
            str(entry.get("die_id", "")),
            str(entry.get("additive_grade", "standard")),
            1 if bool(entry.get("nano_aid", False)) else 0,
            str(entry.get("action", "")),
            str(entry.get("reason_code", "")),
            float(entry.get("original_weight", 0.0)),
            float(entry.get("effective_weight", 0.0)),
            json.dumps(entry, sort_keys=True, ensure_ascii=False),
            now,
        )

    def replace_admission_roster(
        self, *, rule_version: str, profile_version: str, roster_digest: str,
        entries: list[dict[str, Any]] | tuple[dict[str, Any], ...],
        reconciliation: dict[str, Any] | None = None, scope: str = "full",
        updated_at: str | None = None,
    ) -> AdmissionRosterSnapshot:
        """Atomically replace the canonical admission roster for one rule version.

        Roster rows are strictly keyed by ``rule_version``; activating a new
        rule version therefore starts with an empty roster and old-version
        conclusions can never be read into the new version's reconciliation.
        """
        now = updated_at or _utc_now()
        entry_list = list(entries)
        with self._conn:
            self._conn.execute(
                "DELETE FROM admission_roster_entries WHERE rule_version = ?", (rule_version,)
            )
            self._conn.execute(
                "DELETE FROM admission_roster_meta WHERE rule_version = ?", (rule_version,)
            )
            for ordinal, entry in enumerate(entry_list):
                self._conn.execute(
                    "INSERT INTO admission_roster_entries (rule_version, billet_id, profile_version, "
                    "source_batch_id, ordinal, canonical_key_json, die_id, additive_grade, nano_aid, "
                    "action, reason_code, original_weight, effective_weight, entry_json, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    self._roster_row_values(rule_version, profile_version, entry, ordinal, now),
                )
            self._conn.execute(
                "INSERT INTO admission_roster_meta (rule_version, profile_version, roster_digest, "
                "scope, reconciliation_json, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (rule_version, profile_version, roster_digest, scope,
                 json.dumps(reconciliation or {}, sort_keys=True, ensure_ascii=False), now),
            )
        snapshot = self.load_admission_roster(rule_version)
        assert snapshot is not None
        return snapshot

    def upsert_admission_entries(
        self, *, rule_version: str, profile_version: str, batch_id: str,
        entries: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    ) -> int:
        """Merge per-batch shield verdicts into the version-scoped roster table."""
        now = _utc_now()
        count = 0
        with self._conn:
            for ordinal, entry in enumerate(entries):
                values = self._roster_row_values(
                    rule_version, profile_version, entry, ordinal, now, source_batch_id=batch_id,
                )
                cur = self._conn.execute(
                    "INSERT INTO admission_roster_entries (rule_version, billet_id, profile_version, "
                    "source_batch_id, ordinal, canonical_key_json, die_id, additive_grade, nano_aid, "
                    "action, reason_code, original_weight, effective_weight, entry_json, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(rule_version, billet_id) DO UPDATE SET profile_version=excluded.profile_version, "
                    "source_batch_id=excluded.source_batch_id, ordinal=excluded.ordinal, "
                    "canonical_key_json=excluded.canonical_key_json, die_id=excluded.die_id, "
                    "additive_grade=excluded.additive_grade, nano_aid=excluded.nano_aid, "
                    "action=excluded.action, reason_code=excluded.reason_code, "
                    "original_weight=excluded.original_weight, effective_weight=excluded.effective_weight, "
                    "entry_json=excluded.entry_json, updated_at=excluded.updated_at",
                    values,
                )
                count += 1
        return count

    def load_admission_roster(self, rule_version: str) -> AdmissionRosterSnapshot | None:
        """Read back the persisted roster for exactly one rule version."""
        meta_row = self._conn.execute(
            "SELECT * FROM admission_roster_meta WHERE rule_version = ?", (rule_version,)
        ).fetchone()
        rows = self._conn.execute(
            "SELECT entry_json, updated_at FROM admission_roster_entries "
            "WHERE rule_version = ? ORDER BY id ASC",
            (rule_version,),
        ).fetchall()
        if meta_row is None and not rows:
            return None
        entries = tuple(json.loads(row["entry_json"]) for row in rows)
        if meta_row is not None:
            return AdmissionRosterSnapshot(
                rule_version=meta_row["rule_version"],
                profile_version=meta_row["profile_version"],
                roster_digest=meta_row["roster_digest"],
                scope=meta_row["scope"],
                entries=entries,
                reconciliation=json.loads(meta_row["reconciliation_json"] or "{}"),
                updated_at=meta_row["updated_at"],
            )
        digest = compute_payload_digest(
            [[entry.get("canonical_key"), entry.get("action"), entry.get("reason_code"),
              entry.get("original_weight"), entry.get("effective_weight")] for entry in entries]
        )
        profile_version = next(
            (str(entry.get("profile_version", "")) for entry in entries if entry.get("profile_version")),
            "",
        )
        updated_at = rows[-1]["updated_at"] if rows else _utc_now()
        return AdmissionRosterSnapshot(
            rule_version=rule_version, profile_version=profile_version, roster_digest=digest,
            scope="incremental", entries=entries, reconciliation={}, updated_at=updated_at,
        )

    def clear_admission_roster(self, rule_version: str) -> None:
        """Remove a version's roster artifacts (used by tests and explicit resets)."""
        with self._conn:
            self._conn.execute(
                "DELETE FROM admission_roster_entries WHERE rule_version = ?", (rule_version,)
            )
            self._conn.execute(
                "DELETE FROM admission_roster_meta WHERE rule_version = ?", (rule_version,)
            )
