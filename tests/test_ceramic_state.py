"""Unit tests for ceramic_state SQLite WAL checkpoints, idempotency, locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from b4c_pore_align.ceramic_state import (
    CeramicStateStore,
    IdempotencyConflictError,
    RevisionConflictError,
    RuleVersionConflictError,
    compute_payload_digest,
)


class TestCeramicState(unittest.TestCase):
    def test_sqlite_wal_rule_activation_and_initial_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "state.sqlite3")
            store = CeramicStateStore(db_file)
            try:
                rule, ckpt = store.activate_rule(
                    rule_version="b4c-hp-2026.1",
                    profile_version="press-scale-v1",
                    ridge_lambda=0.08,
                )
                self.assertTrue(rule.is_active)
                self.assertEqual(ckpt.revision, 0)
                self.assertEqual(ckpt.weights, (0.0, 0.0, 0.0, 0.0))

                rule2, ckpt2 = store.activate_rule(
                    rule_version="b4c-hp-2026.2",
                    profile_version="press-scale-v2",
                    ridge_lambda=0.12,
                )
                self.assertEqual(rule2.rule_version, "b4c-hp-2026.2")
                self.assertEqual(ckpt2.revision, 0)
                with self.assertRaises(RuleVersionConflictError):
                    store.ensure_rule_active("b4c-hp-2026.1")
            finally:
                store.close()

    def test_idempotent_batch_receipt_replay_and_digest_conflict(self) -> None:
        store = CeramicStateStore(":memory:")
        try:
            store.activate_rule("b4c-hp-2026.1", "press-scale-v1")
            digest = compute_payload_digest({"batch_id": "B-001", "rows": [1, 2]})
            store.commit_checkpoint_and_receipt(
                batch_id="B-001", payload_digest=digest, rule_version="b4c-hp-2026.1",
                profile_version="press-scale-v1", expected_revision=0, weights=(0.1, -0.2, 0.05, 0.0),
                bias=1.5, total_weight=4.0, aligned_billets=4, quarantined_billets=0,
                shard_payloads={"DIE-G01": [{"billet_id": "X1"}]}, result_payload={"batch_id": "B-001", "status": "ok"},
            )
            receipt = store.lookup_receipt("B-001", digest)
            assert receipt is not None
            self.assertTrue(receipt.replayed)
            self.assertEqual(receipt.checkpoint_revision, 1)
            with self.assertRaises(IdempotencyConflictError):
                store.lookup_receipt("B-001", compute_payload_digest({"batch_id": "B-001", "rows": [1, 3]}))
        finally:
            store.close()

    def test_optimistic_lock_rejects_stale_revision_commit(self) -> None:
        store = CeramicStateStore(":memory:")
        try:
            store.activate_rule("b4c-hp-2026.1", "press-scale-v1")
            store.commit_checkpoint_and_receipt(
                batch_id="B-101", payload_digest="dig-101", rule_version="b4c-hp-2026.1",
                profile_version="press-scale-v1", expected_revision=0, weights=(0.2, 0.0, 0.0, 0.0),
                bias=1.2, total_weight=2.0, aligned_billets=2, quarantined_billets=0,
                shard_payloads={}, result_payload={"batch_id": "B-101"},
            )
            with self.assertRaises(RevisionConflictError):
                store.commit_checkpoint_and_receipt(
                    batch_id="B-102", payload_digest="dig-102", rule_version="b4c-hp-2026.1",
                    profile_version="press-scale-v1", expected_revision=0, weights=(0.3, 0.0, 0.0, 0.0),
                    bias=1.3, total_weight=4.0, aligned_billets=4, quarantined_billets=0,
                    shard_payloads={}, result_payload={"batch_id": "B-102"},
                )
            ckpt = store.get_checkpoint("b4c-hp-2026.1")
            assert ckpt is not None
            self.assertEqual(ckpt.revision, 1)
            self.assertAlmostEqual(ckpt.bias, 1.2, places=9)
        finally:
            store.close()

    def test_mark_die_retracted_filters_out_defective_shard_and_preserves_siblings(self) -> None:
        store = CeramicStateStore(":memory:")
        try:
            store.activate_rule("b4c-hp-2026.1", "press-scale-v1")
            store.commit_checkpoint_and_receipt(
                batch_id="B-201", payload_digest="dig-201", rule_version="b4c-hp-2026.1",
                profile_version="press-scale-v1", expected_revision=0, weights=(0.1, 0.1, 0.0, 0.0),
                bias=1.0, total_weight=4.0, aligned_billets=4, quarantined_billets=0,
                shard_payloads={"DIE-G01": [{"billet_id": "A1"}, {"billet_id": "A2"}], "DIE-G02": [{"billet_id": "B1"}]},
                result_payload={"batch_id": "B-201"},
            )
            affected, active_remaining = store.mark_die_retracted("b4c-hp-2026.1", "DIE-G02")
            self.assertEqual(affected, 1)
            self.assertEqual([s.die_id for s in active_remaining], ["DIE-G01"])
        finally:
            store.close()

    def test_commit_rebuilt_checkpoint_advances_revision_and_history(self) -> None:
        store = CeramicStateStore(":memory:")
        try:
            store.activate_rule("b4c-hp-2026.1", "press-scale-v1")
            rebuilt = store.commit_rebuilt_checkpoint(
                rule_version="b4c-hp-2026.1",
                profile_version="press-scale-v1",
                die_id="DIE-G02",
                reason="crack_detected",
                affected_batches=1,
                weights=(0.05, -0.02, 0.0, 0.01),
                bias=1.4,
                total_weight=2.0,
                aligned_billets=2,
                quarantined_billets=0,
            )
            self.assertEqual(rebuilt.revision, 1)
            history = store.list_checkpoint_history("b4c-hp-2026.1")
            self.assertEqual([h["event_type"] for h in history], ["init", "shard_retract_rebuild"])
        finally:
            store.close()

    def test_payload_digest_is_key_order_invariant(self) -> None:
        d1 = compute_payload_digest({"b": 2, "a": [1, {"y": 9, "x": 8}]})
        d2 = compute_payload_digest({"a": [1, {"x": 8, "y": 9}], "b": 2})
        self.assertEqual(d1, d2)


if __name__ == "__main__":
    unittest.main()
