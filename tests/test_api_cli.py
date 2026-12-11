"""Integration tests for CeramicPorosityPipeline, HTTP API routes, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from b4c_pore_align.cli import run_bench, run_demo, run_fault_replay
from b4c_pore_align.http_api import create_http_server
from b4c_pore_align.pipeline import CeramicPorosityPipeline
from b4c_pore_align.void_check import generate_synthetic_billets


class TestApiAndCli(unittest.TestCase):
    def _http_json(
        self,
        url: str,
        method: str = "GET",
        payload: dict[str, object] | None = None,
    ) -> tuple[int, dict[str, object]]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_http_healthz_routes_and_align_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "api.sqlite3")
            server = create_http_server("127.0.0.1", 0, db_path=db_path)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                status, health = self._http_json(f"{base}/healthz")
                self.assertEqual(status, 200)
                self.assertEqual(health["status"], "ok")

                status, routes_resp = self._http_json(f"{base}/routes")
                self.assertEqual(status, 200)
                paths = {r["path"] for r in routes_resp["routes"]}
                self.assertIn("/ceramic/billets/align", paths)
                self.assertIn("/ceramic/shards/retract", paths)

                billets = [o.to_dict() for o in generate_synthetic_billets(24, seed=1407, include_faults=True)]
                status, aligned = self._http_json(
                    f"{base}/ceramic/billets/align",
                    method="POST",
                    payload={"batch_id": "http-batch-01", "billets": billets, "micro_batch_size": 6},
                )
                self.assertEqual(status, 200)
                self.assertEqual(aligned["checkpoint_revision"], 1)
                self.assertFalse(aligned["idempotent_replay"])
                self.assertTrue(aligned["reconciliation"]["all_passed"])

                status, replay = self._http_json(
                    f"{base}/ceramic/billets/align",
                    method="POST",
                    payload={"batch_id": "http-batch-01", "billets": billets, "micro_batch_size": 6},
                )
                self.assertEqual(status, 200)
                self.assertTrue(replay["idempotent_replay"])
                self.assertEqual(replay["checkpoint_revision"], 1)

                status, ckpts = self._http_json(f"{base}/ceramic/state/checkpoints")
                self.assertEqual(status, 200)
                self.assertEqual(ckpts["latest"]["revision"], 1)
            finally:
                server.shutdown()
                server.pipeline.close()
                server.server_close()

    def test_http_optimistic_lock_and_rule_activation_conflicts(self) -> None:
        server = create_http_server("127.0.0.1", 0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            billets = [o.to_dict() for o in generate_synthetic_billets(12, seed=11)]
            status, _ = self._http_json(
                f"{base}/ceramic/billets/align",
                method="POST",
                payload={"batch_id": "b1", "billets": billets, "expected_revision": 0},
            )
            self.assertEqual(status, 200)

            status, conflict = self._http_json(
                f"{base}/ceramic/billets/align",
                method="POST",
                payload={"batch_id": "b2", "billets": billets, "expected_revision": 0},
            )
            self.assertEqual(status, 409)
            self.assertEqual(conflict["error_type"], "RevisionConflictError")

            status, activated = self._http_json(
                f"{base}/ceramic/rules/activate",
                method="POST",
                payload={"rule_version": "b4c-hp-2026.2", "profile_version": "press-scale-v2"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(activated["active_rule"]["rule_version"], "b4c-hp-2026.2")

            status, rule_err = self._http_json(
                f"{base}/ceramic/billets/align",
                method="POST",
                payload={"batch_id": "b3", "rule_version": "b4c-hp-2026.1", "billets": billets},
            )
            self.assertEqual(status, 409)
            self.assertEqual(rule_err["error_type"], "RuleVersionConflictError")
        finally:
            server.shutdown()
            server.pipeline.close()
            server.server_close()

    def test_http_shard_retraction_rebuilds_exact_remaining_state(self) -> None:
        server = create_http_server("127.0.0.1", 0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            billets = [o.to_dict() for o in generate_synthetic_billets(24, seed=55)]
            status, _ = self._http_json(
                f"{base}/ceramic/billets/align",
                method="POST",
                payload={"batch_id": "batch-ret", "billets": billets},
            )
            self.assertEqual(status, 200)

            status, retracted = self._http_json(
                f"{base}/ceramic/shards/retract",
                method="POST",
                payload={"die_id": "DIE-G02", "reason": "late_die_microcrack"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(retracted["retracted_die_id"], "DIE-G02")
            self.assertEqual(retracted["rebuilt_checkpoint"]["revision"], 2)

            without_die2 = [o for o in generate_synthetic_billets(24, seed=55) if o.die_id != "DIE-G02"]
            clean_pipe = CeramicPorosityPipeline(":memory:")
            try:
                ref = clean_pipe.align_batch(batch_id="ref-clean", billets=without_die2)
                self.assertAlmostEqual(
                    retracted["rebuilt_checkpoint"]["bias"],
                    ref["gradient_step"]["bias"],
                    places=12,
                )
                for w1, w2 in zip(
                    retracted["rebuilt_checkpoint"]["weights"],
                    ref["gradient_step"]["weights"],
                ):
                    self.assertAlmostEqual(w1, w2, places=12)
            finally:
                clean_pipe.close()
        finally:
            server.shutdown()
            server.pipeline.close()
            server.server_close()

    def test_http_invalid_payload_returns_400_and_unknown_route_returns_404(self) -> None:
        server = create_http_server("127.0.0.1", 0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            status, _ = self._http_json(f"{base}/unknown/endpoint")
            self.assertEqual(status, 404)

            status, err = self._http_json(
                f"{base}/ceramic/billets/align",
                method="POST",
                payload={"batch_id": "", "billets": []},
            )
            self.assertEqual(status, 400)
            self.assertEqual(err["error_type"], "ValueError")
        finally:
            server.shutdown()
            server.pipeline.close()
            server.server_close()

    def test_cli_demo_returns_passing_five_mode_equivalence(self) -> None:
        out = run_demo()
        self.assertEqual(out["command"], "demo")
        self.assertTrue(out["five_mode_equivalence"]["all_equivalent"])
        self.assertTrue(out["alignment"]["reconciliation"]["all_passed"])

    def test_cli_bench_outputs_throughput_p95_and_peak_memory(self) -> None:
        out = run_bench(billets=180, micro_batch=12)
        metrics = out["metrics"]
        self.assertEqual(metrics["billets"], 180)
        self.assertGreater(metrics["throughput_billets_per_sec"], 0.0)
        self.assertGreater(metrics["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_verifies_idempotency_and_retraction(self) -> None:
        out = run_fault_replay()
        res = out["result"]
        self.assertTrue(res["idempotent_replay_verified"])
        self.assertTrue(res["five_mode_equivalence"]["all_equivalent"])
        self.assertEqual(res["retraction"]["retracted_die_id"], "DIE-G02")


if __name__ == "__main__":
    unittest.main()
