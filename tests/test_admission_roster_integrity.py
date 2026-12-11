"""Integrity tests for the version-scoped admission roster.

Covers the issue contract:

* nano-aid billets inside a heavy-crack (severe) die are isolated with the die
  damage, while authentic nano long-tail billets in healthy dies keep full
  admission weight;
* the admission roster ids, actions, reason codes and effective weights are a
  pure function of the complete input and are invariant to micro-batch cuts,
  chunk order, repeated execution, fresh-process restart readback and
  micro-vs-full topology;
* rule-version switching isolates old-version conclusions from the new
  reconciliation;
* the micro-batch topology stays linear with no memory regression versus the
  full-batch topology.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from b4c_pore_align.billet_batch import BilletBatchNormalizer, BilletObservation
from b4c_pore_align.ceramic_state import CeramicStateStore
from b4c_pore_align.graphite_shield import (
    AdmissionRosterBuilder,
    GraphiteDieShield,
    build_admission_roster,
    build_admission_roster_from_micro_batches,
    screen_micro_batches,
)
from b4c_pore_align.http_api import create_http_server
from b4c_pore_align.pipeline import CeramicPorosityPipeline
from b4c_pore_align.press_rescale import PressFeatureRescaler, load_default_profile
from b4c_pore_align.void_check import VoidCheckAuditor


def make_obs(
    billet_id: str,
    die_id: str = "DIE-HEALTHY",
    slot: int = 0,
    *,
    pressure: float | None = 36.0,
    temp: float | None = 2150.0,
    dwell: float | None = 60.0,
    bet: float | None = 9.0,
    porosity: float = 2.0,
    additive_grade: str = "standard",
    weight: float = 1.0,
    rule_version: str = "b4c-hp-2026.1",
    profile_version: str = "press-scale-v1",
) -> BilletObservation:
    return BilletObservation(
        furnace_id="HPF-01",
        press_run_id="RUN-ADMISSION-TEST",
        die_id=die_id,
        cavity_slot=slot,
        billet_id=billet_id,
        soak_sec=2200.0,
        soak_start_sec=1200.0,
        soak_end_sec=4800.0,
        cavity_filled=True,
        is_padding=False,
        cavity_weight=weight,
        pressure_mpa=pressure,
        temperature_c=temp,
        dwell_min=dwell,
        bet_m2_g=bet,
        closed_porosity_pct=porosity,
        additive_grade=additive_grade,
        rule_version=rule_version,
        profile_version=profile_version,
    )


def narrative_fixture(
    *,
    rule_version: str = "b4c-hp-2026.1",
    profile_version: str = "press-scale-v1",
    prefix: str = "",
) -> list[BilletObservation]:
    """Heavy-crack die carrying one nano billet + a healthy die with nano tail."""
    return [
        make_obs(prefix + "CRK-BREACH-TC", "DIE-CRACK", 0, temp=2900.0, porosity=2.1,
                 rule_version=rule_version, profile_version=profile_version),
        make_obs(prefix + "CRK-BREACH-PR", "DIE-CRACK", 1, pressure=2.0, porosity=2.2,
                 rule_version=rule_version, profile_version=profile_version),
        make_obs(prefix + "NANO-IN-CRACK", "DIE-CRACK", 2, porosity=0.12, bet=22.0,
                 additive_grade="nano_tib2", weight=1.5,
                 rule_version=rule_version, profile_version=profile_version),
        make_obs(prefix + "SIB-IN-CRACK", "DIE-CRACK", 3, porosity=2.05, bet=9.0, weight=2.0,
                 rule_version=rule_version, profile_version=profile_version),
        make_obs(prefix + "NANO-HEALTHY-1", "DIE-HEALTHY", 0, porosity=0.08, bet=24.0,
                 additive_grade="nano_carbon", weight=1.25,
                 rule_version=rule_version, profile_version=profile_version),
        make_obs(prefix + "NANO-HEALTHY-2", "DIE-HEALTHY", 1, porosity=0.35, bet=16.0,
                 additive_grade="nano_sic", weight=1.0,
                 rule_version=rule_version, profile_version=profile_version),
        *[
            make_obs(prefix + f"H-STD-{i}", "DIE-HEALTHY", 2 + i,
                     porosity=2.0 + 0.03 * i, bet=8.5 + 0.2 * i, weight=1.0,
                     rule_version=rule_version, profile_version=profile_version)
            for i in range(4)
        ],
    ]


def to_scaled(observations: list[BilletObservation]):
    normalized = BilletBatchNormalizer().normalize(observations)
    return PressFeatureRescaler(load_default_profile()).rescale_batch(normalized.active_records).records


def roster_signature(roster) -> list[tuple]:
    return [
        (entry.billet_id, entry.action, entry.reason_code, entry.effective_weight)
        for entry in roster.entries
    ]


class TestNanoDieIsolationPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.items = to_scaled(narrative_fixture())
        self.report = GraphiteDieShield().screen_batch(self.items)

    def test_nano_in_severe_crack_die_is_quarantined_with_die_damage(self) -> None:
        ledger = {entry.billet_id: entry for entry in self.report.ledger_entries}
        nano_crack = ledger["NANO-IN-CRACK"]
        self.assertEqual(nano_crack.action, "quarantined")
        self.assertEqual(nano_crack.reason_code, "severe_cracked_die_shard")
        self.assertEqual(nano_crack.effective_weight, 0.0)
        self.assertTrue(nano_crack.nano_aid)
        self.assertEqual(self.report.nano_quarantined_count, 1)

        accepted_ids = {rec.scaled.billet_id for rec in self.report.accepted_records}
        self.assertNotIn("NANO-IN-CRACK", accepted_ids)
        self.assertNotIn("SIB-IN-CRACK", accepted_ids)
        self.assertIn("DIE-CRACK", self.report.degraded_dies)
        self.assertEqual(self.report.quarantined_count, 4)

        reasons = {e.billet_id: e.reason_code for e in self.report.ledger_entries}
        self.assertEqual(reasons["CRK-BREACH-TC"], "thermocouple_out_of_bounds")
        self.assertEqual(reasons["CRK-BREACH-PR"], "pressure_envelope_breach")

    def test_healthy_die_nano_long_tail_keeps_full_admission_weight(self) -> None:
        by_id = {rec.scaled.billet_id: rec for rec in self.report.accepted_records}
        self.assertIn("NANO-HEALTHY-1", by_id)
        self.assertIn("NANO-HEALTHY-2", by_id)
        self.assertTrue(by_id["NANO-HEALTHY-1"].nano_preserved)
        self.assertTrue(by_id["NANO-HEALTHY-2"].nano_preserved)
        self.assertAlmostEqual(by_id["NANO-HEALTHY-1"].effective_weight, 1.25, places=12)
        self.assertAlmostEqual(by_id["NANO-HEALTHY-2"].effective_weight, 1.0, places=12)
        self.assertEqual(self.report.nano_preserved_count, 2)
        self.assertEqual(self.report.accepted_count, 6)

    def test_count_and_weight_conservation_hold_after_nano_gating(self) -> None:
        self.assertEqual(
            self.report.input_count,
            self.report.accepted_count + self.report.quarantined_count,
        )
        self.assertAlmostEqual(
            self.report.accepted_weight_sum + self.report.suppressed_weight_sum,
            self.report.input_weight_sum,
            places=12,
        )

    def test_nano_in_moderately_degraded_die_is_shard_downweighted(self) -> None:
        observations = [
            make_obs("DEG-BREACH", "DIE-DEG", 0, temp=2900.0, porosity=2.0),
            make_obs("NANO-DEG", "DIE-DEG", 1, porosity=0.14, bet=21.0,
                     additive_grade="nano_carbon", weight=2.0),
            make_obs("SIB-DEG", "DIE-DEG", 2, porosity=2.1, weight=2.0),
        ]
        report = GraphiteDieShield().screen_batch(to_scaled(observations))
        weights = {rec.scaled.billet_id: rec.effective_weight for rec in report.accepted_records}
        self.assertIn("DIE-DEG", report.degraded_dies)
        self.assertAlmostEqual(weights["NANO-DEG"], 0.5, places=12)
        self.assertAlmostEqual(weights["SIB-DEG"], 0.5, places=12)
        ledger = {e.billet_id: e for e in report.ledger_entries}
        self.assertEqual(ledger["NANO-DEG"].action, "downweighted")
        self.assertEqual(ledger["NANO-DEG"].reason_code, "cracked_die_shard_downweighted")
        self.assertEqual(report.nano_downweighted_count, 1)


class TestRosterPartitionAndDeterminism(unittest.TestCase):
    def setUp(self) -> None:
        self.items = to_scaled(narrative_fixture())
        self.full = build_admission_roster(self.items, rule_version="b4c-hp-2026.1",
                                           profile_version="press-scale-v1")

    def test_full_roster_carries_stable_digest_and_canonical_order(self) -> None:
        self.assertEqual(len(self.full.entries), 10)
        self.assertEqual(self.full.roster_ids, (
            "NANO-HEALTHY-1", "NANO-HEALTHY-2",
            "H-STD-0", "H-STD-1", "H-STD-2", "H-STD-3",
        ))
        self.assertTrue(self.full.roster_digest)
        self.assertTrue(self.full.reconciliation()["all_passed"])

    def test_micro_batch_cuts_and_chunk_order_are_equivalent_to_full(self) -> None:
        expected = roster_signature(self.full)
        for size in (1, 2, 3, 4, 5, 7, 16):
            chunks = [self.items[i : i + size] for i in range(0, len(self.items), size)]
            micro = build_admission_roster_from_micro_batches(
                chunks, rule_version="b4c-hp-2026.1", profile_version="press-scale-v1",
            )
            self.assertEqual(micro.roster_digest, self.full.roster_digest, msg=f"size={size}")
            self.assertEqual(roster_signature(micro), expected, msg=f"size={size}")

        # Reversing chunk order and shuffling inside chunks must not change the roster.
        reversed_chunks = [list(chunk) for chunk in reversed(
            [self.items[i : i + 3] for i in range(0, len(self.items), 3)]
        )]
        shuffled = []
        for chunk in reversed_chunks:
            shuffled.extend(reversed(chunk))
        reordered = build_admission_roster_from_micro_batches(
            [shuffled[i : i + 4] for i in range(0, len(shuffled), 4)],
            rule_version="b4c-hp-2026.1", profile_version="press-scale-v1",
        )
        self.assertEqual(reordered.roster_digest, self.full.roster_digest)

    def test_builder_accumulation_matches_full_roster(self) -> None:
        builder = AdmissionRosterBuilder(
            rule_version="b4c-hp-2026.1", profile_version="press-scale-v1",
        )
        for i in range(0, len(self.items), 3):
            builder.add_micro_batch(self.items[i : i + 3])
        built = builder.build()
        self.assertEqual(built.roster_digest, self.full.roster_digest)
        self.assertEqual(roster_signature(built), roster_signature(self.full))

    def test_screen_micro_batches_report_matches_single_screen(self) -> None:
        shield = GraphiteDieShield()
        single = shield.screen_batch(self.items)
        chunks = [self.items[i : i + 4] for i in range(0, len(self.items), 4)]
        chunked = screen_micro_batches(chunks, shield=shield)
        self.assertEqual(chunked.input_count, single.input_count)
        self.assertEqual(chunked.accepted_count, single.accepted_count)
        self.assertEqual(chunked.quarantined_count, single.quarantined_count)
        self.assertEqual(chunked.nano_quarantined_count, single.nano_quarantined_count)
        single_w = {r.scaled.billet_id: (r.effective_weight, r.reason_code)
                   for r in single.accepted_records}
        chunk_w = {r.scaled.billet_id: (r.effective_weight, r.reason_code)
                   for r in chunked.accepted_records}
        self.assertEqual(chunk_w, single_w)
        single_reasons = {e.billet_id: (e.action, e.reason_code, e.effective_weight)
                          for e in single.ledger_entries}
        chunk_reasons = {e.billet_id: (e.action, e.reason_code, e.effective_weight)
                         for e in chunked.ledger_entries}
        self.assertEqual(chunk_reasons, single_reasons)

    def test_repeated_execution_in_fresh_shields_is_identical(self) -> None:
        digests = {
            build_admission_roster(to_scaled(narrative_fixture()),
                                   rule_version="b4c-hp-2026.1",
                                   profile_version="press-scale-v1").roster_digest
            for _ in range(3)
        }
        self.assertEqual(len(digests), 1)


class TestPipelineRosterPersistenceAndVersioning(unittest.TestCase):
    def test_pipeline_micro_sizes_and_repeat_return_same_roster(self) -> None:
        pipeline = CeramicPorosityPipeline(":memory:")
        try:
            observations = narrative_fixture()
            full = pipeline.build_admission_roster(observations, micro_batch_size=8)
            for size in (1, 2, 3, 6, 100):
                variant = pipeline.build_admission_roster(
                    observations, micro_batch_size=size, persist=False,
                )
                self.assertEqual(variant["roster_digest"], full["roster_digest"])
                self.assertEqual(
                    [(e["billet_id"], e["action"], e["effective_weight"]) for e in variant["roster"]],
                    [(e["billet_id"], e["action"], e["effective_weight"]) for e in full["roster"]],
                )
            repeat = pipeline.build_admission_roster(observations, micro_batch_size=3)
            self.assertEqual(repeat["roster_digest"], full["roster_digest"])
            chunks = [observations[i : i + 3] for i in range(0, len(observations), 3)]
            chunked = pipeline.build_admission_roster_from_chunks(chunks, persist=False)
            self.assertEqual(chunked["roster_digest"], full["roster_digest"])
            self.assertTrue(full["reconciliation"]["all_passed"])
        finally:
            pipeline.close()

    def test_roster_restart_readback_is_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "roster.sqlite3")
            first = CeramicPorosityPipeline(db_path)
            try:
                written = first.build_admission_roster(narrative_fixture(), micro_batch_size=3)
                digest = written["roster_digest"]
                entries = written["entries"]
            finally:
                first.close()

            second = CeramicPorosityPipeline(db_path)
            try:
                readback = second.load_admission_roster()
                self.assertIsNotNone(readback)
                self.assertEqual(readback["roster_digest"], digest)
                self.assertEqual(readback["rule_version"], "b4c-hp-2026.1")
                self.assertEqual(
                    [(e["billet_id"], e["action"], e["reason_code"], e["effective_weight"])
                     for e in readback["entries"]],
                    [(e["billet_id"], e["action"], e["reason_code"], e["effective_weight"])
                     for e in entries],
                )
                # The persisted admitted roster excludes quarantined rows.
                roster_ids = {e["billet_id"] for e in readback["roster"]}
                self.assertNotIn("NANO-IN-CRACK", roster_ids)
                self.assertIn("NANO-HEALTHY-1", roster_ids)
            finally:
                second.close()

    def test_version_switch_keeps_old_conclusions_out_of_new_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "version.sqlite3")
            pipeline = CeramicPorosityPipeline(db_path)
            try:
                v1 = pipeline.build_admission_roster(narrative_fixture(), micro_batch_size=3)
                v1_ids = {e["billet_id"] for e in v1["entries"]}
                self.assertIn("NANO-IN-CRACK", v1_ids)

                pipeline.activate_rule(
                    rule_version="b4c-hp-2026.2", profile_version="press-scale-v2",
                )
                v2_fixture = narrative_fixture(
                    rule_version="b4c-hp-2026.2", profile_version="press-scale-v2", prefix="V2-",
                )
                v2 = pipeline.build_admission_roster(v2_fixture, micro_batch_size=4)
                v2_ids = {e["billet_id"] for e in v2["entries"]}
                self.assertTrue(v2_ids)
                self.assertFalse(v1_ids & v2_ids)

                active = pipeline.load_admission_roster()
                self.assertEqual(active["rule_version"], "b4c-hp-2026.2")
                self.assertEqual({e["rule_version"] for e in active["entries"]},
                                 {"b4c-hp-2026.2"})
                self.assertFalse({e["billet_id"] for e in active["entries"]} & v1_ids)

                old = pipeline.load_admission_roster("b4c-hp-2026.1")
                self.assertEqual(old["rule_version"], "b4c-hp-2026.1")
                self.assertEqual(old["roster_digest"], v1["roster_digest"])
            finally:
                pipeline.close()

            # A restart after the switch still presents only the new version.
            reopened = CeramicPorosityPipeline(db_path)
            try:
                after = reopened.load_admission_roster()
                self.assertEqual(after["rule_version"], "b4c-hp-2026.2")
                self.assertFalse(
                    {e["billet_id"] for e in after["entries"]}
                    & {o.billet_id for o in narrative_fixture()}
                )
            finally:
                reopened.close()

    def test_empty_new_version_has_no_roster_and_never_falls_back(self) -> None:
        store = CeramicStateStore(":memory:")
        try:
            store.activate_rule("b4c-hp-2026.1", "press-scale-v1")
            store.replace_admission_roster(
                rule_version="b4c-hp-2026.1", profile_version="press-scale-v1",
                roster_digest="d1", entries=[{"billet_id": "OLD-1", "action": "admitted",
                                              "effective_weight": 1.0}],
                reconciliation={"all_passed": True}, scope="full",
            )
            store.activate_rule("b4c-hp-2026.2", "press-scale-v2")
            self.assertIsNone(store.load_admission_roster("b4c-hp-2026.2"))
            old = store.load_admission_roster("b4c-hp-2026.1")
            self.assertEqual(old.roster_digest, "d1")
        finally:
            store.close()

    def test_align_batch_records_roster_digest_and_survives_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "align.sqlite3")
            pipeline = CeramicPorosityPipeline(db_path)
            try:
                response = pipeline.align_batch(
                    batch_id="narrative-align-001",
                    billets=narrative_fixture(),
                    micro_batch_size=4,
                )
                self.assertEqual(response["shield"]["nano_quarantined_count"], 1)
                self.assertTrue(response["reconciliation"]["all_passed"])
                digest = response["shield"]["roster_digest"]
                self.assertTrue(digest)

                replay = pipeline.align_batch(
                    batch_id="narrative-align-001",
                    billets=narrative_fixture(),
                    micro_batch_size=4,
                )
                self.assertTrue(replay["idempotent_replay"])
                self.assertEqual(replay["shield"]["roster_digest"], digest)

                roster = pipeline.load_admission_roster()
                self.assertIsNotNone(roster)
                verdicts = {e["billet_id"]: e for e in roster["entries"]}
                self.assertEqual(verdicts["NANO-IN-CRACK"]["action"], "quarantined")
                self.assertEqual(verdicts["NANO-IN-CRACK"]["reason_code"],
                                 "severe_cracked_die_shard")
                self.assertEqual(verdicts["NANO-HEALTHY-1"]["action"], "preserved_nano")
            finally:
                pipeline.close()

            reopened = CeramicPorosityPipeline(db_path)
            try:
                roster = reopened.load_admission_roster()
                self.assertIsNotNone(roster)
                self.assertIn("NANO-IN-CRACK", {e["billet_id"] for e in roster["entries"]})
                self.assertEqual(roster["rule_version"], "b4c-hp-2026.1")
            finally:
                reopened.close()


class TestAdmissionHttpEndpoints(unittest.TestCase):
    def _json(self, url: str, method: str = "GET", payload: dict | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        request = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))

    def test_reconcile_and_readback_routes_and_version_scoping(self) -> None:
        server = create_http_server("127.0.0.1", 0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever,
                                  kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            status, routes = self._json(f"{base}/routes")
            self.assertEqual(status, 200)
            paths = {route["path"] for route in routes["routes"]}
            self.assertIn("/ceramic/admission/reconcile", paths)
            self.assertIn("/ceramic/admission/roster", paths)

            payload = {"micro_batch_size": 3,
                       "billets": [o.to_dict() for o in narrative_fixture()]}
            status, reconciled = self._json(
                f"{base}/ceramic/admission/reconcile", method="POST", payload=payload,
            )
            self.assertEqual(status, 200, reconciled)
            digest = reconciled["roster_digest"]
            self.assertEqual(reconciled["nano_quarantined_count"], 1)
            self.assertTrue(reconciled["reconciliation"]["all_passed"])

            status, readback = self._json(f"{base}/ceramic/admission/roster")
            self.assertEqual(status, 200)
            self.assertEqual(readback["roster_digest"], digest)
            self.assertEqual(len(readback["roster"]), reconciled["admitted_count"])

            status, activated = self._json(
                f"{base}/ceramic/rules/activate", method="POST",
                payload={"rule_version": "b4c-hp-2026.2", "profile_version": "press-scale-v2"},
            )
            self.assertEqual(status, 200, activated)
            status, fresh = self._json(f"{base}/ceramic/admission/roster")
            self.assertEqual(status, 200)
            self.assertIsNone(fresh["roster"])

            v2_payload = {
                "micro_batch_size": 4,
                "billets": [o.to_dict() for o in narrative_fixture(
                    rule_version="b4c-hp-2026.2", profile_version="press-scale-v2", prefix="V2-")],
            }
            status, v2 = self._json(
                f"{base}/ceramic/admission/reconcile", method="POST", payload=v2_payload,
            )
            self.assertEqual(status, 200, v2)
            self.assertNotEqual(v2["roster_digest"], digest)
            status, active_roster = self._json(f"{base}/ceramic/admission/roster")
            self.assertEqual(status, 200)
            self.assertEqual(active_roster["rule_version"], "b4c-hp-2026.2")
            self.assertFalse(
                any(e["billet_id"] == "NANO-IN-CRACK" for e in active_roster["entries"])
            )
            self.assertTrue(
                any(e["billet_id"].startswith("V2-NANO-HEALTHY") for e in active_roster["roster"])
            )
        finally:
            server.shutdown()
            server.pipeline.close()
            server.server_close()


class TestAdmissionResourceParity(unittest.TestCase):
    def test_micro_and_full_topologies_share_digest_and_linear_cost(self) -> None:
        report = VoidCheckAuditor().run_admission_topology_benchmark(
            billets=600, micro_batch_size=8, seed=20261211,
        )
        self.assertTrue(report["digest_equal"])
        self.assertEqual(report["full"]["admitted_count"], report["micro"]["admitted_count"])
        self.assertEqual(report["full"]["quarantined_count"], report["micro"]["quarantined_count"])
        # Generous anti-flake bounds: the implementation is O(N) with the same
        # single global screen; chunking adds only reference slicing overhead.
        self.assertLess(report["elapsed_ratio_micro_over_full"], 2.0)
        self.assertLess(report["peak_memory_ratio_micro_over_full"], 1.5)
        self.assertGreater(report["full"]["peak_memory_kb"], 0.0)


class TestRosterCheckCli(unittest.TestCase):
    def test_run_roster_check_reports_every_invariant(self) -> None:
        from b4c_pore_align.cli import run_roster_check

        report = run_roster_check()
        self.assertEqual(report["command"], "roster-check")
        self.assertTrue(report["all_invariants_passed"], report["checks"])
        checks = report["checks"]
        self.assertTrue(checks["policy"]["nano_in_severe_crack_quarantined"])
        self.assertTrue(checks["policy"]["healthy_nano_retained"])
        self.assertTrue(checks["determinism"]["partition_invariant"])
        self.assertTrue(checks["determinism"]["repeat_invariant"])
        self.assertTrue(checks["restart_readback"]["identical"])
        self.assertTrue(checks["version_isolation"]["old_conclusions_absent_from_new_reconciliation"])
        self.assertTrue(checks["restart_after_version_switch"]["no_v1_leak"])
        self.assertTrue(checks["resource_topology"]["digest_equal"])


if __name__ == "__main__":
    unittest.main()
