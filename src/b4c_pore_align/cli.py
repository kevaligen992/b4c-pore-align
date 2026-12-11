"""Command-line entry points for B4C ceramic billet porosity alignment."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Sequence

from .billet_batch.contracts import BilletObservation
from .http_api import create_http_server
from .pipeline import CeramicPorosityPipeline
from .void_check.service import VoidCheckAuditor, generate_synthetic_billets


def build_admission_narrative_fixture(
    rule_version: str = "b4c-hp-2026.1",
    profile_version: str = "press-scale-v1",
    prefix: str = "",
) -> list[BilletObservation]:
    """Deterministic prompt scenario: heavy-crack die carrying nano aid vs healthy nano tail."""

    def _obs(
        billet_id: str, die_id: str, slot: int, *,
        pressure: float | None = 36.0, temperature: float | None = 2150.0,
        dwell: float | None = 60.0, bet: float | None = 9.0, porosity: float = 2.0,
        additive_grade: str = "standard", weight: float = 1.0,
    ) -> BilletObservation:
        return BilletObservation(
            furnace_id="HPF-01", press_run_id="RUN-ADMISSION-NARRATIVE",
            die_id=die_id, cavity_slot=slot, billet_id=prefix + billet_id,
            soak_sec=2200.0, soak_start_sec=1200.0, soak_end_sec=4800.0,
            cavity_filled=True, is_padding=False, cavity_weight=weight,
            pressure_mpa=pressure, temperature_c=temperature, dwell_min=dwell,
            bet_m2_g=bet, closed_porosity_pct=porosity, additive_grade=additive_grade,
            rule_version=rule_version, profile_version=profile_version,
        )

    return [
        _obs("CRK-BREACH-TC", "DIE-CRACK", 0, temperature=2900.0, porosity=2.1),
        _obs("CRK-BREACH-PR", "DIE-CRACK", 1, pressure=2.0, porosity=2.2),
        _obs("NANO-IN-CRACK", "DIE-CRACK", 2, porosity=0.12, bet=22.0,
             additive_grade="nano_tib2", weight=1.5),
        _obs("SIB-IN-CRACK", "DIE-CRACK", 3, porosity=2.05, bet=9.0, weight=2.0),
        _obs("NANO-HEALTHY-1", "DIE-HEALTHY", 0, porosity=0.08, bet=24.0,
             additive_grade="nano_carbon", weight=1.25),
        _obs("NANO-HEALTHY-2", "DIE-HEALTHY", 1, porosity=0.35, bet=16.0,
             additive_grade="nano_sic", weight=1.0),
        *[
            _obs(f"H-STD-{i}", "DIE-HEALTHY", 2 + i, porosity=2.0 + 0.03 * i,
                 bet=8.5 + 0.2 * i, weight=1.0)
            for i in range(4)
        ],
    ]


def run_roster_check() -> dict[str, object]:
    """Verify nano/die isolation, partition determinism, restart readback, and version scoping."""
    fixture = build_admission_narrative_fixture()
    checks: dict[str, object] = {}
    with tempfile.TemporaryDirectory(prefix="b4c-roster-") as tmp:
        db_path = os.path.join(tmp, "admission.sqlite3")
        pipeline = CeramicPorosityPipeline(db_path)
        try:
            full = pipeline.build_admission_roster(fixture, micro_batch_size=8)
            full_digest = str(full["roster_digest"])
            full_roster = [(e["billet_id"], e["action"], e["reason_code"], e["effective_weight"])
                           for e in full["roster"]]
            checks["policy"] = {
                "nano_in_severe_crack_quarantined": any(
                    e["billet_id"] == "NANO-IN-CRACK" and e["action"] == "quarantined"
                    and e["reason_code"] == "severe_cracked_die_shard"
                    and e["effective_weight"] == 0.0
                    for e in full["entries"]
                ),
                "healthy_nano_retained": all(
                    any(e["billet_id"] == bid and e["action"] == "preserved_nano"
                        and abs(e["effective_weight"] - w) < 1e-12
                        for e in full["roster"])
                    for bid, w in (("NANO-HEALTHY-1", 1.25), ("NANO-HEALTHY-2", 1.0))
                ),
                "roster_ids": [e["billet_id"] for e in full["roster"]],
                "counts": {
                    "input": full["input_count"], "admitted": full["admitted_count"],
                    "quarantined": full["quarantined_count"],
                    "nano_preserved": full["nano_preserved_count"],
                    "nano_quarantined": full["nano_quarantined_count"],
                },
                "reconciliation_passed": bool(full["reconciliation"]["all_passed"]),
            }

            partition_ok = True
            partition_digests: dict[str, str] = {}
            for size in (1, 2, 3, 4, 5, 7, 16):
                variant = pipeline.build_admission_roster(
                    fixture, micro_batch_size=size, persist=False,
                )
                partition_digests[f"micro_batch_{size}"] = str(variant["roster_digest"])
                variant_roster = [
                    (e["billet_id"], e["action"], e["reason_code"], e["effective_weight"])
                    for e in variant["roster"]
                ]
                if variant["roster_digest"] != full_digest or variant_roster != full_roster:
                    partition_ok = False
            chunks = [fixture[i : i + 3] for i in range(0, len(fixture), 3)]
            chunked = pipeline.build_admission_roster_from_chunks(chunks, persist=False)
            partition_ok = partition_ok and chunked["roster_digest"] == full_digest
            repeated = pipeline.build_admission_roster(fixture, micro_batch_size=3)
            repeat_ok = repeated["roster_digest"] == full_digest
            checks["determinism"] = {
                "partition_invariant": partition_ok,
                "repeat_invariant": repeat_ok,
                "digests": {"full": full_digest, **partition_digests,
                           "explicit_chunks": str(chunked["roster_digest"]),
                           "repeat": str(repeated["roster_digest"])},
            }

            pipeline.close()
            restarted = CeramicPorosityPipeline(db_path)
            try:
                readback = restarted.load_admission_roster()
                restart_ok = (
                    readback is not None
                    and readback["roster_digest"] == full_digest
                    and [(e["billet_id"], e["action"], e["effective_weight"]) for e in readback["entries"]]
                    == [(e["billet_id"], e["action"], e["effective_weight"]) for e in full["entries"]]
                )
                checks["restart_readback"] = {"identical": restart_ok, "rows": len(readback["entries"]) if readback else 0}

                v1_ids = {e["billet_id"] for e in (readback or {}).get("entries", [])}
                restarted.activate_rule(
                    rule_version="b4c-hp-2026.2", profile_version="press-scale-v2",
                )
                v2_fixture = build_admission_narrative_fixture(
                    rule_version="b4c-hp-2026.2", profile_version="press-scale-v2", prefix="V2-",
                )
                v2_roster = restarted.build_admission_roster(v2_fixture, micro_batch_size=4)
                active_readback = restarted.load_admission_roster()
                v2_ids = {e["billet_id"] for e in (active_readback or {}).get("entries", [])}
                old_version = restarted.load_admission_roster("b4c-hp-2026.1")
                version_ok = (
                    active_readback is not None
                    and active_readback["rule_version"] == "b4c-hp-2026.2"
                    and not (v1_ids & v2_ids)
                    and all(e["rule_version"] == "b4c-hp-2026.2" for e in active_readback["entries"])
                    and old_version is not None
                    and old_version["rule_version"] == "b4c-hp-2026.1"
                    and old_version["roster_digest"] == full_digest
                )
                checks["version_isolation"] = {
                    "old_conclusions_absent_from_new_reconciliation": version_ok,
                    "v1_ids": sorted(v1_ids), "v2_ids": sorted(v2_ids),
                }
            finally:
                restarted.close()

            reopened = CeramicPorosityPipeline(db_path)
            try:
                after_switch = reopened.load_admission_roster()
                checks["restart_after_version_switch"] = {
                    "active_rule": after_switch["rule_version"] if after_switch else None,
                    "no_v1_leak": bool(
                        after_switch is not None
                        and not ({e["billet_id"] for e in after_switch["entries"]}
                                 & {obs.billet_id for obs in fixture})
                    ),
                }
            finally:
                reopened.close()
        finally:
            pipeline.close()

    resource = VoidCheckAuditor().run_admission_topology_benchmark(
        billets=1200, micro_batch_size=16,
    )
    checks["resource_topology"] = resource
    all_passed = bool(
        checks["policy"]["nano_in_severe_crack_quarantined"]
        and checks["policy"]["healthy_nano_retained"]
        and checks["policy"]["reconciliation_passed"]
        and checks["determinism"]["partition_invariant"]
        and checks["determinism"]["repeat_invariant"]
        and checks["restart_readback"]["identical"]
        and checks["version_isolation"]["old_conclusions_absent_from_new_reconciliation"]
        and checks["restart_after_version_switch"]["no_v1_leak"]
        and resource["digest_equal"]
    )
    return {"command": "roster-check", "all_invariants_passed": all_passed, "checks": checks}


def run_demo() -> dict[str, object]:
    """Execute an end-to-end ceramic billet alignment demonstration with 5-mode check."""
    pipeline = CeramicPorosityPipeline(":memory:")
    try:
        obs = generate_synthetic_billets(36, seed=1407, include_faults=True)
        aligned = pipeline.align_batch(batch_id="demo-b4c-001", billets=obs, micro_batch_size=6)
        auditor = VoidCheckAuditor()
        equiv = auditor.verify_five_mode_equivalence(obs, micro_batch_size=6)
        return {
            "command": "demo",
            "alignment": aligned,
            "five_mode_equivalence": equiv.to_dict(),
        }
    finally:
        pipeline.close()


def run_bench(billets: int, micro_batch: int) -> dict[str, object]:
    """Run linear O(N) throughput, P95 latency, and tracemalloc peak memory benchmark."""
    auditor = VoidCheckAuditor()
    report = auditor.run_throughput_benchmark(billets=billets, micro_batch_size=micro_batch)
    return {
        "command": "bench",
        "metrics": report.to_dict(),
    }


def run_fault_replay() -> dict[str, object]:
    """Run deterministic fault-injection, idempotent replay, and shard retraction check."""
    pipeline = CeramicPorosityPipeline(":memory:")
    try:
        return {
            "command": "fault-replay",
            "result": pipeline.run_fault_replay(),
        }
    finally:
        pipeline.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m b4c_pore_align",
        description="B4C hot-pressed ballistic ceramic billet porosity alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("demo", help="Run end-to-end ceramic billet alignment demonstration")

    bench_p = sub.add_parser("bench", help="Run O(N) throughput, P95, and tracemalloc benchmark")
    bench_p.add_argument("--billets", type=int, default=600, help="Number of synthetic ceramic billets")
    bench_p.add_argument("--micro-batch", type=int, default=16, help="Micro-batch slice size")

    sub.add_parser("fault-replay", help="Replay cracked-die faults, idempotency, and shard retraction")

    sub.add_parser(
        "roster-check",
        help="Verify nano/die isolation, micro-vs-full roster equivalence, restart readback, and version scoping",
    )

    serve_p = sub.add_parser("serve", help="Start stdlib HTTP diagnostics server")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind TCP port")
    serve_p.add_argument("--db", default="/tmp/b4c_pore_state.sqlite3", help="SQLite WAL file path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "bench":
        print(json.dumps(run_bench(args.billets, args.micro_batch), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "fault-replay":
        print(json.dumps(run_fault_replay(), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "roster-check":
        print(json.dumps(run_roster_check(), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "serve":
        server = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.pipeline.close()
            server.server_close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
