"""Command-line entry points for B4C ceramic billet porosity alignment."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .http_api import create_http_server
from .pipeline import CeramicPorosityPipeline
from .void_check.service import VoidCheckAuditor, generate_synthetic_billets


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
