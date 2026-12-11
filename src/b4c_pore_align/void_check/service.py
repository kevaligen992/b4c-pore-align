"""Porosity residual reconciliation, 5-mode equivalence checker, and O(N) benchmark."""

from __future__ import annotations

import gc
import math
import random
import time
import tracemalloc
from typing import Sequence

from ..billet_batch.contracts import BilletObservation
from ..billet_batch.service import BilletBatchNormalizer
from ..densify_grad.contracts import RidgeModelState, RidgeRuleSpec
from ..densify_grad.service import DensifyGradientEngine
from ..die_combiner.service import DieShardCombiner
from ..graphite_shield.contracts import ShieldedBilletRecord, ShieldLedgerReport
from ..graphite_shield.service import (
    GraphiteDieShield,
    build_admission_roster,
    build_admission_roster_from_micro_batches,
)
from ..press_rescale.contracts import RescaleProfile
from ..press_rescale.service import PressFeatureRescaler, load_default_profile
from .contracts import (
    BenchmarkReport,
    FiveModeEquivalenceReport,
    ModeSnapshot,
    PorosityReconciliation,
)


def generate_synthetic_billets(
    count: int, *, seed: int = 1407, rule_version: str = "b4c-hp-2026.1",
    profile_version: str = "press-scale-v1", include_faults: bool = False,
) -> list[BilletObservation]:
    """Generate deterministic boron carbide hot-pressed ceramic billet observations."""
    rng = random.Random(seed)
    dies = ("DIE-G01", "DIE-G02", "DIE-G03", "DIE-G04", "DIE-G05", "DIE-G06")
    records: list[BilletObservation] = []
    for idx in range(count):
        is_nano = idx % 17 == 0
        pressure = 34.0 + rng.uniform(-4.5, 6.0)
        temp = 2145.0 + rng.uniform(-55.0, 65.0)
        dwell = 58.0 + rng.uniform(-12.0, 22.0)
        bet = rng.uniform(18.0, 28.0) if is_nano else rng.uniform(6.5, 12.5)
        base_porosity = (
            2.15 - 0.045 * (pressure - 36.0) - 0.006 * (temp - 2150.0)
            - 0.012 * (dwell - 60.0) - 0.055 * (bet - 9.5) + rng.uniform(-0.08, 0.08)
        )
        porosity = max(0.08, min(0.32, base_porosity * 0.22)) if is_nano else max(0.6, min(6.5, base_porosity))
        soak_sec, filled, pad = 1800.0 + (idx % 40) * 60.0, True, False
        if include_faults:
            if idx % 29 == 7:
                pad = True
            elif idx % 31 == 11:
                filled = False
            elif idx % 37 == 13:
                soak_sec = 420.0
            elif idx % 41 == 19:
                temp = 2980.0
        records.append(BilletObservation(
            furnace_id=f"HPF-{(idx % 2) + 1:02d}", press_run_id="RUN-20261210-B4C",
            die_id=dies[idx % len(dies)], cavity_slot=idx % 12, billet_id=f"B4C-{idx:05d}",
            soak_sec=soak_sec, soak_start_sec=1200.0, soak_end_sec=4800.0,
            cavity_filled=filled, is_padding=pad, cavity_weight=1.0 + (idx % 3) * 0.25,
            pressure_mpa=pressure, temperature_c=temp, dwell_min=dwell, bet_m2_g=bet,
            closed_porosity_pct=round(porosity, 6),
            additive_grade="nano_tib2" if is_nano else "standard",
            rule_version=rule_version, profile_version=profile_version,
        ))
    return records


def _weighted_error_metrics(
    records: Sequence[ShieldedBilletRecord], state: RidgeModelState,
) -> tuple[float, float, float]:
    total_w = math.fsum(r.effective_weight for r in records)
    if not records or total_w <= 0.0:
        return 0.0, 0.0, 0.0
    sq_err = abs_err = direct_res = wy_sum = wyhat_sum = 0.0
    for rec in records:
        w, y = rec.effective_weight, rec.scaled.closed_porosity_pct
        y_hat = math.fsum(wt * x for wt, x in zip(state.weights, rec.scaled.features)) + state.bias
        err = y - y_hat
        sq_err += w * err * err
        abs_err += w * abs(err)
        direct_res += w * err
        wy_sum += w * y
        wyhat_sum += w * y_hat
    return math.sqrt(sq_err / total_w), abs_err / total_w, abs(direct_res - (wy_sum - wyhat_sum))


class VoidCheckAuditor:
    """Reconciles ceramic porosity balances and verifies 5-mode numerical determinism."""

    def reconcile_batch(
        self, shield_report: ShieldLedgerReport, pre_state: RidgeModelState,
        post_state: RidgeModelState, tolerance: float = 1e-9,
    ) -> PorosityReconciliation:
        """Verify billet counts, physical weights, and closed-pore residual balance."""
        count_ok = shield_report.input_count == shield_report.accepted_count + shield_report.quarantined_count
        w_delta = abs((shield_report.accepted_weight_sum + shield_report.suppressed_weight_sum) - shield_report.input_weight_sum)
        weight_ok = w_delta <= tolerance
        pre_rmse, _, _ = _weighted_error_metrics(shield_report.accepted_records, pre_state)
        post_rmse, post_mae, res_delta = _weighted_error_metrics(shield_report.accepted_records, post_state)
        res_ok = res_delta <= tolerance
        return PorosityReconciliation(
            active_input_count=shield_report.input_count, aligned_count=shield_report.accepted_count,
            quarantined_count=shield_report.quarantined_count, count_balanced=count_ok,
            active_input_weight=shield_report.input_weight_sum, aligned_weight=shield_report.accepted_weight_sum,
            suppressed_weight=shield_report.suppressed_weight_sum, weight_delta=w_delta, weight_balanced=weight_ok,
            pre_step_weighted_rmse=pre_rmse, post_step_weighted_rmse=post_rmse, post_step_weighted_mae=post_mae,
            residual_balance_delta=res_delta, residual_balanced=res_ok, all_passed=count_ok and weight_ok and res_ok,
        )

    def _run_topology(
        self, mode_name: str, records: Sequence[ShieldedBilletRecord], spec: RidgeRuleSpec,
        *, chunk_size: int | None = None, by_die: bool = False,
    ) -> ModeSnapshot:
        combiner = DieShardCombiner()
        engine = DensifyGradientEngine(spec)
        if by_die:
            per_die, _ = combiner.reduce_by_die_shards(records)
            summaries = list(per_die.values())
        elif chunk_size is None:
            summaries = [combiner.reduce_records(records, shard_label=mode_name)]
        else:
            summaries = [
                combiner.reduce_records(records[i : i + chunk_size], shard_label=f"{mode_name}_{i}")
                for i in range(0, len(records), chunk_size)
            ]
        finalized = combiner.finalize(combiner.merge_all(summaries))
        for part in summaries:
            engine.accumulate(part, rule_version=spec.rule_version, profile_version=spec.profile_version)
        step_res = engine.apply_step()
        return ModeSnapshot(
            mode_name, finalized.billet_count, finalized.total_weight, finalized.porosity_mean_pct,
            finalized.porosity_variance, finalized.porosity_m2, step_res.new_state.weights, step_res.new_state.bias,
        )

    def verify_five_mode_equivalence(
        self, observations: Sequence[BilletObservation], *, micro_batch_size: int = 4,
        profile: RescaleProfile | None = None, rule_spec: RidgeRuleSpec | None = None,
        tolerance: float = 1e-12,
    ) -> FiveModeEquivalenceReport:
        """Compare single, micro-batch, full-batch, shuffled, and multi-die sharded topologies."""
        spec = rule_spec or RidgeRuleSpec()
        norm = BilletBatchNormalizer().normalize(observations, expected_rule_version=spec.rule_version)
        scaled = PressFeatureRescaler(profile or load_default_profile()).rescale_batch(norm.active_records)
        accepted = list(GraphiteDieShield().screen_batch(scaled.records).accepted_records)
        shuffled = list(accepted)
        random.Random(202611).shuffle(shuffled)
        mb = max(2, micro_batch_size)
        snapshots = (
            self._run_topology("single_record", accepted, spec, chunk_size=1),
            self._run_topology("micro_batch", accepted, spec, chunk_size=mb),
            self._run_topology("full_batch", accepted, spec, chunk_size=None),
            self._run_topology("shuffled_order", shuffled, spec, chunk_size=mb),
            self._run_topology("multi_die_sharded", shuffled, spec, by_die=True),
        )
        ref = snapshots[0]
        d_mean = max(abs(s.porosity_mean_pct - ref.porosity_mean_pct) for s in snapshots)
        d_var = max(abs(s.porosity_variance - ref.porosity_variance) for s in snapshots)
        d_bias = max(abs(s.bias - ref.bias) for s in snapshots)
        d_weight = max(abs(s.weights[i] - ref.weights[i]) for s in snapshots for i in range(len(ref.weights)))
        all_ok = max(d_mean, d_var, d_weight, d_bias) <= tolerance
        return FiveModeEquivalenceReport(tolerance, d_mean, d_var, d_weight, d_bias, all_ok, snapshots)

    def run_throughput_benchmark(self, *, billets: int = 600, micro_batch_size: int = 16) -> BenchmarkReport:
        """Measure O(N) alignment throughput, P95 slice latency, and tracemalloc peak memory."""
        obs = generate_synthetic_billets(billets, seed=1407, include_faults=True)
        combiner, spec = DieShardCombiner(), RidgeRuleSpec()
        engine = DensifyGradientEngine(spec)
        was_tracing = tracemalloc.is_tracing()
        tracemalloc.reset_peak() if was_tracing else tracemalloc.start()

        t_start = time.perf_counter()
        norm = BilletBatchNormalizer().normalize(obs, expected_rule_version=spec.rule_version)
        scaled = PressFeatureRescaler(load_default_profile()).rescale_batch(norm.active_records)
        shielded = GraphiteDieShield().screen_batch(scaled.records)
        step = max(1, micro_batch_size)
        latencies: list[float] = []
        for i in range(0, len(shielded.accepted_records), step):
            t0 = time.perf_counter()
            chunk = combiner.reduce_records(shielded.accepted_records[i : i + step], shard_label=f"mb_{i}")
            engine.accumulate(chunk, rule_version=spec.rule_version, profile_version=spec.profile_version)
            latencies.append((time.perf_counter() - t0) * 1000.0)
        engine.apply_step()
        total_ms = (time.perf_counter() - t_start) * 1000.0

        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        latencies.sort()
        p95_ms = latencies[min(len(latencies) - 1, int(math.ceil(0.95 * len(latencies))) - 1)] if latencies else 0.0
        throughput = (billets / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0
        return BenchmarkReport(
            billets, step, total_ms, throughput, p95_ms, peak_bytes / 1024.0,
            shielded.accepted_count, shielded.quarantined_count,
        )

    def run_admission_topology_benchmark(
        self, *, billets: int = 1200, micro_batch_size: int = 16, seed: int = 20261211,
    ) -> dict[str, object]:
        """Compare micro-batch vs full-batch admission roster time and peak memory.

        Both topologies run the same deterministic synthetic population and the
        same global shield adjudication; the micro path only cuts the rescale
        iteration.  The returned digests must match and the micro path must not
        regress peak memory or wall time beyond measurement noise.
        """
        observations = generate_synthetic_billets(
            billets, seed=seed, include_faults=True,
        )
        rule_version = "b4c-hp-2026.1"
        profile_version = "press-scale-v1"
        was_tracing = tracemalloc.is_tracing()

        def _measure(topology: str) -> dict[str, object]:
            gc.collect()
            if tracemalloc.is_tracing():
                tracemalloc.reset_peak()
            else:
                tracemalloc.start()
            t0 = time.perf_counter()
            norm = BilletBatchNormalizer().normalize(
                observations, expected_rule_version=rule_version
            )
            rescaler = PressFeatureRescaler(load_default_profile())
            active = norm.active_records
            if topology == "full":
                scaled = rescaler.rescale_batch(active).records
                roster = build_admission_roster(
                    scaled, rule_version=rule_version, profile_version=profile_version,
                    scope="full",
                )
            else:
                chunks = [
                    rescaler.rescale_batch(active[i : i + micro_batch_size]).records
                    for i in range(0, len(active), micro_batch_size)
                ]
                roster = build_admission_roster_from_micro_batches(
                    chunks, rule_version=rule_version, profile_version=profile_version,
                    scope="micro_batch",
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            summary = roster.to_dict()
            return {
                "elapsed_ms": round(elapsed_ms, 3),
                "peak_memory_kb": round(peak_bytes / 1024.0, 2),
                "roster_digest": summary["roster_digest"],
                "admitted_count": summary["admitted_count"],
                "quarantined_count": summary["quarantined_count"],
                "nano_preserved_count": summary["nano_preserved_count"],
                "nano_quarantined_count": summary["nano_quarantined_count"],
                "active_billets": len(active),
            }

        full_metrics = _measure("full")
        micro_metrics = _measure("micro")
        if not was_tracing:
            tracemalloc.stop()

        active_count = int(full_metrics["active_billets"])
        full_ms = float(full_metrics["elapsed_ms"])
        micro_ms = float(micro_metrics["elapsed_ms"])
        full_peak = float(full_metrics["peak_memory_kb"]) * 1024.0
        micro_peak = float(micro_metrics["peak_memory_kb"]) * 1024.0
        digest_equal = full_metrics["roster_digest"] == micro_metrics["roster_digest"]
        time_ratio = micro_ms / full_ms if full_ms > 0 else 0.0
        memory_ratio = micro_peak / full_peak if full_peak > 0 else 0.0
        return {
            "billets": billets,
            "active_billets": active_count,
            "micro_batch_size": micro_batch_size,
            "digest_equal": digest_equal,
            "full": {k: v for k, v in full_metrics.items() if k != "active_billets"},
            "micro": {k: v for k, v in micro_metrics.items() if k != "active_billets"},
            "elapsed_ratio_micro_over_full": round(time_ratio, 4),
            "peak_memory_ratio_micro_over_full": round(memory_ratio, 4),
            "micro_within_time_budget": micro_ms <= full_ms * 1.25,
            "memory_not_grown": micro_peak <= full_peak * 1.05,
        }
