"""Contracts for porosity residual reconciliation, 5-mode equivalence, and throughput checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PorosityReconciliation:
    """Pre-batch vs post-batch billet conservation and residual porosity balance."""

    active_input_count: int
    aligned_count: int
    quarantined_count: int
    count_balanced: bool
    active_input_weight: float
    aligned_weight: float
    suppressed_weight: float
    weight_delta: float
    weight_balanced: bool
    pre_step_weighted_rmse: float
    post_step_weighted_rmse: float
    post_step_weighted_mae: float
    residual_balance_delta: float
    residual_balanced: bool
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_input_count": self.active_input_count, "aligned_count": self.aligned_count,
            "quarantined_count": self.quarantined_count, "count_balanced": self.count_balanced,
            "active_input_weight": self.active_input_weight, "aligned_weight": self.aligned_weight,
            "suppressed_weight": self.suppressed_weight, "weight_delta": self.weight_delta,
            "weight_balanced": self.weight_balanced, "pre_step_weighted_rmse": self.pre_step_weighted_rmse,
            "post_step_weighted_rmse": self.post_step_weighted_rmse, "post_step_weighted_mae": self.post_step_weighted_mae,
            "residual_balance_delta": self.residual_balance_delta, "residual_balanced": self.residual_balanced,
            "all_passed": self.all_passed,
        }


@dataclass(frozen=True)
class ModeSnapshot:
    """Numerical readout captured for one execution topology."""

    mode_name: str
    billet_count: int
    total_weight: float
    porosity_mean_pct: float
    porosity_variance: float
    porosity_m2: float
    weights: tuple[float, ...]
    bias: float


@dataclass(frozen=True)
class FiveModeEquivalenceReport:
    """Comparison across single, micro-batch, full-batch, shuffled, and sharded modes."""

    tolerance: float
    max_mean_delta: float
    max_variance_delta: float
    max_weight_delta: float
    max_bias_delta: float
    all_equivalent: bool
    snapshots: tuple[ModeSnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tolerance": self.tolerance, "max_mean_delta": self.max_mean_delta,
            "max_variance_delta": self.max_variance_delta, "max_weight_delta": self.max_weight_delta,
            "max_bias_delta": self.max_bias_delta, "all_equivalent": self.all_equivalent,
            "modes": [s.mode_name for s in self.snapshots],
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, latency P95, and tracemalloc peak memory metrics."""

    billets: int
    micro_batch_size: int
    total_elapsed_ms: float
    throughput_billets_per_sec: float
    p95_slice_ms: float
    peak_memory_kb: float
    aligned_billets: int
    quarantined_billets: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "billets": self.billets, "micro_batch_size": self.micro_batch_size,
            "total_elapsed_ms": round(self.total_elapsed_ms, 3),
            "throughput_billets_per_sec": round(self.throughput_billets_per_sec, 2),
            "p95_slice_ms": round(self.p95_slice_ms, 4), "peak_memory_kb": round(self.peak_memory_kb, 2),
            "aligned_billets": self.aligned_billets, "quarantined_billets": self.quarantined_billets,
        }
