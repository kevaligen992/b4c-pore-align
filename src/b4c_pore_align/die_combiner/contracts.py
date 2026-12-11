"""Contracts for deterministic multi-die ceramic shard reduction."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


FEATURE_DIM: int = 4
QUANT_SCALE: int = 10**12


@dataclass(frozen=True)
class DieShardSummary:
    """Exact anchor-shifted sufficient statistics for one or more graphite die shards."""

    shard_label: str
    die_ids: tuple[str, ...]
    billet_count: int
    min_canonical_key: tuple[str, str, str, int, str] | None
    anchor_y_q: int
    sum_w_q: int
    sum_w_dy_q: int
    sum_w_dy2_q: int
    sum_wy_q: int
    sum_wx_q: tuple[int, ...]
    gram_q: tuple[tuple[int, ...], ...]
    rhs_q: tuple[int, ...]

    @property
    def is_empty(self) -> bool:
        return self.billet_count == 0 or self.sum_w_q <= 0

    def total_weight_exact(self) -> Fraction:
        return Fraction(self.sum_w_q, QUANT_SCALE)

    def porosity_mean_exact(self) -> Fraction:
        if self.is_empty:
            return Fraction(0)
        return Fraction(self.anchor_y_q, QUANT_SCALE) + Fraction(
            self.sum_w_dy_q, self.sum_w_q * QUANT_SCALE
        )

    def porosity_m2_exact(self) -> Fraction:
        if self.is_empty:
            return Fraction(0)
        num = self.sum_w_dy2_q * self.sum_w_q - self.sum_w_dy_q * self.sum_w_dy_q
        if num < 0:
            num = 0
        return Fraction(num, self.sum_w_q * (QUANT_SCALE**3))

    def porosity_variance_exact(self) -> Fraction:
        if self.is_empty:
            return Fraction(0)
        return self.porosity_m2_exact() / self.total_weight_exact()

    def feature_means_exact(self) -> tuple[Fraction, ...]:
        if self.is_empty:
            return tuple(Fraction(0) for _ in range(FEATURE_DIM))
        return tuple(Fraction(v, self.sum_w_q * QUANT_SCALE) for v in self.sum_wx_q)

    def gram_matrix_exact(self) -> tuple[tuple[Fraction, ...], ...]:
        denom = QUANT_SCALE**3
        return tuple(tuple(Fraction(cell, denom) for cell in row) for row in self.gram_q)

    def rhs_vector_exact(self) -> tuple[Fraction, ...]:
        denom = QUANT_SCALE**3
        return tuple(Fraction(cell, denom) for cell in self.rhs_q)


@dataclass(frozen=True)
class GlobalReductionResult:
    """Floating-point readout paired with exact rational shard reduction statistics."""

    summary: DieShardSummary
    total_weight: float
    billet_count: int
    porosity_mean_pct: float
    porosity_variance: float
    porosity_m2: float
    feature_means: tuple[float, ...]
    gram_matrix: tuple[tuple[float, ...], ...]
    rhs_vector: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "die_ids": list(self.summary.die_ids),
            "billet_count": self.billet_count,
            "total_weight": self.total_weight,
            "porosity_mean_pct": self.porosity_mean_pct,
            "porosity_variance": self.porosity_variance,
            "porosity_m2": self.porosity_m2,
            "feature_means": list(self.feature_means),
            "gram_matrix": [list(row) for row in self.gram_matrix],
            "rhs_vector": list(self.rhs_vector),
        }
