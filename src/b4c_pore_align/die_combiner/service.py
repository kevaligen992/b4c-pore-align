"""Order-invariant graphite die shard reduction with exact anchor-shifted second moments."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
from fractions import Fraction
import math
from typing import Iterable, Sequence

from ..graphite_shield.contracts import ShieldedBilletRecord
from .contracts import (
    FEATURE_DIM,
    QUANT_SCALE,
    DieShardSummary,
    GlobalReductionResult,
)

_SCALE_DEC = Decimal(QUANT_SCALE)


def quantize_fixed(value: float) -> int:
    """Convert finite float into exact fixed-point integer at 10^-12 precision."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value cannot be quantized: {value!r}")
    return int((Decimal(repr(float(value))) * _SCALE_DEC).to_integral_value(rounding=ROUND_HALF_EVEN))


def _zero_summary(label: str = "empty") -> DieShardSummary:
    zero_row = tuple(0 for _ in range(FEATURE_DIM))
    return DieShardSummary(label, (), 0, None, 0, 0, 0, 0, 0, zero_row, tuple(zero_row for _ in range(FEATURE_DIM)), zero_row)


def _reanchor_sums(
    sum_w_q: int, old_anchor_q: int, new_anchor_q: int, sum_w_dy_q: int, sum_w_dy2_q: int,
) -> tuple[int, int]:
    """Shift exact weighted first and second offset moments to a new anchor point."""
    delta = old_anchor_q - new_anchor_q
    if delta == 0:
        return sum_w_dy_q, sum_w_dy2_q
    return sum_w_dy_q + sum_w_q * delta, sum_w_dy2_q + 2 * delta * sum_w_dy_q + sum_w_q * delta * delta


def summarize_shifted_moments(
    values: Sequence[float], weights: Sequence[float] | None = None,
) -> tuple[Fraction, Fraction, Fraction]:
    """Compute exact (mean, variance, centered_m2) resistant to huge baseline offsets."""
    if not values:
        return Fraction(0), Fraction(0), Fraction(0)
    w_seq = weights if weights is not None else [1.0] * len(values)
    if len(w_seq) != len(values):
        raise ValueError("values and weights must have equal length")
    pairs = sorted((quantize_fixed(v), quantize_fixed(w)) for v, w in zip(values, w_seq) if w > 0.0)
    if not pairs:
        return Fraction(0), Fraction(0), Fraction(0)

    anchor_q = pairs[0][0]
    sum_w = sum_dy = sum_dy2 = 0
    for y_q, w_q in pairs:
        dy = y_q - anchor_q
        sum_w += w_q
        sum_dy += w_q * dy
        sum_dy2 += w_q * dy * dy

    mean_exact = Fraction(anchor_q, QUANT_SCALE) + Fraction(sum_dy, sum_w * QUANT_SCALE)
    m2_exact = Fraction(max(0, sum_dy2 * sum_w - sum_dy * sum_dy), sum_w * (QUANT_SCALE**3))
    return mean_exact, m2_exact / Fraction(sum_w, QUANT_SCALE), m2_exact


class DieShardCombiner:
    """Deterministic reducer guaranteeing 5-mode numerical equivalence across die shards."""

    def reduce_records(self, records: Iterable[ShieldedBilletRecord], shard_label: str = "shard") -> DieShardSummary:
        """Reduce shielded billet records into exact anchor-shifted sufficient statistics."""
        active = sorted(
            (rec for rec in records if not rec.quarantined and rec.effective_weight > 0.0),
            key=lambda item: item.scaled.canonical_key,
        )
        if not active:
            return _zero_summary(shard_label)

        min_key = active[0].scaled.canonical_key
        anchor_y_q = quantize_fixed(active[0].scaled.closed_porosity_pct)
        sum_w_q = sum_w_dy_q = sum_w_dy2_q = sum_wy_q = 0
        sum_wx_q = [0] * FEATURE_DIM
        gram_q = [[0] * FEATURE_DIM for _ in range(FEATURE_DIM)]
        rhs_q = [0] * FEATURE_DIM
        die_set: set[str] = set()

        for rec in active:
            w_q = quantize_fixed(rec.effective_weight)
            if w_q <= 0:
                continue
            y_q = quantize_fixed(rec.scaled.closed_porosity_pct)
            x_q = [quantize_fixed(val) for val in rec.scaled.features]
            dy = y_q - anchor_y_q
            sum_w_q += w_q
            sum_w_dy_q += w_q * dy
            sum_w_dy2_q += w_q * dy * dy
            sum_wy_q += w_q * y_q
            die_set.add(rec.scaled.die_id)
            for i in range(FEATURE_DIM):
                wxi = w_q * x_q[i]
                sum_wx_q[i] += wxi
                rhs_q[i] += wxi * y_q
                row_i = gram_q[i]
                for j in range(FEATURE_DIM):
                    row_i[j] += wxi * x_q[j]

        return DieShardSummary(
            shard_label, tuple(sorted(die_set)), len(active), min_key, anchor_y_q,
            sum_w_q, sum_w_dy_q, sum_w_dy2_q, sum_wy_q, tuple(sum_wx_q),
            tuple(tuple(row) for row in gram_q), tuple(rhs_q),
        )

    def merge_pair(self, left: DieShardSummary, right: DieShardSummary) -> DieShardSummary:
        """Associatively and commutatively combine two exact shard summaries."""
        if left.is_empty:
            return right
        if right.is_empty:
            return left
        assert left.min_canonical_key is not None and right.min_canonical_key is not None
        if left.min_canonical_key <= right.min_canonical_key:
            new_min_key, new_anchor_q = left.min_canonical_key, left.anchor_y_q
        else:
            new_min_key, new_anchor_q = right.min_canonical_key, right.anchor_y_q

        l_dy, l_dy2 = _reanchor_sums(left.sum_w_q, left.anchor_y_q, new_anchor_q, left.sum_w_dy_q, left.sum_w_dy2_q)
        r_dy, r_dy2 = _reanchor_sums(right.sum_w_q, right.anchor_y_q, new_anchor_q, right.sum_w_dy_q, right.sum_w_dy2_q)
        merged_wx = tuple(left.sum_wx_q[i] + right.sum_wx_q[i] for i in range(FEATURE_DIM))
        merged_rhs = tuple(left.rhs_q[i] + right.rhs_q[i] for i in range(FEATURE_DIM))
        merged_gram = tuple(
            tuple(left.gram_q[i][j] + right.gram_q[i][j] for j in range(FEATURE_DIM))
            for i in range(FEATURE_DIM)
        )
        return DieShardSummary(
            "merged", tuple(sorted(set(left.die_ids) | set(right.die_ids))),
            left.billet_count + right.billet_count, new_min_key, new_anchor_q,
            left.sum_w_q + right.sum_w_q, l_dy + r_dy, l_dy2 + r_dy2,
            left.sum_wy_q + right.sum_wy_q, merged_wx, merged_gram, merged_rhs,
        )

    def merge_all(self, summaries: Iterable[DieShardSummary]) -> DieShardSummary:
        """Reduce an arbitrary iterable of die shard summaries in canonical key order."""
        non_empty = [s for s in summaries if not s.is_empty]
        if not non_empty:
            return _zero_summary("global")
        non_empty.sort(key=lambda s: (s.min_canonical_key or (), s.die_ids))
        acc = non_empty[0]
        for nxt in non_empty[1:]:
            acc = self.merge_pair(acc, nxt)
        return acc

    def reduce_by_die_shards(
        self, records: Iterable[ShieldedBilletRecord],
    ) -> tuple[dict[str, DieShardSummary], DieShardSummary]:
        """Group shielded records by die_id, reduce each die independently, and merge globally."""
        buckets: dict[str, list[ShieldedBilletRecord]] = {}
        for rec in records:
            if not rec.quarantined and rec.effective_weight > 0.0:
                buckets.setdefault(rec.scaled.die_id, []).append(rec)
        per_die = {die_id: self.reduce_records(items, f"die:{die_id}") for die_id, items in sorted(buckets.items())}
        return per_die, self.merge_all(per_die.values())

    def finalize(self, summary: DieShardSummary) -> GlobalReductionResult:
        """Convert exact rational reduction summary into floating-point diagnostic readout."""
        return GlobalReductionResult(
            summary=summary, total_weight=float(summary.total_weight_exact()),
            billet_count=summary.billet_count, porosity_mean_pct=float(summary.porosity_mean_exact()),
            porosity_variance=float(summary.porosity_variance_exact()),
            porosity_m2=float(summary.porosity_m2_exact()),
            feature_means=tuple(float(v) for v in summary.feature_means_exact()),
            gram_matrix=tuple(tuple(float(c) for c in row) for row in summary.gram_matrix_exact()),
            rhs_vector=tuple(float(v) for v in summary.rhs_vector_exact()),
        )
