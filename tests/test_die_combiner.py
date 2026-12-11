"""Unit tests for die_combiner deterministic multi-die reduction and offset stability."""

from __future__ import annotations

from fractions import Fraction
import random
import unittest

from b4c_pore_align.die_combiner import (
    DieShardCombiner,
    quantize_fixed,
    summarize_shifted_moments,
)
from b4c_pore_align.graphite_shield import ShieldedBilletRecord
from b4c_pore_align.press_rescale import ScaledBilletFeature


def _shielded(
    idx: int,
    die_id: str,
    porosity: float,
    weight: float = 1.0,
    feats: tuple[float, float, float, float] | None = None,
) -> ShieldedBilletRecord:
    vec = feats or (0.1 * idx, -0.05 * idx, 0.02 * (idx % 5), 0.15 * ((idx % 4) - 1.5))
    scaled = ScaledBilletFeature(
        canonical_key=("HPF-01", "RUN-01", die_id, idx % 12, f"B-{idx:04d}"),
        billet_id=f"B-{idx:04d}",
        die_id=die_id,
        additive_grade="standard",
        rule_version="b4c-hp-2026.1",
        profile_version="press-scale-v1",
        effective_weight=weight,
        closed_porosity_pct=porosity,
        raw_values=(36.0, 2150.0, 60.0, 9.5),
        features=vec,
        valid_mask=(True, True, True, True),
        sanitized_flags=(),
    )
    return ShieldedBilletRecord(
        scaled=scaled,
        effective_weight=weight,
        quarantined=False,
        nano_preserved=False,
    )


class TestDieCombiner(unittest.TestCase):
    def test_large_offset_cancellation_resistance(self) -> None:
        base = 1_000_000_000.0
        deltas = [0.0001, 0.0002, 0.0003, 0.0004]
        values = [base + d for d in deltas]
        mean_exact, var_exact, m2_exact = summarize_shifted_moments(values)

        expected_mean = Fraction(10**9) + Fraction(25, 100000)
        expected_var = Fraction(125, 10**10)
        self.assertEqual(mean_exact, expected_mean)
        self.assertEqual(var_exact, expected_var)
        self.assertEqual(m2_exact, expected_var * 4)

    def test_five_mode_reduction_bit_exact_agreement(self) -> None:
        combiner = DieShardCombiner()
        rng = random.Random(42)
        records = [
            _shielded(
                i,
                die_id=f"DIE-G{(i % 4) + 1:02d}",
                porosity=1.2 + (i % 7) * 0.1375 + i * 0.0025,
                weight=0.75 + (i % 3) * 0.5,
            )
            for i in range(28)
        ]

        single = combiner.merge_all([combiner.reduce_records([r]) for r in records])
        micro = combiner.merge_all(
            [combiner.reduce_records(records[i : i + 5]) for i in range(0, len(records), 5)]
        )
        full = combiner.reduce_records(records)

        shuffled_recs = list(records)
        rng.shuffle(shuffled_recs)
        shuffled = combiner.merge_all(
            [combiner.reduce_records(shuffled_recs[i : i + 3]) for i in range(0, len(shuffled_recs), 3)]
        )
        _, sharded = combiner.reduce_by_die_shards(shuffled_recs)

        for variant in (micro, full, shuffled, sharded):
            self.assertEqual(single.sum_w_q, variant.sum_w_q)
            self.assertEqual(single.anchor_y_q, variant.anchor_y_q)
            self.assertEqual(single.sum_w_dy_q, variant.sum_w_dy_q)
            self.assertEqual(single.sum_w_dy2_q, variant.sum_w_dy2_q)
            self.assertEqual(single.gram_q, variant.gram_q)
            self.assertEqual(single.rhs_q, variant.rhs_q)
            self.assertEqual(single.porosity_mean_exact(), variant.porosity_mean_exact())
            self.assertEqual(single.porosity_variance_exact(), variant.porosity_variance_exact())

    def test_merge_pair_commutativity_with_different_anchors(self) -> None:
        combiner = DieShardCombiner()
        s_a = combiner.reduce_records([_shielded(1, "DIE-G01", 1000000000.001, 1.5), _shielded(2, "DIE-G01", 1000000000.005, 2.0)])
        s_b = combiner.reduce_records([_shielded(3, "DIE-G02", 1000000000.002, 0.5), _shielded(4, "DIE-G02", 1000000000.009, 3.0)])

        ab = combiner.merge_pair(s_a, s_b)
        ba = combiner.merge_pair(s_b, s_a)
        self.assertEqual(ab.porosity_mean_exact(), ba.porosity_mean_exact())
        self.assertEqual(ab.porosity_m2_exact(), ba.porosity_m2_exact())
        self.assertEqual(ab.anchor_y_q, ba.anchor_y_q)

    def test_empty_shard_identity_element(self) -> None:
        combiner = DieShardCombiner()
        empty = combiner.reduce_records([])
        non_empty = combiner.reduce_records([_shielded(1, "DIE-G01", 2.4, 1.25)])

        self.assertTrue(empty.is_empty)
        self.assertEqual(combiner.merge_pair(empty, non_empty), non_empty)
        self.assertEqual(combiner.merge_pair(non_empty, empty), non_empty)

    def test_quarantined_records_are_excluded_from_reduction(self) -> None:
        combiner = DieShardCombiner()
        good = _shielded(1, "DIE-G01", 2.0, 1.0)
        bad = ShieldedBilletRecord(
            scaled=good.scaled,
            effective_weight=0.0,
            quarantined=True,
            nano_preserved=False,
            reason_code="thermocouple_out_of_bounds",
        )
        summary = combiner.reduce_records([good, bad])
        self.assertEqual(summary.billet_count, 1)
        self.assertEqual(summary.porosity_mean_exact(), Fraction(2))

    def test_finalize_produces_matching_gram_and_rhs(self) -> None:
        combiner = DieShardCombiner()
        rec = _shielded(1, "DIE-G01", 3.0, weight=2.0, feats=(1.0, 2.0, -1.0, 0.5))
        res = combiner.finalize(combiner.reduce_records([rec]))
        self.assertAlmostEqual(res.total_weight, 2.0, places=12)
        self.assertAlmostEqual(res.porosity_mean_pct, 3.0, places=12)
        self.assertAlmostEqual(res.gram_matrix[0][1], 4.0, places=12)
        self.assertAlmostEqual(res.rhs_vector[1], 12.0, places=12)

    def test_quantize_fixed_rejects_nonfinite(self) -> None:
        with self.assertRaises(ValueError):
            quantize_fixed(float("nan"))
        with self.assertRaises(ValueError):
            quantize_fixed(float("inf"))


if __name__ == "__main__":
    unittest.main()
