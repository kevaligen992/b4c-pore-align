"""Unit tests for void_check reconciliation, 5-mode equivalence, and benchmark."""

from __future__ import annotations

import unittest

from b4c_pore_align.billet_batch import BilletBatchNormalizer
from b4c_pore_align.densify_grad import DensifyGradientEngine, RidgeRuleSpec
from b4c_pore_align.die_combiner import DieShardCombiner
from b4c_pore_align.graphite_shield import GraphiteDieShield
from b4c_pore_align.press_rescale import PressFeatureRescaler, load_default_profile
from b4c_pore_align.void_check import VoidCheckAuditor, generate_synthetic_billets


class TestVoidCheck(unittest.TestCase):
    def test_five_mode_equivalence_passes_with_faults_and_nano_billets(self) -> None:
        obs = generate_synthetic_billets(48, seed=1407, include_faults=True)
        auditor = VoidCheckAuditor()
        report = auditor.verify_five_mode_equivalence(obs, micro_batch_size=5, tolerance=1e-12)
        self.assertTrue(report.all_equivalent)
        self.assertLessEqual(report.max_mean_delta, 1e-12)
        self.assertLessEqual(report.max_variance_delta, 1e-12)
        self.assertLessEqual(report.max_weight_delta, 1e-12)
        self.assertLessEqual(report.max_bias_delta, 1e-12)
        self.assertEqual(len(report.snapshots), 5)

    def test_pre_post_porosity_reconciliation_conserves_counts_weights_and_residuals(self) -> None:
        obs = generate_synthetic_billets(40, seed=99, include_faults=True)
        norm = BilletBatchNormalizer().normalize(obs)
        scaled = PressFeatureRescaler(load_default_profile()).rescale_batch(norm.active_records)
        shielded = GraphiteDieShield().screen_batch(scaled.records)

        spec = RidgeRuleSpec(learning_rate=0.2, ridge_lambda=0.05)
        engine = DensifyGradientEngine(spec)
        pre_state = engine.state
        summary = DieShardCombiner().reduce_records(shielded.accepted_records)
        engine.accumulate(summary, rule_version=spec.rule_version, profile_version=spec.profile_version)
        step = engine.apply_step()

        rec = VoidCheckAuditor().reconcile_batch(shielded, pre_state, step.new_state)
        self.assertTrue(rec.all_passed)
        self.assertTrue(rec.count_balanced)
        self.assertTrue(rec.weight_balanced)
        self.assertTrue(rec.residual_balanced)
        self.assertLess(rec.post_step_weighted_rmse, rec.pre_step_weighted_rmse)

    def test_benchmark_reports_throughput_p95_and_peak_memory(self) -> None:
        auditor = VoidCheckAuditor()
        bench = auditor.run_throughput_benchmark(billets=240, micro_batch_size=12)
        self.assertEqual(bench.billets, 240)
        self.assertGreater(bench.throughput_billets_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_slice_ms, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertGreater(bench.aligned_billets, 180)

    def test_synthetic_generator_is_deterministic_for_fixed_seed(self) -> None:
        a = generate_synthetic_billets(20, seed=777, include_faults=True)
        b = generate_synthetic_billets(20, seed=777, include_faults=True)
        self.assertEqual(a, b)

    def test_five_mode_equivalence_handles_single_die_edge_case(self) -> None:
        obs = generate_synthetic_billets(10, seed=123, include_faults=False)
        single_die = [
            type(o)(**{**o.to_dict(), "die_id": "DIE-SINGLE"})
            for o in obs
        ]
        report = VoidCheckAuditor().verify_five_mode_equivalence(single_die, micro_batch_size=3)
        self.assertTrue(report.all_equivalent)
        self.assertEqual(report.snapshots[0].billet_count, 10)

    def test_reconciliation_handles_empty_accepted_records_gracefully(self) -> None:
        obs = generate_synthetic_billets(4, seed=5)
        corrupted = [type(o)(**{**o.to_dict(), "temperature_c": 3200.0}) for o in obs]
        norm = BilletBatchNormalizer().normalize(corrupted)
        scaled = PressFeatureRescaler(load_default_profile()).rescale_batch(norm.active_records)
        shielded = GraphiteDieShield().screen_batch(scaled.records)
        state = DensifyGradientEngine().state
        rec = VoidCheckAuditor().reconcile_batch(shielded, state, state)
        self.assertTrue(rec.all_passed)
        self.assertEqual(rec.aligned_count, 0)
        self.assertEqual(rec.quarantined_count, 4)


if __name__ == "__main__":
    unittest.main()
