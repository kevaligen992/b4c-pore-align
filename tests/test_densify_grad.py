"""Unit tests for densify_grad version-locked micro-batch ridge accumulation."""

from __future__ import annotations

import math
import unittest

from b4c_pore_align.densify_grad import (
    DensifyGradientEngine,
    RidgeRuleSpec,
    VersionLockError,
    clip_gradient_vector,
)
from b4c_pore_align.die_combiner import DieShardCombiner
from b4c_pore_align.graphite_shield import ShieldedBilletRecord
from b4c_pore_align.press_rescale import ScaledBilletFeature


def _records(count: int, rule_version: str = "b4c-hp-2026.1") -> list[ShieldedBilletRecord]:
    out: list[ShieldedBilletRecord] = []
    for i in range(count):
        x = ((i % 5) - 2.0) * 0.4
        z = ((i % 3) - 1.0) * 0.5
        y = 1.9 - 0.35 * x + 0.25 * z
        scaled = ScaledBilletFeature(
            canonical_key=("HPF-01", "RUN-01", f"DIE-G{(i % 2) + 1:02d}", i, f"B-{i:03d}"),
            billet_id=f"B-{i:03d}",
            die_id=f"DIE-G{(i % 2) + 1:02d}",
            additive_grade="standard",
            rule_version=rule_version,
            profile_version="press-scale-v1",
            effective_weight=1.0 + (i % 2) * 0.5,
            closed_porosity_pct=y,
            raw_values=(36.0, 2150.0, 60.0, 9.5),
            features=(x, z, 0.1 * (i % 4), -0.05 * (i % 3)),
            valid_mask=(True, True, True, True),
            sanitized_flags=(),
        )
        out.append(ShieldedBilletRecord(scaled=scaled, effective_weight=scaled.effective_weight, quarantined=False, nano_preserved=False))
    return out


class TestDensifyGrad(unittest.TestCase):
    def test_micro_batch_accumulation_matches_full_batch_gradient_and_step(self) -> None:
        combiner = DieShardCombiner()
        recs = _records(12)
        spec = RidgeRuleSpec(ridge_lambda=0.05, learning_rate=0.2, max_grad_norm=5.0)

        eng_full = DensifyGradientEngine(spec)
        eng_full.accumulate(combiner.reduce_records(recs), rule_version=spec.rule_version, profile_version=spec.profile_version)
        res_full = eng_full.apply_step()

        eng_micro = DensifyGradientEngine(spec)
        for i in range(0, len(recs), 3):
            eng_micro.accumulate(combiner.reduce_records(recs[i : i + 3]), rule_version=spec.rule_version, profile_version=spec.profile_version)
        res_micro = eng_micro.apply_step()

        self.assertEqual(res_micro.micro_batches_consumed, 4)
        self.assertAlmostEqual(res_full.new_state.bias, res_micro.new_state.bias, places=12)
        for wf, wm in zip(res_full.new_state.weights, res_micro.new_state.weights):
            self.assertAlmostEqual(wf, wm, places=12)

    def test_version_switch_clears_stale_accumulated_gradients(self) -> None:
        combiner = DieShardCombiner()
        recs = _records(6)
        v1 = RidgeRuleSpec(rule_version="b4c-hp-2026.1", profile_version="press-scale-v1")
        v2 = RidgeRuleSpec(rule_version="b4c-hp-2026.2", profile_version="press-scale-v2", ridge_lambda=0.12)

        engine = DensifyGradientEngine(v1)
        engine.accumulate(combiner.reduce_records(recs), rule_version=v1.rule_version, profile_version=v1.profile_version)
        self.assertEqual(engine.pending_slices, 1)
        self.assertGreater(engine.pending_weight, 0.0)

        reset_evt = engine.switch_version(v2, reset_parameters=True)
        self.assertEqual(reset_evt.discarded_micro_batches, 1)
        self.assertGreater(reset_evt.discarded_weight, 0.0)
        self.assertEqual(engine.pending_slices, 0)
        self.assertEqual(engine.pending_weight, 0.0)
        self.assertEqual(engine.state.weights, (0.0, 0.0, 0.0, 0.0))

        noop_step = engine.apply_step()
        self.assertEqual(noop_step.billets_consumed, 0)

    def test_version_lock_rejects_mismatched_rule_or_profile_micro_batch(self) -> None:
        combiner = DieShardCombiner()
        recs = _records(4)
        spec = RidgeRuleSpec(rule_version="b4c-hp-2026.2", profile_version="press-scale-v2")
        engine = DensifyGradientEngine(spec)
        summary = combiner.reduce_records(recs)

        with self.assertRaises(VersionLockError):
            engine.accumulate(summary, rule_version="b4c-hp-2026.1", profile_version="press-scale-v2")
        with self.assertRaises(VersionLockError):
            engine.accumulate(summary, rule_version="b4c-hp-2026.2", profile_version="press-scale-v1")

    def test_gradient_norm_clipping_caps_extreme_step(self) -> None:
        clipped_w, clipped_b, raw_norm, applied_norm, clipped = clip_gradient_vector(
            (6.0, 8.0, 0.0, 0.0), 0.0, max_grad_norm=2.5
        )
        self.assertTrue(clipped)
        self.assertAlmostEqual(raw_norm, 10.0, places=9)
        self.assertAlmostEqual(applied_norm, 2.5, places=9)
        self.assertAlmostEqual(clipped_w[0], 1.5, places=9)
        self.assertAlmostEqual(clipped_w[1], 2.0, places=9)
        self.assertEqual(clipped_b, 0.0)

    def test_ridge_step_reduces_porosity_prediction_error(self) -> None:
        combiner = DieShardCombiner()
        recs = _records(16)
        spec = RidgeRuleSpec(ridge_lambda=0.02, learning_rate=0.25, max_grad_norm=1.5)
        engine = DensifyGradientEngine(spec)

        before_err = sum((r.scaled.closed_porosity_pct - engine.predict_porosity(r.scaled.features)) ** 2 for r in recs)
        for _ in range(5):
            engine.accumulate(combiner.reduce_records(recs), rule_version=spec.rule_version, profile_version=spec.profile_version)
            step = engine.apply_step()
            self.assertLessEqual(step.applied_grad_norm, spec.max_grad_norm + 1e-9)
        after_err = sum((r.scaled.closed_porosity_pct - engine.predict_porosity(r.scaled.features)) ** 2 for r in recs)
        self.assertLess(after_err, before_err * 0.25)

    def test_spec_validation_rejects_invalid_hyperparams(self) -> None:
        with self.assertRaises(ValueError):
            RidgeRuleSpec(ridge_lambda=-0.1).validate()
        with self.assertRaises(ValueError):
            RidgeRuleSpec(learning_rate=0.0).validate()
        with self.assertRaises(ValueError):
            RidgeRuleSpec(max_grad_norm=-1.0).validate()
        self.assertTrue(math.isfinite(DensifyGradientEngine().predict_porosity((0.1, 0.2, 0.3, 0.4))))


if __name__ == "__main__":
    unittest.main()
