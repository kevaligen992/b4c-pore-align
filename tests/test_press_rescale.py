"""Unit tests for press_rescale versioned scaling, sentinels, and extreme scales."""

from __future__ import annotations

import math
import unittest

from b4c_pore_align.billet_batch import BilletBatchNormalizer, BilletObservation
from b4c_pore_align.press_rescale import (
    ChannelSpec,
    PressFeatureRescaler,
    ProfileVersionMismatchError,
    RescaleProfile,
    fit_rescale_profile,
    load_default_profile,
)


def _obs(
    billet_id: str,
    *,
    pressure: float | None = 36.0,
    temp: float | None = 2150.0,
    dwell: float | None = 60.0,
    bet: float | None = 9.5,
    profile_version: str = "press-scale-v1",
) -> BilletObservation:
    return BilletObservation(
        furnace_id="HPF-01",
        press_run_id="RUN-10",
        die_id="DIE-G01",
        cavity_slot=0,
        billet_id=billet_id,
        soak_sec=2000.0,
        soak_start_sec=1200.0,
        soak_end_sec=4800.0,
        cavity_filled=True,
        is_padding=False,
        cavity_weight=1.0,
        pressure_mpa=pressure,
        temperature_c=temp,
        dwell_min=dwell,
        bet_m2_g=bet,
        closed_porosity_pct=1.8,
        profile_version=profile_version,
    )


class TestPressRescale(unittest.TestCase):
    def test_sentinel_and_missing_values_isolated_without_polluting_features(self) -> None:
        normalizer = BilletBatchNormalizer()
        rep = normalizer.normalize(
            [
                _obs("B-SENT", pressure=-999.0, temp=float("nan"), dwell=None, bet=14.0),
                _obs("B-CLEAN", pressure=44.0, temp=2240.0, dwell=80.0, bet=14.0),
            ]
        )
        rescaler = PressFeatureRescaler(load_default_profile())
        summary = rescaler.rescale_batch(rep.active_records)

        by_id = {r.billet_id: r for r in summary.records}
        sent = by_id["B-SENT"]
        self.assertEqual(sent.valid_mask, (False, False, False, True))
        self.assertEqual(sent.features[:3], (0.0, 0.0, 0.0))
        self.assertAlmostEqual(sent.features[3], 1.0, places=9)
        self.assertEqual(summary.sentinel_isolated_count, 3)

    def test_extreme_high_and_tiny_scales_remain_finite_and_square_safe(self) -> None:
        normalizer = BilletBatchNormalizer()
        rep = normalizer.normalize(
            [
                _obs("B-HUGE", pressure=1e120, temp=-1e120, dwell=1e-120, bet=-1e-120),
            ]
        )
        rescaler = PressFeatureRescaler(load_default_profile())
        summary = rescaler.rescale_batch(rep.active_records)
        rec = summary.records[0]

        for val in rec.features:
            self.assertTrue(math.isfinite(val))
            self.assertTrue(math.isfinite(val * val))
            self.assertNotEqual(val, 0.0)
        self.assertGreater(rec.features[0], 0.0)
        self.assertLess(rec.features[1], 0.0)
        self.assertGreater(rec.features[2], 0.0)
        self.assertLess(rec.features[3], 0.0)
        self.assertEqual(summary.extreme_compressed_count, 2)
        self.assertEqual(summary.tiny_stabilized_count, 2)

    def test_zero_variance_channel_avoids_zero_division(self) -> None:
        normalizer = BilletBatchNormalizer()
        rep = normalizer.normalize(
            [
                _obs("B-1", pressure=36.0, temp=2150.0, dwell=60.0, bet=9.5),
                _obs("B-2", pressure=36.0, temp=2200.0, dwell=60.0, bet=11.0),
            ]
        )
        fitted = fit_rescale_profile(rep.active_records, profile_version="press-scale-v1")
        self.assertEqual(fitted.channels["pressure_mpa"].scale, 0.0)
        self.assertEqual(fitted.channels["dwell_min"].scale, 0.0)

        rescaler = PressFeatureRescaler(fitted)
        summary = rescaler.rescale_batch(rep.active_records)
        for item in summary.records:
            self.assertEqual(item.features[0], 0.0)
            self.assertEqual(item.features[2], 0.0)
            self.assertTrue(all(math.isfinite(x) for x in item.features))
        self.assertEqual(summary.zero_variance_fallback_count, 4)

    def test_fit_rescale_profile_ignores_sentinels_and_extremes(self) -> None:
        normalizer = BilletBatchNormalizer()
        rep = normalizer.normalize(
            [
                _obs("B-1", pressure=30.0, temp=2100.0, dwell=50.0, bet=8.0),
                _obs("B-2", pressure=40.0, temp=2200.0, dwell=70.0, bet=12.0),
                _obs("B-BAD", pressure=-9999.0, temp=1e120, dwell=float("inf"), bet=1e-120),
            ]
        )
        profile = fit_rescale_profile(rep.active_records, profile_version="press-scale-v1")
        self.assertAlmostEqual(profile.channels["pressure_mpa"].center, 35.0, places=9)
        self.assertAlmostEqual(profile.channels["pressure_mpa"].scale, 5.0, places=9)
        self.assertAlmostEqual(profile.channels["temperature_c"].center, 2150.0, places=9)

    def test_profile_version_mismatch_raises_when_strict(self) -> None:
        normalizer = BilletBatchNormalizer()
        rep = normalizer.normalize([_obs("B-OLD", profile_version="press-scale-v0")])
        rescaler = PressFeatureRescaler(load_default_profile(), strict_version=True)
        with self.assertRaises(ProfileVersionMismatchError):
            rescaler.rescale_batch(rep.active_records)

    def test_affine_channel_clipping_bounds_large_regular_readings(self) -> None:
        profile = RescaleProfile(
            profile_version="press-scale-v1",
            channels={
                "pressure_mpa": ChannelSpec("pressure_mpa", center=36.0, scale=2.0, clip_bound=10.0),
                "temperature_c": ChannelSpec("temperature_c", center=2150.0, scale=10.0, clip_bound=10.0),
                "dwell_min": ChannelSpec("dwell_min", center=60.0, scale=5.0, clip_bound=10.0),
                "bet_m2_g": ChannelSpec("bet_m2_g", center=9.0, scale=1.0, clip_bound=10.0),
            },
        )
        normalizer = BilletBatchNormalizer()
        rep = normalizer.normalize([_obs("B-CLIP", pressure=200.0, temp=1500.0)])
        rescaler = PressFeatureRescaler(profile)
        out = rescaler.rescale_batch(rep.active_records).records[0]
        self.assertEqual(out.features[0], 10.0)
        self.assertEqual(out.features[1], -10.0)


if __name__ == "__main__":
    unittest.main()
