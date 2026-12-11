"""Unit tests for graphite_shield cracked-die gating and nano-aid long-tail retention."""

from __future__ import annotations

import unittest

from b4c_pore_align.billet_batch import BilletBatchNormalizer, BilletObservation
from b4c_pore_align.graphite_shield import GraphiteDieShield, PhysicalEnvelope
from b4c_pore_align.press_rescale import PressFeatureRescaler, load_default_profile


def _make_scaled(obs_list: list[BilletObservation]):
    norm = BilletBatchNormalizer().normalize(obs_list)
    return PressFeatureRescaler(load_default_profile()).rescale_batch(norm.active_records).records


def _obs(
    billet_id: str,
    *,
    die_id: str = "DIE-G01",
    slot: int = 0,
    pressure: float | None = 36.0,
    temp: float | None = 2150.0,
    dwell: float | None = 60.0,
    bet: float | None = 9.5,
    porosity: float = 1.9,
    additive_grade: str = "standard",
    weight: float = 1.0,
) -> BilletObservation:
    return BilletObservation(
        furnace_id="HPF-01",
        press_run_id="RUN-SHIELD",
        die_id=die_id,
        cavity_slot=slot,
        billet_id=billet_id,
        soak_sec=2200.0,
        soak_start_sec=1200.0,
        soak_end_sec=4800.0,
        cavity_filled=True,
        is_padding=False,
        cavity_weight=weight,
        pressure_mpa=pressure,
        temperature_c=temp,
        dwell_min=dwell,
        bet_m2_g=bet,
        closed_porosity_pct=porosity,
        additive_grade=additive_grade,
    )


class TestGraphiteShield(unittest.TestCase):
    def test_thermocouple_and_pressure_physical_breaches_are_quarantined(self) -> None:
        scaled = _make_scaled(
            [
                _obs("OK-1", slot=0, porosity=2.0),
                _obs("BAD-TC", slot=1, temp=2850.0, porosity=2.1),
                _obs("BAD-PR", slot=2, pressure=2.0, porosity=2.2),
                _obs("BAD-PORO", slot=3, porosity=-0.5),
            ]
        )
        report = GraphiteDieShield().screen_batch(scaled)
        self.assertEqual(report.quarantined_count, 4)
        self.assertIn("DIE-G01", report.degraded_dies)
        reasons = {entry.billet_id: entry.reason_code for entry in report.ledger_entries}
        self.assertEqual(reasons["BAD-TC"], "thermocouple_out_of_bounds")
        self.assertEqual(reasons["BAD-PR"], "pressure_envelope_breach")
        self.assertEqual(reasons["BAD-PORO"], "porosity_out_of_physical_bounds")

    def test_nano_aid_high_density_long_tail_is_preserved_at_full_weight(self) -> None:
        obs = [_obs(f"STD-{i}", die_id="DIE-G01", slot=i, porosity=2.2 + 0.05 * i, bet=8.5) for i in range(6)]
        obs.append(
            _obs(
                "NANO-ULTRA",
                die_id="DIE-G02",
                slot=0,
                porosity=0.11,
                bet=24.5,
                additive_grade="nano_tib2",
                weight=1.5,
            )
        )
        report = GraphiteDieShield().screen_batch(_make_scaled(obs))
        self.assertEqual(report.nano_preserved_count, 1)
        by_id = {r.scaled.billet_id: r for r in report.accepted_records}
        self.assertIn("NANO-ULTRA", by_id)
        self.assertTrue(by_id["NANO-ULTRA"].nano_preserved)
        self.assertAlmostEqual(by_id["NANO-ULTRA"].effective_weight, 1.5, places=12)

    def test_cracked_die_downweights_sibling_billets_on_degraded_shard(self) -> None:
        obs = [
            _obs("D2-BAD", die_id="DIE-G02", slot=0, temp=2900.0, porosity=2.0),
            _obs("D2-SIB1", die_id="DIE-G02", slot=1, porosity=2.1, weight=2.0),
            _obs("D2-SIB2", die_id="DIE-G02", slot=2, porosity=2.0, weight=2.0),
            _obs("D1-GOOD", die_id="DIE-G01", slot=0, porosity=2.0, weight=2.0),
        ]
        env = PhysicalEnvelope(max_cracked_die_ratio=0.25, severe_cracked_die_ratio=0.60, cracked_die_downweight=0.25)
        report = GraphiteDieShield(env).screen_batch(_make_scaled(obs))
        self.assertIn("DIE-G02", report.degraded_dies)
        self.assertEqual(report.quarantined_count, 1)
        self.assertEqual(report.downweighted_count, 2)
        weights = {r.scaled.billet_id: r.effective_weight for r in report.accepted_records}
        self.assertAlmostEqual(weights["D2-SIB1"], 0.5, places=12)
        self.assertAlmostEqual(weights["D1-GOOD"], 2.0, places=12)

    def test_insufficient_valid_sensors_triggers_quarantine(self) -> None:
        scaled = _make_scaled(
            [
                _obs("LOST-SENS", die_id="DIE-G03", slot=0, pressure=-999.0, temp=None, dwell=-9999.0, bet=9.5),
                _obs("GOOD-SENS", die_id="DIE-G04", slot=0),
            ]
        )
        report = GraphiteDieShield().screen_batch(scaled)
        self.assertEqual(report.quarantined_count, 1)
        self.assertEqual(report.accepted_count, 1)
        self.assertEqual(report.ledger_entries[0].reason_code, "insufficient_valid_sensors")

    def test_weight_conservation_holds_across_mixed_actions(self) -> None:
        obs = [
            _obs("S1", die_id="DIE-G01", slot=0, porosity=2.0, weight=1.5),
            _obs("S2", die_id="DIE-G01", slot=1, porosity=2.1, weight=1.25),
            _obs("S3", die_id="DIE-G02", slot=0, porosity=0.14, bet=22.0, additive_grade="nano_carbon", weight=1.75),
            _obs("S4", die_id="DIE-G03", slot=0, temp=3100.0, porosity=2.5, weight=2.0),
        ]
        report = GraphiteDieShield().screen_batch(_make_scaled(obs))
        self.assertEqual(report.input_count, report.accepted_count + report.quarantined_count)
        self.assertAlmostEqual(
            report.accepted_weight_sum + report.suppressed_weight_sum,
            report.input_weight_sum,
            places=12,
        )

    def test_standard_soft_outlier_is_downweighted_without_touching_nano_grade(self) -> None:
        obs = [_obs(f"B-{i}", die_id="DIE-G01", slot=i, porosity=2.0 + 0.02 * i) for i in range(6)]
        obs.append(_obs("STD-SPIKE", die_id="DIE-G01", slot=7, porosity=19.5, weight=2.0))
        obs.append(_obs("NANO-OK", die_id="DIE-G01", slot=8, porosity=0.15, bet=20.0, additive_grade="nano_sic", weight=2.0))
        report = GraphiteDieShield().screen_batch(_make_scaled(obs))
        weights = {r.scaled.billet_id: r.effective_weight for r in report.accepted_records}
        self.assertAlmostEqual(weights["STD-SPIKE"], 0.5, places=12)
        self.assertAlmostEqual(weights["NANO-OK"], 2.0, places=12)


if __name__ == "__main__":
    unittest.main()
