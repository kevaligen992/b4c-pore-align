"""Unit tests for billet_batch ingestion, soak-window cropping, and cavity masking."""

from __future__ import annotations

import unittest

from b4c_pore_align.billet_batch import (
    BilletBatchNormalizer,
    BilletObservation,
    SoakWindowPolicy,
    build_canonical_key,
    parse_observation_dict,
)


def _make_billet(
    billet_id: str,
    *,
    die_id: str = "DIE-G01",
    slot: int = 0,
    soak_sec: float = 2400.0,
    cavity_filled: bool = True,
    is_padding: bool = False,
    cavity_weight: float = 1.0,
    rule_version: str = "b4c-hp-2026.1",
) -> BilletObservation:
    return BilletObservation(
        furnace_id="HPF-01",
        press_run_id="RUN-2026-A",
        die_id=die_id,
        cavity_slot=slot,
        billet_id=billet_id,
        soak_sec=soak_sec,
        soak_start_sec=1200.0,
        soak_end_sec=4800.0,
        cavity_filled=cavity_filled,
        is_padding=is_padding,
        cavity_weight=cavity_weight,
        pressure_mpa=36.5,
        temperature_c=2160.0,
        dwell_min=65.0,
        bet_m2_g=9.8,
        closed_porosity_pct=1.75,
        rule_version=rule_version,
    )


class TestBilletBatch(unittest.TestCase):
    def test_padding_and_empty_cavities_do_not_change_active_stats(self) -> None:
        normalizer = BilletBatchNormalizer()
        clean = [_make_billet("B-01", slot=1, cavity_weight=1.25), _make_billet("B-02", slot=2, cavity_weight=1.5)]
        padded = clean + [
            _make_billet("PAD-01", slot=9, is_padding=True, cavity_weight=9.0),
            _make_billet("PAD-02", slot=10, is_padding=True, cavity_weight=4.0),
            _make_billet("EMP-01", slot=11, cavity_filled=False, cavity_weight=3.0),
        ]

        rep_clean = normalizer.normalize(clean)
        rep_padded = normalizer.normalize(padded)
        self.assertEqual(rep_clean.active_count, rep_padded.active_count)
        self.assertAlmostEqual(rep_clean.active_weight_sum, rep_padded.active_weight_sum, places=12)
        self.assertEqual(
            [r.canonical_key for r in rep_clean.active_records],
            [r.canonical_key for r in rep_padded.active_records],
        )
        self.assertEqual(rep_padded.padding_dropped, 2)
        self.assertEqual(rep_padded.empty_cavity_dropped, 1)

    def test_soak_window_crops_ramp_and_cooldown_frames(self) -> None:
        normalizer = BilletBatchNormalizer()
        obs = [
            _make_billet("RAMP-EARLY", slot=0, soak_sec=900.0),
            _make_billet("SOAK-START", slot=1, soak_sec=1200.0),
            _make_billet("SOAK-MID", slot=2, soak_sec=3000.0),
            _make_billet("SOAK-END", slot=3, soak_sec=4800.0),
            _make_billet("COOL-LATE", slot=4, soak_sec=5100.0),
        ]
        rep = normalizer.normalize(obs)
        self.assertEqual(rep.active_count, 3)
        self.assertEqual(rep.outside_soak_dropped, 2)
        self.assertEqual(
            [r.observation.billet_id for r in rep.active_records],
            ["SOAK-START", "SOAK-MID", "SOAK-END"],
        )

    def test_canonical_ordering_and_duplicate_key_deduplication(self) -> None:
        normalizer = BilletBatchNormalizer()
        obs = [
            _make_billet("B-03", die_id="DIE-G02", slot=1),
            _make_billet("B-01", die_id="DIE-G01", slot=2),
            _make_billet("B-01", die_id="DIE-G01", slot=2, soak_sec=2600.0),
            _make_billet("B-00", die_id="DIE-G01", slot=0),
        ]
        rep = normalizer.normalize(obs)
        self.assertEqual(rep.active_count, 3)
        self.assertEqual(rep.duplicate_key_dropped, 1)
        keys = [r.canonical_key for r in rep.active_records]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(build_canonical_key(obs[3]), keys[0])

    def test_micro_batch_partition_preserves_total_weight_and_order(self) -> None:
        normalizer = BilletBatchNormalizer()
        obs = [_make_billet(f"B-{i:02d}", die_id=f"DIE-G{(i % 3) + 1:02d}", slot=i) for i in range(9)]
        rep = normalizer.normalize(obs)
        slices = normalizer.partition_micro_batches(rep.active_records, micro_batch_size=4)
        self.assertEqual(len(slices), 3)
        self.assertEqual([len(s.records) for s in slices], [4, 4, 1])
        self.assertAlmostEqual(sum(s.active_weight_sum for s in slices), rep.active_weight_sum, places=12)

        with self.assertRaises(ValueError):
            normalizer.partition_micro_batches(rep.active_records, micro_batch_size=0)

    def test_rule_version_enforcement_and_nonpositive_weight_filtering(self) -> None:
        normalizer = BilletBatchNormalizer(SoakWindowPolicy(strict_rule_match=True))
        obs = [_make_billet("ZERO-W", cavity_weight=0.0), _make_billet("NEG-W", cavity_weight=-2.0)]
        rep = normalizer.normalize(obs, expected_rule_version="b4c-hp-2026.1")
        self.assertEqual(rep.active_count, 0)
        self.assertEqual(rep.nonpositive_weight_dropped, 2)

        bad_rule = [_make_billet("OLD-RULE", rule_version="b4c-hp-2025.9")]
        with self.assertRaises(ValueError):
            normalizer.normalize(bad_rule, expected_rule_version="b4c-hp-2026.1")

    def test_parse_observation_dict_and_group_by_die_shard(self) -> None:
        raw = {
            "furnace_id": "HPF-02",
            "press_run_id": "RUN-99",
            "die_id": "DIE-G07",
            "cavity_slot": 3,
            "billet_id": "B-901",
            "pressure_mpa": 38.0,
            "temperature_c": 2180.0,
            "dwell_min": 70.0,
            "bet_m2_g": 11.2,
            "closed_porosity_pct": 1.32,
        }
        obs = parse_observation_dict(raw)
        normalizer = BilletBatchNormalizer()
        rep = normalizer.normalize([obs, _make_billet("B-002", die_id="DIE-G01", slot=1)])
        grouped = normalizer.group_by_die_shard(rep.active_records)
        self.assertEqual(list(grouped.keys()), ["DIE-G01", "DIE-G07"])
        self.assertEqual(len(grouped["DIE-G07"]), 1)


if __name__ == "__main__":
    unittest.main()
