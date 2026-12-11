"""Cracked graphite die interception, physical bounds gating, and nano-aid long-tail retention."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

from ..press_rescale.contracts import ScaledBilletFeature
from .contracts import (
    PhysicalEnvelope,
    QuarantineEntry,
    ShieldedBilletRecord,
    ShieldLedgerReport,
)


def load_default_envelope(config_path: str | Path | None = None) -> PhysicalEnvelope:
    """Load sintering physical safety envelope from config JSON or built-in defaults."""
    if config_path is not None and Path(config_path).is_file():
        data = json.loads(Path(config_path).read_text(encoding="utf-8"))
        b, n = data.get("physical_bounds", {}), data.get("nano_aid_envelope", {})
        return PhysicalEnvelope(
            pressure_mpa_bounds=tuple(float(x) for x in b.get("pressure_mpa", (10.0, 85.0))),
            temperature_c_bounds=tuple(float(x) for x in b.get("temperature_c", (1550.0, 2450.0))),
            dwell_min_bounds=tuple(float(x) for x in b.get("dwell_min", (10.0, 240.0))),
            bet_m2_g_bounds=tuple(float(x) for x in b.get("bet_m2_g", (0.5, 45.0))),
            closed_porosity_bounds=tuple(float(x) for x in b.get("closed_porosity_pct", (0.0, 32.0))),
            nano_allowed_grades=tuple(str(g).lower() for g in n.get("allowed_grades", ("nano_carbon", "nano_tib2", "nano_sic"))),
            nano_bet_min_m2_g=float(n.get("bet_min_m2_g", 14.0)),
            nano_porosity_bounds=tuple(float(x) for x in n.get("porosity_pct_range", (0.02, 1.2))),
        )
    return PhysicalEnvelope()


def _in_bounds(value: float | None, bounds: tuple[float, float]) -> bool:
    return True if value is None else (math.isfinite(value) and bounds[0] <= value <= bounds[1])


def _median(sorted_vals: list[float]) -> float:
    mid = len(sorted_vals) // 2
    return sorted_vals[mid] if len(sorted_vals) % 2 == 1 else 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


class GraphiteDieShield:
    """Adjudicates physical safety, cracked-die shard health, and nano-aid billet preservation."""

    def __init__(self, envelope: PhysicalEnvelope | None = None) -> None:
        self._envelope = envelope or load_default_envelope()

    @property
    def envelope(self) -> PhysicalEnvelope:
        return self._envelope

    def _is_authentic_nano_tail(self, item: ScaledBilletFeature) -> bool:
        if item.additive_grade not in self._envelope.nano_allowed_grades or not math.isfinite(item.closed_porosity_pct):
            return False
        low_p, high_p = self._envelope.nano_porosity_bounds
        if not (low_p <= item.closed_porosity_pct <= high_p):
            return False
        bet_val = item.raw_values[3]
        if item.valid_mask[3] and bet_val is not None and math.isfinite(bet_val):
            return bet_val >= self._envelope.nano_bet_min_m2_g
        return True

    def _check_physical_breach(self, item: ScaledBilletFeature) -> str | None:
        if not math.isfinite(item.closed_porosity_pct):
            return "nonfinite_porosity"
        low_p, high_p = self._envelope.closed_porosity_bounds
        if not (low_p <= item.closed_porosity_pct <= high_p):
            return "porosity_out_of_physical_bounds"
        if sum(1 for flag in item.valid_mask if flag) < self._envelope.min_valid_channels:
            return "insufficient_valid_sensors"
        checks = (
            (0, self._envelope.pressure_mpa_bounds, "pressure_envelope_breach"),
            (1, self._envelope.temperature_c_bounds, "thermocouple_out_of_bounds"),
            (2, self._envelope.dwell_min_bounds, "dwell_duration_breach"),
            (3, self._envelope.bet_m2_g_bounds, "powder_bet_out_of_bounds"),
        )
        for idx, bounds, code in checks:
            if item.valid_mask[idx] and not _in_bounds(item.raw_values[idx], bounds):
                return code
        return None

    def _detect_standard_outlier(self, item: ScaledBilletFeature, med: float | None, mad: float | None) -> bool:
        low_s, high_s = self._envelope.standard_porosity_soft_bounds
        if item.closed_porosity_pct < low_s or item.closed_porosity_pct > high_s:
            return True
        if med is not None and mad is not None and mad > 1e-9:
            return abs(item.closed_porosity_pct - med) / (1.4826 * mad) > 5.0
        return False

    def screen_batch(self, items: Iterable[ScaledBilletFeature]) -> ShieldLedgerReport:
        """Apply physical bounds, preserve authentic nano-aid tail, and downweight cracked dies."""
        ordered = sorted(items, key=lambda x: x.canonical_key)
        input_w = math.fsum(item.effective_weight for item in ordered)
        die_totals: dict[str, int] = {}
        die_breaches: dict[str, int] = {}
        hard_breaches: dict[str, str] = {}
        nano_flags: dict[str, bool] = {}
        std_poros: list[float] = []

        for item in ordered:
            die_totals[item.die_id] = die_totals.get(item.die_id, 0) + 1
            breach = self._check_physical_breach(item)
            if breach is not None:
                hard_breaches[item.billet_id] = breach
                die_breaches[item.die_id] = die_breaches.get(item.die_id, 0) + 1
                nano_flags[item.billet_id] = False
                continue
            is_nano = self._is_authentic_nano_tail(item)
            nano_flags[item.billet_id] = is_nano
            if not is_nano:
                std_poros.append(item.closed_porosity_pct)

        med, mad = (None, None)
        if len(std_poros) >= 4:
            sp = sorted(std_poros)
            med = _median(sp)
            mad = _median(sorted(abs(p - med) for p in sp))

        die_status: dict[str, str] = {}
        degraded_dies: list[str] = []
        for die_id, total_cnt in sorted(die_totals.items()):
            ratio = die_breaches.get(die_id, 0) / max(1, total_cnt)
            if ratio >= self._envelope.severe_cracked_die_ratio and total_cnt >= 2:
                die_status[die_id] = "severe_cracked"
                degraded_dies.append(die_id)
            elif ratio > self._envelope.max_cracked_die_ratio and total_cnt >= 2:
                die_status[die_id] = "cracked_degraded"
                degraded_dies.append(die_id)
            else:
                die_status[die_id] = "healthy"

        accepted: list[ShieldedBilletRecord] = []
        ledger: list[QuarantineEntry] = []
        q_cnt = dw_cnt = nano_cnt = 0

        for item in ordered:
            orig_w = item.effective_weight
            if item.billet_id in hard_breaches:
                q_cnt += 1
                ledger.append(QuarantineEntry(item.billet_id, item.die_id, "quarantined", hard_breaches[item.billet_id], orig_w, 0.0, item.closed_porosity_pct))
                continue
            if nano_flags.get(item.billet_id, False):
                nano_cnt += 1
                accepted.append(ShieldedBilletRecord(item, orig_w, False, True, "nano_aid_tail_preserved"))
                ledger.append(QuarantineEntry(item.billet_id, item.die_id, "preserved_nano", "nano_aid_tail_preserved", orig_w, orig_w, item.closed_porosity_pct))
                continue
            d_state = die_status.get(item.die_id, "healthy")
            if d_state == "severe_cracked":
                q_cnt += 1
                ledger.append(QuarantineEntry(item.billet_id, item.die_id, "quarantined", "severe_cracked_die_shard", orig_w, 0.0, item.closed_porosity_pct))
            elif d_state == "cracked_degraded" or self._detect_standard_outlier(item, med, mad):
                code = "cracked_die_shard_downweighted" if d_state == "cracked_degraded" else "standard_porosity_soft_outlier"
                new_w = orig_w * self._envelope.cracked_die_downweight
                dw_cnt += 1
                accepted.append(ShieldedBilletRecord(item, new_w, False, False, code))
                ledger.append(QuarantineEntry(item.billet_id, item.die_id, "downweighted", code, orig_w, new_w, item.closed_porosity_pct))
            else:
                accepted.append(ShieldedBilletRecord(item, orig_w, False, False))

        acc_w = math.fsum(rec.effective_weight for rec in accepted)
        return ShieldLedgerReport(
            len(ordered), len(accepted), q_cnt, dw_cnt, nano_cnt,
            input_w, acc_w, max(0.0, input_w - acc_w),
            tuple(degraded_dies), tuple(accepted), tuple(ledger),
        )
