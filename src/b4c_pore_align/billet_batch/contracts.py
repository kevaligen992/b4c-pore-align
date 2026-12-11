"""Contracts for boron carbide hot-pressed billet batch ingestion and masking."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


@dataclass(frozen=True)
class SoakWindowPolicy:
    """Effective isothermal soak dwell bounds for hot-press sintering."""

    default_start_sec: float = 1200.0
    default_end_sec: float = 4800.0
    min_cavity_weight: float = 1e-9
    strict_rule_match: bool = True

    def validate(self) -> None:
        if not math.isfinite(self.default_start_sec) or not math.isfinite(self.default_end_sec):
            raise ValueError("Soak window bounds must be finite numbers")
        if self.default_start_sec > self.default_end_sec:
            raise ValueError("Soak window start must not exceed end")
        if self.min_cavity_weight <= 0.0:
            raise ValueError("Minimum cavity weight must be strictly positive")


@dataclass(frozen=True)
class BilletObservation:
    """Raw sintering press observation from a single graphite die cavity."""

    furnace_id: str
    press_run_id: str
    die_id: str
    cavity_slot: int
    billet_id: str
    soak_sec: float
    soak_start_sec: float
    soak_end_sec: float
    cavity_filled: bool
    is_padding: bool
    cavity_weight: float
    pressure_mpa: float | None
    temperature_c: float | None
    dwell_min: float | None
    bet_m2_g: float | None
    closed_porosity_pct: float
    additive_grade: str = "standard"
    rule_version: str = "b4c-hp-2026.1"
    profile_version: str = "press-scale-v1"
    auxiliary_sensors: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "furnace_id": self.furnace_id,
            "press_run_id": self.press_run_id,
            "die_id": self.die_id,
            "cavity_slot": self.cavity_slot,
            "billet_id": self.billet_id,
            "soak_sec": self.soak_sec,
            "soak_start_sec": self.soak_start_sec,
            "soak_end_sec": self.soak_end_sec,
            "cavity_filled": self.cavity_filled,
            "is_padding": self.is_padding,
            "cavity_weight": self.cavity_weight,
            "pressure_mpa": self.pressure_mpa,
            "temperature_c": self.temperature_c,
            "dwell_min": self.dwell_min,
            "bet_m2_g": self.bet_m2_g,
            "closed_porosity_pct": self.closed_porosity_pct,
            "additive_grade": self.additive_grade,
            "rule_version": self.rule_version,
            "profile_version": self.profile_version,
            "auxiliary_sensors": dict(self.auxiliary_sensors),
        }


@dataclass(frozen=True)
class MaskedBilletRecord:
    """Validated active billet entry tagged with deterministic canonical ordering."""

    canonical_key: tuple[str, str, str, int, str]
    observation: BilletObservation
    effective_weight: float
    in_soak_window: bool
    active: bool
    exclusion_reason: str = ""


@dataclass(frozen=True)
class MicroBatchSlice:
    """Deterministic micro-batch chunk containing strictly active billets."""

    slice_index: int
    total_slices: int
    records: tuple[MaskedBilletRecord, ...]
    active_weight_sum: float
    die_ids: tuple[str, ...]


@dataclass(frozen=True)
class BilletBatchReport:
    """Summary of raw ingestion, soak window trimming, and cavity mask statistics."""

    raw_count: int
    active_count: int
    padding_dropped: int
    empty_cavity_dropped: int
    outside_soak_dropped: int
    nonpositive_weight_dropped: int
    duplicate_key_dropped: int
    active_weight_sum: float
    active_records: tuple[MaskedBilletRecord, ...]
    dropped_reasons: dict[str, str]
