"""Contracts for physical safety gating, cracked-die quarantine, and nano-aid retention."""

from __future__ import annotations

from dataclasses import dataclass

from ..press_rescale.contracts import ScaledBilletFeature


@dataclass(frozen=True)
class PhysicalEnvelope:
    """Thermal, pressure, powder surface area, and closed-pore safety boundaries."""

    pressure_mpa_bounds: tuple[float, float] = (10.0, 85.0)
    temperature_c_bounds: tuple[float, float] = (1550.0, 2450.0)
    dwell_min_bounds: tuple[float, float] = (10.0, 240.0)
    bet_m2_g_bounds: tuple[float, float] = (0.5, 45.0)
    closed_porosity_bounds: tuple[float, float] = (0.0, 32.0)
    nano_allowed_grades: tuple[str, ...] = ("nano_carbon", "nano_tib2", "nano_sic")
    nano_bet_min_m2_g: float = 14.0
    nano_porosity_bounds: tuple[float, float] = (0.02, 1.2)
    standard_porosity_soft_bounds: tuple[float, float] = (0.4, 14.0)
    min_valid_channels: int = 2
    max_cracked_die_ratio: float = 0.25
    severe_cracked_die_ratio: float = 0.50
    cracked_die_downweight: float = 0.25


@dataclass(frozen=True)
class QuarantineEntry:
    """Auditable ledger record for quarantined, downweighted, or nano-preserved billets."""

    billet_id: str
    die_id: str
    action: str
    reason_code: str
    original_weight: float
    effective_weight: float
    closed_porosity_pct: float


@dataclass(frozen=True)
class ShieldedBilletRecord:
    """Scaled billet augmented with post-shield weight and classification tag."""

    scaled: ScaledBilletFeature
    effective_weight: float
    quarantined: bool
    nano_preserved: bool
    reason_code: str = ""


@dataclass(frozen=True)
class ShieldLedgerReport:
    """Complete shielding outcome separating accepted billets and outlier ledger."""

    input_count: int
    accepted_count: int
    quarantined_count: int
    downweighted_count: int
    nano_preserved_count: int
    input_weight_sum: float
    accepted_weight_sum: float
    suppressed_weight_sum: float
    degraded_dies: tuple[str, ...]
    accepted_records: tuple[ShieldedBilletRecord, ...]
    ledger_entries: tuple[QuarantineEntry, ...]
