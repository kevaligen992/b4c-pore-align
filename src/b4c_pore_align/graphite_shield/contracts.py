"""Contracts for physical safety gating, cracked-die quarantine, and nano-aid retention."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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
    nano_aid: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "billet_id": self.billet_id,
            "die_id": self.die_id,
            "action": self.action,
            "reason_code": self.reason_code,
            "original_weight": self.original_weight,
            "effective_weight": self.effective_weight,
            "closed_porosity_pct": self.closed_porosity_pct,
            "nano_aid": self.nano_aid,
        }


@dataclass(frozen=True)
class ShieldedBilletRecord:
    """Scaled billet augmented with post-shield weight and classification tag."""

    scaled: ScaledBilletFeature
    effective_weight: float
    quarantined: bool
    nano_preserved: bool
    reason_code: str = ""
    nano_candidate: bool = False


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
    nano_quarantined_count: int = 0
    nano_downweighted_count: int = 0


@dataclass(frozen=True)
class AdmissionEntry:
    """One canonical admission-roster verdict for a single billet.

    The ordering is the deterministic canonical key ordering, so the roster is
    a pure function of the complete input population and is invariant to how the
    input was split into micro-batches, reordered, restarted, or replayed.
    """

    canonical_key: tuple[str, str, str, int, str]
    billet_id: str
    furnace_id: str
    press_run_id: str
    die_id: str
    cavity_slot: int
    additive_grade: str
    nano_aid: bool
    action: str
    reason_code: str
    original_weight: float
    effective_weight: float
    rule_version: str
    profile_version: str

    @property
    def admitted(self) -> bool:
        return self.action != "quarantined" and self.effective_weight > 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_key": list(self.canonical_key),
            "billet_id": self.billet_id,
            "furnace_id": self.furnace_id,
            "press_run_id": self.press_run_id,
            "die_id": self.die_id,
            "cavity_slot": self.cavity_slot,
            "additive_grade": self.additive_grade,
            "nano_aid": self.nano_aid,
            "action": self.action,
            "reason_code": self.reason_code,
            "original_weight": self.original_weight,
            "effective_weight": self.effective_weight,
            "rule_version": self.rule_version,
            "profile_version": self.profile_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdmissionEntry":
        key = tuple(data["canonical_key"])
        return cls(
            canonical_key=(str(key[0]), str(key[1]), str(key[2]), int(key[3]), str(key[4])),
            billet_id=str(data["billet_id"]),
            furnace_id=str(data.get("furnace_id", "")),
            press_run_id=str(data.get("press_run_id", "")),
            die_id=str(data["die_id"]),
            cavity_slot=int(data.get("cavity_slot", 0)),
            additive_grade=str(data.get("additive_grade", "standard")),
            nano_aid=bool(data.get("nano_aid", False)),
            action=str(data["action"]),
            reason_code=str(data.get("reason_code", "")),
            original_weight=float(data["original_weight"]),
            effective_weight=float(data["effective_weight"]),
            rule_version=str(data.get("rule_version", "")),
            profile_version=str(data.get("profile_version", "")),
        )


@dataclass(frozen=True)
class AdmissionRosterReport:
    """Version-scoped, partition-invariant admission roster and reconciliation summary."""

    rule_version: str
    profile_version: str
    roster_digest: str
    entries: tuple[AdmissionEntry, ...]
    input_count: int
    admitted_count: int
    quarantined_count: int
    downweighted_count: int
    nano_preserved_count: int
    nano_quarantined_count: int
    nano_downweighted_count: int
    input_weight_sum: float
    admitted_weight_sum: float
    suppressed_weight_sum: float
    degraded_dies: tuple[str, ...]
    ledger_entries: tuple[QuarantineEntry, ...] = field(default_factory=tuple)
    scope: str = "full"

    @property
    def roster(self) -> tuple[AdmissionEntry, ...]:
        """The admitted roster (effective weight strictly positive), canonical order."""
        return tuple(entry for entry in self.entries if entry.admitted)

    @property
    def roster_ids(self) -> tuple[str, ...]:
        return tuple(entry.billet_id for entry in self.roster)

    def reconciliation(self, tolerance: float = 1e-9) -> dict[str, Any]:
        count_balanced = self.input_count == self.admitted_count + self.quarantined_count
        weight_delta = abs(
            (self.admitted_weight_sum + self.suppressed_weight_sum) - self.input_weight_sum
        )
        weight_balanced = weight_delta <= tolerance
        return {
            "active_input_count": self.input_count,
            "aligned_count": self.admitted_count,
            "quarantined_count": self.quarantined_count,
            "count_balanced": count_balanced,
            "active_input_weight": self.input_weight_sum,
            "aligned_weight": self.admitted_weight_sum,
            "suppressed_weight": self.suppressed_weight_sum,
            "weight_delta": weight_delta,
            "weight_balanced": weight_balanced,
            "all_passed": count_balanced and weight_balanced,
            "roster_digest": self.roster_digest,
            "degraded_dies": list(self.degraded_dies),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "profile_version": self.profile_version,
            "roster_digest": self.roster_digest,
            "scope": self.scope,
            "input_count": self.input_count,
            "admitted_count": self.admitted_count,
            "quarantined_count": self.quarantined_count,
            "downweighted_count": self.downweighted_count,
            "nano_preserved_count": self.nano_preserved_count,
            "nano_quarantined_count": self.nano_quarantined_count,
            "nano_downweighted_count": self.nano_downweighted_count,
            "input_weight_sum": self.input_weight_sum,
            "admitted_weight_sum": self.admitted_weight_sum,
            "suppressed_weight_sum": self.suppressed_weight_sum,
            "degraded_dies": list(self.degraded_dies),
            "roster": [entry.to_dict() for entry in self.roster],
            "entries": [entry.to_dict() for entry in self.entries],
            "ledger": [entry.to_dict() for entry in self.ledger_entries],
            "reconciliation": self.reconciliation(),
        }
