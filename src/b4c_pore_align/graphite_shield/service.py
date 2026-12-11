"""Cracked graphite die interception, physical bounds gating, and nano-aid long-tail retention.

The shielding decision is a pure function of the *complete* canonical input
population: die health is adjudicated from the total breach ratio of every
billet reported for that die.  ``screen_batch`` therefore stays a single-shot
screen of the records handed to it, while :class:`AdmissionRosterBuilder` and
the module-level ``build_admission_roster*`` entry points accumulate arbitrarily
cut micro-batches and adjudicate once globally, guaranteeing that the admission
roster, per-entry effective weights, counts, and isolation reasons do not move
with the micro-batch segmentation, arrival order, repeated execution, or
restart readback.

Policy precedence (highest first):

1. single-billet physical envelope breach -> individual quarantine;
2. severe cracked die (breach ratio >= ``severe_cracked_die_ratio``) -> the whole
   remaining shard is isolated *with the mold damage*, including authentic nano
   aid long-tail billets;
3. cracked/degraded die (ratio > ``max_cracked_die_ratio``) -> shard-level
   downweight (including nano candidates);
4. authentic nano-aid long tail on a healthy die -> full-weight preservation,
   exempt from the ordinary statistical-soft-outlier penalty;
5. standard porosity soft outlier -> downweight;
6. ordinary accepted billet.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, ROUND_HALF_EVEN
from itertools import chain
from pathlib import Path
from typing import Iterable, Sequence

from ..press_rescale.contracts import ScaledBilletFeature
from .contracts import (
    AdmissionEntry,
    AdmissionRosterReport,
    PhysicalEnvelope,
    QuarantineEntry,
    ShieldedBilletRecord,
    ShieldLedgerReport,
)

_WEIGHT_QUANT = Decimal(10**12)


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


def _weight_fixed_key(value: float) -> int:
    """Stable fixed-point key (10^-12) so digest/signature is cross-run exact."""
    if not math.isfinite(value):
        raise ValueError(f"Cannot fingerprint non-finite weight: {value!r}")
    return int(
        (Decimal(repr(float(value))) * _WEIGHT_QUANT).to_integral_value(rounding=ROUND_HALF_EVEN)
    )


def compute_roster_digest(entries: Sequence[AdmissionEntry]) -> str:
    """Canonical SHA-256 fingerprint of a roster's ordered verdicts and weights."""
    rows = [
        [
            list(entry.canonical_key),
            entry.action,
            entry.reason_code,
            entry.additive_grade,
            int(entry.nano_aid),
            entry.rule_version,
            entry.profile_version,
            _weight_fixed_key(entry.original_weight),
            _weight_fixed_key(entry.effective_weight),
        ]
        for entry in entries
    ]
    rows.sort(key=lambda row: row[0])
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class GraphiteDieShield:
    """Adjudicates physical safety, cracked-die shard health, and nano-aid billet preservation."""

    def __init__(self, envelope: PhysicalEnvelope | None = None) -> None:
        self._envelope = envelope or load_default_envelope()

    @property
    def envelope(self) -> PhysicalEnvelope:
        return self._envelope

    def is_authentic_nano_tail(self, item: ScaledBilletFeature) -> bool:
        """True when a scaled billet matches the protected nano-aid long-tail envelope."""
        if item.additive_grade not in self._envelope.nano_allowed_grades or not math.isfinite(item.closed_porosity_pct):
            return False
        low_p, high_p = self._envelope.nano_porosity_bounds
        if not (low_p <= item.closed_porosity_pct <= high_p):
            return False
        bet_val = item.raw_values[3]
        if item.valid_mask[3] and bet_val is not None and math.isfinite(bet_val):
            return bet_val >= self._envelope.nano_bet_min_m2_g
        return True

    # Backwards-compatible private alias.
    _is_authentic_nano_tail = is_authentic_nano_tail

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

    def adjudicate_die_status(self, ordered: Sequence[ScaledBilletFeature]) -> dict[str, str]:
        """Return the deterministic health verdict for every die present in the population."""
        die_totals: dict[str, int] = {}
        die_breaches: dict[str, int] = {}
        for item in ordered:
            die_totals[item.die_id] = die_totals.get(item.die_id, 0) + 1
            if self._check_physical_breach(item) is not None:
                die_breaches[item.die_id] = die_breaches.get(item.die_id, 0) + 1
        status: dict[str, str] = {}
        for die_id in sorted(die_totals):
            total_cnt = die_totals[die_id]
            ratio = die_breaches.get(die_id, 0) / max(1, total_cnt)
            if ratio >= self._envelope.severe_cracked_die_ratio and total_cnt >= 2:
                status[die_id] = "severe_cracked"
            elif ratio > self._envelope.max_cracked_die_ratio and total_cnt >= 2:
                status[die_id] = "cracked_degraded"
            else:
                status[die_id] = "healthy"
        return status

    def screen_batch(self, items: Iterable[ScaledBilletFeature]) -> ShieldLedgerReport:
        """Apply physical bounds, preserve authentic nano-aid tail, and gate cracked dies.

        Die health is computed over exactly the records supplied to this call;
        callers that receive a logical input as several micro-batches must feed
        the union through :func:`build_admission_roster_from_micro_batches` so
        the die verdict is global rather than slice-dependent.
        """
        ordered = sorted(items, key=lambda x: x.canonical_key)
        input_w = math.fsum(item.effective_weight for item in ordered)
        hard_breaches: dict[str, str] = {}
        nano_candidates: dict[str, bool] = {}
        std_poros: list[float] = []

        for item in ordered:
            breach = self._check_physical_breach(item)
            is_nano = self.is_authentic_nano_tail(item)
            nano_candidates[item.billet_id] = is_nano
            if breach is not None:
                hard_breaches[item.billet_id] = breach
                continue
            if not is_nano:
                std_poros.append(item.closed_porosity_pct)

        med, mad = (None, None)
        if len(std_poros) >= 4:
            sp = sorted(std_poros)
            med = _median(sp)
            mad = _median(sorted(abs(p - med) for p in sp))

        die_status = self.adjudicate_die_status(ordered)
        degraded_dies = tuple(
            die_id for die_id in sorted(die_status)
            if die_status[die_id] in ("severe_cracked", "cracked_degraded")
        )

        accepted: list[ShieldedBilletRecord] = []
        ledger: list[QuarantineEntry] = []
        q_cnt = dw_cnt = nano_cnt = nano_q_cnt = nano_dw_cnt = 0

        for item in ordered:
            orig_w = item.effective_weight
            is_nano = nano_candidates.get(item.billet_id, False)
            if item.billet_id in hard_breaches:
                q_cnt += 1
                ledger.append(QuarantineEntry(
                    item.billet_id, item.die_id, "quarantined", hard_breaches[item.billet_id],
                    orig_w, 0.0, item.closed_porosity_pct, nano_aid=is_nano,
                ))
                continue

            d_state = die_status.get(item.die_id, "healthy")
            if d_state == "severe_cracked":
                # Mold damage is the isolation basis for the whole shard: the
                # nano long-tail inside a heavy-crack die is quarantined with
                # the die rather than admitted on its nano grade alone.
                q_cnt += 1
                if is_nano:
                    nano_q_cnt += 1
                ledger.append(QuarantineEntry(
                    item.billet_id, item.die_id, "quarantined", "severe_cracked_die_shard",
                    orig_w, 0.0, item.closed_porosity_pct, nano_aid=is_nano,
                ))
                continue

            if d_state == "cracked_degraded":
                code = "cracked_die_shard_downweighted"
                new_w = orig_w * self._envelope.cracked_die_downweight
                dw_cnt += 1
                if is_nano:
                    nano_dw_cnt += 1
                accepted.append(ShieldedBilletRecord(
                    item, new_w, False, False, code, nano_candidate=is_nano,
                ))
                ledger.append(QuarantineEntry(
                    item.billet_id, item.die_id, "downweighted", code,
                    orig_w, new_w, item.closed_porosity_pct, nano_aid=is_nano,
                ))
                continue

            if is_nano:
                # Healthy die: the authentic nano-aid dense long tail keeps
                # full weight and bypasses the ordinary statistical penalty.
                nano_cnt += 1
                accepted.append(ShieldedBilletRecord(
                    item, orig_w, False, True, "nano_aid_tail_preserved", nano_candidate=True,
                ))
                ledger.append(QuarantineEntry(
                    item.billet_id, item.die_id, "preserved_nano", "nano_aid_tail_preserved",
                    orig_w, orig_w, item.closed_porosity_pct, nano_aid=True,
                ))
                continue

            if self._detect_standard_outlier(item, med, mad):
                code = "standard_porosity_soft_outlier"
                new_w = orig_w * self._envelope.cracked_die_downweight
                dw_cnt += 1
                accepted.append(ShieldedBilletRecord(item, new_w, False, False, code))
                ledger.append(QuarantineEntry(
                    item.billet_id, item.die_id, "downweighted", code,
                    orig_w, new_w, item.closed_porosity_pct,
                ))
                continue

            accepted.append(ShieldedBilletRecord(item, orig_w, False, False))

        acc_w = math.fsum(rec.effective_weight for rec in accepted)
        return ShieldLedgerReport(
            len(ordered), len(accepted), q_cnt, dw_cnt, nano_cnt,
            input_w, acc_w, max(0.0, input_w - acc_w),
            degraded_dies, tuple(accepted), tuple(ledger),
            nano_quarantined_count=nano_q_cnt, nano_downweighted_count=nano_dw_cnt,
        )


def admission_roster_from_screen(
    shield: GraphiteDieShield,
    items: Sequence[ScaledBilletFeature],
    report: ShieldLedgerReport,
    *,
    rule_version: str | None = None,
    profile_version: str | None = None,
    scope: str = "full",
) -> AdmissionRosterReport:
    """Assemble the canonical version-scoped roster from an existing screen report."""
    ordered = sorted(items, key=lambda x: x.canonical_key)
    rv = rule_version or next((item.rule_version for item in ordered if item.rule_version), "")
    pv = profile_version or next((item.profile_version for item in ordered if item.profile_version), "")
    accepted_by_id = {rec.scaled.billet_id: rec for rec in report.accepted_records}
    quarantined_by_id = {
        entry.billet_id: entry for entry in report.ledger_entries if entry.action == "quarantined"
    }

    entries: list[AdmissionEntry] = []
    for item in ordered:
        bid = item.billet_id
        nano_candidate = shield.is_authentic_nano_tail(item)
        common = dict(
            canonical_key=item.canonical_key,
            billet_id=bid,
            furnace_id=item.canonical_key[0],
            press_run_id=item.canonical_key[1],
            die_id=item.die_id,
            cavity_slot=int(item.canonical_key[3]),
            additive_grade=item.additive_grade,
            nano_aid=bool(nano_candidate),
            original_weight=float(item.effective_weight),
            rule_version=rv or item.rule_version,
            profile_version=pv or item.profile_version,
        )
        rec = accepted_by_id.get(bid)
        if rec is not None:
            if rec.nano_preserved:
                action = "preserved_nano"
                reason = rec.reason_code or "nano_aid_tail_preserved"
            elif rec.reason_code:
                action = "downweighted"
                reason = rec.reason_code
            else:
                action = "admitted"
                reason = ""
            entries.append(AdmissionEntry(
                **common, action=action, reason_code=reason,
                effective_weight=float(rec.effective_weight),
            ))
            continue
        qentry = quarantined_by_id.get(bid)
        if qentry is not None:
            entries.append(AdmissionEntry(
                **common, action="quarantined", reason_code=qentry.reason_code,
                effective_weight=0.0,
            ))
            continue
        # Defensive fallback: a verdict missing from both streams is an
        # implementation error; keep the billet visible at its original weight.
        entries.append(AdmissionEntry(
            **common, action="admitted", reason_code="",
            effective_weight=float(item.effective_weight),
        ))

    digest = compute_roster_digest(entries)
    admitted = [entry for entry in entries if entry.admitted]
    quarantined = [entry for entry in entries if entry.action == "quarantined"]
    downweighted = [entry for entry in entries if entry.action == "downweighted"]
    preserved = [entry for entry in entries if entry.action == "preserved_nano"]
    input_w = math.fsum(entry.original_weight for entry in entries)
    admitted_w = math.fsum(entry.effective_weight for entry in admitted)
    suppressed_w = math.fsum(entry.original_weight - entry.effective_weight for entry in entries)
    return AdmissionRosterReport(
        rule_version=rv or "",
        profile_version=pv or "",
        roster_digest=digest,
        entries=tuple(entries),
        input_count=len(entries),
        admitted_count=len(admitted),
        quarantined_count=len(quarantined),
        downweighted_count=len(downweighted),
        nano_preserved_count=len(preserved),
        nano_quarantined_count=sum(1 for entry in quarantined if entry.nano_aid),
        nano_downweighted_count=sum(1 for entry in downweighted if entry.nano_aid),
        input_weight_sum=input_w,
        admitted_weight_sum=admitted_w,
        suppressed_weight_sum=suppressed_w,
        degraded_dies=report.degraded_dies,
        ledger_entries=report.ledger_entries,
        scope=scope,
    )


def build_admission_roster(
    items: Iterable[ScaledBilletFeature],
    *,
    shield: GraphiteDieShield | None = None,
    envelope: PhysicalEnvelope | None = None,
    rule_version: str | None = None,
    profile_version: str | None = None,
    scope: str = "full",
) -> AdmissionRosterReport:
    """Screen the complete input once and return the canonical admission roster."""
    active_shield = shield if shield is not None else GraphiteDieShield(envelope)
    ordered = sorted(items, key=lambda x: x.canonical_key)
    report = active_shield.screen_batch(ordered)
    return admission_roster_from_screen(
        active_shield, ordered, report,
        rule_version=rule_version, profile_version=profile_version, scope=scope,
    )


def build_admission_roster_from_micro_batches(
    micro_batches: Iterable[Iterable[ScaledBilletFeature]],
    *,
    shield: GraphiteDieShield | None = None,
    envelope: PhysicalEnvelope | None = None,
    rule_version: str | None = None,
    profile_version: str | None = None,
    scope: str = "micro_batch",
) -> AdmissionRosterReport:
    """Accumulate micro-batch slices and adjudicate the union globally.

    The micro-batch cut only changes how records are iterated; die health and
    every per-billet verdict are computed from the full canonical population,
    so the returned roster is exactly the full-batch roster.
    """
    active_shield = shield if shield is not None else GraphiteDieShield(envelope)
    chunks = [tuple(chunk) for chunk in micro_batches]
    # Chain the chunks directly into the canonical sort: no extra union copy of
    # the record references beyond the single sorted list the full path uses.
    return build_admission_roster(
        chain.from_iterable(chunks), shield=active_shield, rule_version=rule_version,
        profile_version=profile_version, scope=scope,
    )


def screen_micro_batches(
    micro_batches: Iterable[Iterable[ScaledBilletFeature]],
    shield: GraphiteDieShield | None = None,
) -> ShieldLedgerReport:
    """Screen the union of micro-batch chunks with a single global adjudication."""
    active_shield = shield or GraphiteDieShield()
    return active_shield.screen_batch(chain.from_iterable(micro_batches))


class AdmissionRosterBuilder:
    """Stateful accumulator for micro-batch admission reporting.

    Usage::

        builder = AdmissionRosterBuilder(rule_version="b4c-hp-2026.1")
        for micro_batch in report_stream:
            builder.add(rescaled_micro_batch)
        roster = builder.build()

    The builder keeps only references to the rescaled records plus per-chunk
    tuple framing; the final adjudication is a single O(N) canonical screen with
    the same memory profile as the full-batch path.
    """

    def __init__(
        self,
        shield: GraphiteDieShield | None = None,
        *,
        rule_version: str | None = None,
        profile_version: str | None = None,
        scope: str = "micro_batch",
    ) -> None:
        self._shield = shield or GraphiteDieShield()
        self._chunks: list[tuple[ScaledBilletFeature, ...]] = []
        self._rule_version = rule_version
        self._profile_version = profile_version
        self.scope = scope

    @property
    def shield(self) -> GraphiteDieShield:
        return self._shield

    def add(self, items: Iterable[ScaledBilletFeature]) -> "AdmissionRosterBuilder":
        chunk = tuple(items)
        if chunk:
            self._chunks.append(chunk)
        return self

    # Explicit reporting-friendly alias.
    add_micro_batch = add

    def __len__(self) -> int:
        return sum(len(chunk) for chunk in self._chunks)

    def build(self) -> AdmissionRosterReport:
        return build_admission_roster(
            chain.from_iterable(self._chunks), shield=self._shield,
            rule_version=self._rule_version, profile_version=self._profile_version,
            scope=self.scope,
        )
