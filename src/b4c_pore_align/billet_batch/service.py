"""Billet ingestion, soak-window cropping, empty-cavity masking, and micro-batch slicing."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from .contracts import (
    BilletBatchReport,
    BilletObservation,
    MaskedBilletRecord,
    MicroBatchSlice,
    SoakWindowPolicy,
)


def build_canonical_key(obs: BilletObservation) -> tuple[str, str, str, int, str]:
    """Build deterministic physical ordering key for a sintered ceramic billet."""
    return (
        obs.furnace_id.strip(),
        obs.press_run_id.strip(),
        obs.die_id.strip(),
        int(obs.cavity_slot),
        obs.billet_id.strip(),
    )


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(int(value)) if isinstance(value, bool) else float(value)


def parse_observation_dict(raw: dict[str, Any], default_policy: SoakWindowPolicy | None = None) -> BilletObservation:
    """Convert raw telemetry mapping into a typed BilletObservation."""
    policy = default_policy or SoakWindowPolicy()
    for field_name in ("furnace_id", "press_run_id", "die_id", "cavity_slot", "billet_id", "closed_porosity_pct"):
        if field_name not in raw:
            raise ValueError(f"Missing required billet field: {field_name}")
    ids = tuple(str(raw[k]).strip() for k in ("furnace_id", "press_run_id", "die_id", "billet_id"))
    if not all(ids):
        raise ValueError("Identifier fields (furnace_id, press_run_id, die_id, billet_id) must be non-empty")
    slot = int(raw["cavity_slot"])
    if slot < 0:
        raise ValueError("cavity_slot must be non-negative")
    soak_start = float(raw.get("soak_start_sec", policy.default_start_sec))
    soak_end = float(raw.get("soak_end_sec", policy.default_end_sec))
    aux_clean = {str(k): float(v) for k, v in (raw.get("auxiliary_sensors") or {}).items() if v is not None}
    return BilletObservation(
        furnace_id=ids[0], press_run_id=ids[1], die_id=ids[2], cavity_slot=slot, billet_id=ids[3],
        soak_sec=float(raw.get("soak_sec", soak_start)), soak_start_sec=soak_start, soak_end_sec=soak_end,
        cavity_filled=bool(raw.get("cavity_filled", True)), is_padding=bool(raw.get("is_padding", False)),
        cavity_weight=float(raw.get("cavity_weight", 1.0)),
        pressure_mpa=_optional_float(raw.get("pressure_mpa")),
        temperature_c=_optional_float(raw.get("temperature_c")),
        dwell_min=_optional_float(raw.get("dwell_min")), bet_m2_g=_optional_float(raw.get("bet_m2_g")),
        closed_porosity_pct=float(raw["closed_porosity_pct"]),
        additive_grade=str(raw.get("additive_grade", "standard")).strip().lower() or "standard",
        rule_version=str(raw.get("rule_version", "b4c-hp-2026.1")).strip(),
        profile_version=str(raw.get("profile_version", "press-scale-v1")).strip(),
        auxiliary_sensors=aux_clean,
    )


class BilletBatchNormalizer:
    """Applies isothermal soak window cropping, cavity masks, and canonical slicing."""

    def __init__(self, policy: SoakWindowPolicy | None = None) -> None:
        self._policy = policy or SoakWindowPolicy()
        self._policy.validate()

    @property
    def policy(self) -> SoakWindowPolicy:
        return self._policy

    def _classify_observation(self, obs: BilletObservation) -> tuple[bool, bool, str]:
        if obs.is_padding:
            return False, False, "padding_slot"
        if not obs.cavity_filled:
            return False, False, "empty_cavity"
        start = obs.soak_start_sec if math.isfinite(obs.soak_start_sec) else self._policy.default_start_sec
        end = obs.soak_end_sec if math.isfinite(obs.soak_end_sec) else self._policy.default_end_sec
        if start > end:
            return False, False, "invalid_soak_window"
        if not math.isfinite(obs.soak_sec) or obs.soak_sec < start or obs.soak_sec > end:
            return False, False, "outside_soak_window"
        if not math.isfinite(obs.cavity_weight) or obs.cavity_weight < self._policy.min_cavity_weight:
            return True, False, "nonpositive_weight"
        return True, True, ""

    def normalize(
        self, observations: Iterable[BilletObservation], expected_rule_version: str | None = None,
    ) -> BilletBatchReport:
        """Filter inactive cavities, enforce soak bounds, deduplicate keys, and sort canonically."""
        raw_list = list(observations)
        pad_drop = empty_drop = soak_drop = weight_drop = dup_drop = 0
        dropped: dict[str, str] = {}
        staged: list[MaskedBilletRecord] = []

        for obs in raw_list:
            key = build_canonical_key(obs)
            in_soak, active, reason = self._classify_observation(obs)
            if not active:
                dropped[obs.billet_id] = reason
                if reason == "padding_slot":
                    pad_drop += 1
                elif reason == "empty_cavity":
                    empty_drop += 1
                elif reason in {"outside_soak_window", "invalid_soak_window"}:
                    soak_drop += 1
                else:
                    weight_drop += 1
                continue
            if expected_rule_version and self._policy.strict_rule_match and obs.rule_version != expected_rule_version:
                raise ValueError(
                    f"Billet {obs.billet_id} rule_version '{obs.rule_version}' != active '{expected_rule_version}'"
                )
            staged.append(MaskedBilletRecord(key, obs, float(obs.cavity_weight), in_soak, True))

        staged.sort(key=lambda item: (item.canonical_key, item.observation.soak_sec))
        deduped: list[MaskedBilletRecord] = []
        seen: set[tuple[str, str, str, int, str]] = set()
        for record in staged:
            if record.canonical_key in seen:
                dup_drop += 1
                dropped[f"{record.observation.billet_id}#dup"] = "duplicate_canonical_key"
                continue
            seen.add(record.canonical_key)
            deduped.append(record)

        return BilletBatchReport(
            len(raw_list), len(deduped), pad_drop, empty_drop, soak_drop, weight_drop, dup_drop,
            math.fsum(rec.effective_weight for rec in deduped), tuple(deduped), dropped,
        )

    def partition_micro_batches(
        self, records: Sequence[MaskedBilletRecord], micro_batch_size: int,
    ) -> tuple[MicroBatchSlice, ...]:
        """Partition active canonical records into deterministic micro-batches."""
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be a positive integer")
        active = sorted(
            (r for r in records if r.active and r.effective_weight > 0.0),
            key=lambda item: item.canonical_key,
        )
        if not active:
            return ()
        total = (len(active) + micro_batch_size - 1) // micro_batch_size
        return tuple(
            MicroBatchSlice(
                idx, total,
                tuple(active[idx * micro_batch_size : (idx + 1) * micro_batch_size]),
                math.fsum(r.effective_weight for r in active[idx * micro_batch_size : (idx + 1) * micro_batch_size]),
                tuple(sorted({r.observation.die_id for r in active[idx * micro_batch_size : (idx + 1) * micro_batch_size]})),
            )
            for idx in range(total)
        )

    def group_by_die_shard(
        self, records: Sequence[MaskedBilletRecord],
    ) -> dict[str, tuple[MaskedBilletRecord, ...]]:
        """Group active billets by graphite die identifier in canonical order."""
        grouped: dict[str, list[MaskedBilletRecord]] = {}
        for rec in sorted(records, key=lambda item: item.canonical_key):
            if rec.active:
                grouped.setdefault(rec.observation.die_id, []).append(rec)
        return {die_id: tuple(items) for die_id, items in sorted(grouped.items())}
