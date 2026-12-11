"""Versioned ceramic feature rescaler with sentinel isolation and extreme-scale protection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from ..billet_batch.contracts import MaskedBilletRecord
from .contracts import (
    CHANNEL_ORDER,
    ChannelSpec,
    ProfileVersionMismatchError,
    RescaleProfile,
    RescaleSummary,
    ScaledBilletFeature,
)


def load_default_profile(config_path: str | Path | None = None) -> RescaleProfile:
    """Load default B4C hot-press rescale profile from config or built-in defaults."""
    if config_path is not None and Path(config_path).is_file():
        payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
        channels = {
            name: ChannelSpec(
                name=name,
                center=float(cfg["center"]),
                scale=float(cfg["scale"]),
                unit=str(cfg.get("unit", "")),
            )
            for name, cfg in payload["channels"].items()
        }
        return RescaleProfile(
            profile_version=str(payload["profile_version"]),
            channels=channels,
            sentinel_values=tuple(float(v) for v in payload.get("sentinel_values", (-999.0, -9999.0))),
            extreme_scale_threshold=float(payload.get("extreme_scale_threshold", 1e30)),
            tiny_scale_threshold=float(payload.get("tiny_scale_threshold", 1e-30)),
        )

    return RescaleProfile(
        profile_version="press-scale-v1",
        channels={
            "pressure_mpa": ChannelSpec("pressure_mpa", center=36.0, scale=8.0, unit="MPa"),
            "temperature_c": ChannelSpec("temperature_c", center=2150.0, scale=90.0, unit="C"),
            "dwell_min": ChannelSpec("dwell_min", center=60.0, scale=20.0, unit="min"),
            "bet_m2_g": ChannelSpec("bet_m2_g", center=9.5, scale=4.5, unit="m2/g"),
        },
    )


def _extract_raw_channels(record: MaskedBilletRecord) -> tuple[float | None, float | None, float | None, float | None]:
    obs = record.observation
    return (obs.pressure_mpa, obs.temperature_c, obs.dwell_min, obs.bet_m2_g)


def _is_sentinel_or_invalid(value: float | None, sentinels: Sequence[float]) -> bool:
    if value is None:
        return True
    if not math.isfinite(value):
        return True
    for sentinel in sentinels:
        if math.isclose(value, sentinel, rel_tol=0.0, abs_tol=1e-9):
            return True
    return False


def fit_rescale_profile(
    records: Sequence[MaskedBilletRecord],
    profile_version: str,
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0, -1e9, 999999.0),
    extreme_scale_threshold: float = 1e30,
    tiny_scale_threshold: float = 1e-30,
) -> RescaleProfile:
    """Fit channel centers and spreads from clean active billets while isolating sentinels."""
    channel_specs: dict[str, ChannelSpec] = {}
    for ch_idx, ch_name in enumerate(CHANNEL_ORDER):
        clean_vals: list[float] = []
        for rec in records:
            if not rec.active:
                continue
            val = _extract_raw_channels(rec)[ch_idx]
            if _is_sentinel_or_invalid(val, sentinel_values):
                continue
            assert val is not None
            if abs(val) >= extreme_scale_threshold or (0.0 < abs(val) <= tiny_scale_threshold):
                continue
            clean_vals.append(float(val))

        if not clean_vals:
            channel_specs[ch_name] = ChannelSpec(name=ch_name, center=0.0, scale=0.0)
            continue

        mean_val = math.fsum(clean_vals) / len(clean_vals)
        centered_sq = math.fsum((v - mean_val) ** 2 for v in clean_vals)
        std_val = math.sqrt(centered_sq / len(clean_vals))
        channel_specs[ch_name] = ChannelSpec(name=ch_name, center=mean_val, scale=std_val)

    return RescaleProfile(
        profile_version=profile_version,
        channels=channel_specs,
        sentinel_values=sentinel_values,
        extreme_scale_threshold=extreme_scale_threshold,
        tiny_scale_threshold=tiny_scale_threshold,
    )


class PressFeatureRescaler:
    """Transforms active ceramic billets into safe, version-locked feature vectors."""

    def __init__(self, profile: RescaleProfile | None = None, strict_version: bool = True) -> None:
        self._profile = profile or load_default_profile()
        self._specs = self._profile.ordered_specs()
        self._strict_version = strict_version

    @property
    def profile(self) -> RescaleProfile:
        return self._profile

    def _transform_scalar(
        self,
        raw_value: float | None,
        spec: ChannelSpec,
    ) -> tuple[float, bool, str | None]:
        if _is_sentinel_or_invalid(raw_value, self._profile.sentinel_values):
            return 0.0, False, f"sentinel_isolated:{spec.name}"

        assert raw_value is not None
        val = float(raw_value)
        abs_val = abs(val)

        if abs_val >= self._profile.extreme_scale_threshold:
            decade_offset = math.log10(abs_val / self._profile.extreme_scale_threshold)
            compressed = math.copysign(min(spec.clip_bound, 6.0 + decade_offset * 0.15), val)
            return compressed, True, f"extreme_compressed:{spec.name}"

        if 0.0 < abs_val <= self._profile.tiny_scale_threshold:
            decade_depth = abs(math.log10(abs_val / self._profile.tiny_scale_threshold))
            stabilized = math.copysign(1.0 / (2.0 + decade_depth * 0.1), val)
            return stabilized, True, f"tiny_stabilized:{spec.name}"

        if not math.isfinite(spec.scale) or abs(spec.scale) <= self._profile.zero_scale_eps:
            return 0.0, True, f"zero_variance_guard:{spec.name}"

        delta = val - spec.center
        if abs(delta) >= self._profile.extreme_scale_threshold:
            scaled = math.copysign(spec.clip_bound, delta)
            return scaled, True, f"extreme_compressed:{spec.name}"

        scaled = delta / spec.scale
        if abs(scaled) > spec.clip_bound:
            scaled = math.copysign(spec.clip_bound, scaled)
        return scaled, True, None

    def rescale_record(self, record: MaskedBilletRecord) -> ScaledBilletFeature:
        obs = record.observation
        if self._strict_version and obs.profile_version != self._profile.profile_version:
            raise ProfileVersionMismatchError(
                f"Billet {obs.billet_id} profile_version '{obs.profile_version}' "
                f"conflicts with active rescaler '{self._profile.profile_version}'"
            )

        raw_tuple = _extract_raw_channels(record)
        features: list[float] = []
        valid_mask: list[bool] = []
        flags: list[str] = []

        for raw_val, spec in zip(raw_tuple, self._specs):
            scaled_val, is_valid, flag = self._transform_scalar(raw_val, spec)
            features.append(scaled_val)
            valid_mask.append(is_valid)
            if flag:
                flags.append(flag)

        return ScaledBilletFeature(
            canonical_key=record.canonical_key,
            billet_id=obs.billet_id,
            die_id=obs.die_id,
            additive_grade=obs.additive_grade,
            rule_version=obs.rule_version,
            profile_version=obs.profile_version,
            effective_weight=record.effective_weight,
            closed_porosity_pct=obs.closed_porosity_pct,
            raw_values=raw_tuple,
            features=(features[0], features[1], features[2], features[3]),
            valid_mask=(valid_mask[0], valid_mask[1], valid_mask[2], valid_mask[3]),
            sanitized_flags=tuple(flags),
        )

    def rescale_batch(self, records: Iterable[MaskedBilletRecord]) -> RescaleSummary:
        scaled_items: list[ScaledBilletFeature] = []
        sentinel_cnt = 0
        extreme_cnt = 0
        tiny_cnt = 0
        zero_var_cnt = 0

        for rec in records:
            if not rec.active:
                continue
            item = self.rescale_record(rec)
            scaled_items.append(item)
            for flag in item.sanitized_flags:
                if flag.startswith("sentinel_isolated:"):
                    sentinel_cnt += 1
                elif flag.startswith("extreme_compressed:"):
                    extreme_cnt += 1
                elif flag.startswith("tiny_stabilized:"):
                    tiny_cnt += 1
                elif flag.startswith("zero_variance_guard:"):
                    zero_var_cnt += 1

        return RescaleSummary(
            profile_version=self._profile.profile_version,
            total_records=len(scaled_items),
            sentinel_isolated_count=sentinel_cnt,
            extreme_compressed_count=extreme_cnt,
            tiny_stabilized_count=tiny_cnt,
            zero_variance_fallback_count=zero_var_cnt,
            records=tuple(scaled_items),
        )
