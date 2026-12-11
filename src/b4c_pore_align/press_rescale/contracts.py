"""Contracts for versioned hot-press ceramic telemetry feature rescaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


CHANNEL_ORDER: tuple[str, ...] = (
    "pressure_mpa",
    "temperature_c",
    "dwell_min",
    "bet_m2_g",
)


class ProfileVersionMismatchError(ValueError):
    """Raised when a billet profile_version conflicts with the active rescaler."""


@dataclass(frozen=True)
class ChannelSpec:
    """Affine normalization specification for a single sintering sensor channel."""

    name: str
    center: float
    scale: float
    unit: str = ""
    clip_bound: float = 24.0


@dataclass(frozen=True)
class RescaleProfile:
    """Version-pinned normalization profile across all ceramic press channels."""

    profile_version: str
    channels: Mapping[str, ChannelSpec]
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0, -1e9, 999999.0)
    extreme_scale_threshold: float = 1e30
    tiny_scale_threshold: float = 1e-30
    zero_scale_eps: float = 1e-12

    def ordered_specs(self) -> tuple[ChannelSpec, ...]:
        missing = [ch for ch in CHANNEL_ORDER if ch not in self.channels]
        if missing:
            raise ValueError(f"RescaleProfile missing channels: {', '.join(missing)}")
        return tuple(self.channels[ch] for ch in CHANNEL_ORDER)


@dataclass(frozen=True)
class ScaledBilletFeature:
    """Normalized ceramic feature vector paired with sensor validity masks."""

    canonical_key: tuple[str, str, str, int, str]
    billet_id: str
    die_id: str
    additive_grade: str
    rule_version: str
    profile_version: str
    effective_weight: float
    closed_porosity_pct: float
    raw_values: tuple[float | None, float | None, float | None, float | None]
    features: tuple[float, float, float, float]
    valid_mask: tuple[bool, bool, bool, bool]
    sanitized_flags: tuple[str, ...]


@dataclass(frozen=True)
class RescaleSummary:
    """Batch-level diagnostic summary of feature sanitization and scaling."""

    profile_version: str
    total_records: int
    sentinel_isolated_count: int
    extreme_compressed_count: int
    tiny_stabilized_count: int
    zero_variance_fallback_count: int
    records: tuple[ScaledBilletFeature, ...]
