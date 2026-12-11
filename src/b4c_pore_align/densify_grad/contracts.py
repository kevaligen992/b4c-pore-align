"""Contracts for version-locked closed-pore weighted ridge gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass

from ..die_combiner.contracts import FEATURE_DIM


class VersionLockError(ValueError):
    """Raised when micro-batch rule or profile version violates the locked model state."""


@dataclass(frozen=True)
class RidgeRuleSpec:
    """Hyperparameters and version pins for closed-pore ridge regression."""

    rule_version: str = "b4c-hp-2026.1"
    profile_version: str = "press-scale-v1"
    ridge_lambda: float = 0.08
    learning_rate: float = 0.15
    max_grad_norm: float = 2.5

    def validate(self) -> None:
        if not self.rule_version or not self.profile_version:
            raise ValueError("rule_version and profile_version must be non-empty")
        if self.ridge_lambda < 0.0:
            raise ValueError("ridge_lambda must be non-negative")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be strictly positive")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be strictly positive")


@dataclass(frozen=True)
class RidgeModelState:
    """Immutable snapshot of locked ridge parameters."""

    rule_version: str
    profile_version: str
    weights: tuple[float, ...] = tuple(0.0 for _ in range(FEATURE_DIM))
    bias: float = 0.0
    step_count: int = 0
    total_weight_seen: float = 0.0
    total_billets_seen: int = 0


@dataclass(frozen=True)
class VersionResetEvent:
    """Audit record emitted when a rule transition flushes stale accumulated gradients."""

    previous_rule_version: str
    previous_profile_version: str
    new_rule_version: str
    new_profile_version: str
    discarded_micro_batches: int
    discarded_weight: float


@dataclass(frozen=True)
class GradientStepResult:
    """Detailed readout from a normalized, norm-clipped ridge parameter step."""

    rule_version: str
    profile_version: str
    micro_batches_consumed: int
    effective_weight: float
    billets_consumed: int
    raw_grad_norm: float
    applied_grad_norm: float
    was_clipped: bool
    grad_weights: tuple[float, ...]
    grad_bias: float
    new_state: RidgeModelState
