"""Version-locked weighted ridge micro-batch gradient accumulation and norm clipping."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Sequence

from ..die_combiner.contracts import FEATURE_DIM, QUANT_SCALE, DieShardSummary
from ..die_combiner.service import DieShardCombiner
from .contracts import (
    GradientStepResult,
    RidgeModelState,
    RidgeRuleSpec,
    VersionLockError,
    VersionResetEvent,
)


def clip_gradient_vector(
    grad_weights: Sequence[float], grad_bias: float, max_grad_norm: float,
) -> tuple[tuple[float, ...], float, float, float, bool]:
    """Enforce strict L2 norm cap on the combined (weights, bias) gradient vector."""
    raw_norm = math.sqrt(math.fsum(g * g for g in grad_weights) + grad_bias * grad_bias)
    if raw_norm <= max_grad_norm or raw_norm == 0.0:
        return tuple(float(g) for g in grad_weights), float(grad_bias), raw_norm, raw_norm, False
    scale = max_grad_norm / raw_norm
    clipped_w = tuple(float(g) * scale for g in grad_weights)
    clipped_b = float(grad_bias) * scale
    applied_norm = math.sqrt(math.fsum(g * g for g in clipped_w) + clipped_b * clipped_b)
    return clipped_w, clipped_b, raw_norm, applied_norm, True


class DensifyGradientEngine:
    """Accumulates exact shard sufficient statistics and executes version-safe ridge updates."""

    def __init__(self, spec: RidgeRuleSpec | None = None, initial_state: RidgeModelState | None = None) -> None:
        self._spec = spec or RidgeRuleSpec()
        self._spec.validate()
        if initial_state is not None:
            if initial_state.rule_version != self._spec.rule_version or initial_state.profile_version != self._spec.profile_version:
                raise VersionLockError("initial_state version must match RidgeRuleSpec")
            if len(initial_state.weights) != FEATURE_DIM:
                raise ValueError(f"Expected {FEATURE_DIM} weights, got {len(initial_state.weights)}")
            self._state = initial_state
        else:
            self._state = RidgeModelState(self._spec.rule_version, self._spec.profile_version)
        self._combiner = DieShardCombiner()
        self._pending_summary: DieShardSummary | None = None
        self._pending_slices = 0
        self._reset_history: list[VersionResetEvent] = []

    @property
    def spec(self) -> RidgeRuleSpec:
        return self._spec

    @property
    def state(self) -> RidgeModelState:
        return self._state

    @property
    def pending_slices(self) -> int:
        return self._pending_slices

    @property
    def pending_weight(self) -> float:
        return 0.0 if (self._pending_summary is None or self._pending_summary.is_empty) else float(self._pending_summary.total_weight_exact())

    @property
    def reset_history(self) -> tuple[VersionResetEvent, ...]:
        return tuple(self._reset_history)

    def switch_version(self, new_spec: RidgeRuleSpec, reset_parameters: bool = True) -> VersionResetEvent:
        """Transition to a new sintering rule/profile version and flush all stale gradients."""
        new_spec.validate()
        event = VersionResetEvent(
            self._spec.rule_version, self._spec.profile_version,
            new_spec.rule_version, new_spec.profile_version,
            self._pending_slices, self.pending_weight,
        )
        self._pending_summary = None
        self._pending_slices = 0
        self._spec = new_spec
        if reset_parameters:
            self._state = RidgeModelState(new_spec.rule_version, new_spec.profile_version)
        else:
            self._state = RidgeModelState(
                new_spec.rule_version, new_spec.profile_version, self._state.weights, self._state.bias, 0, 0.0, 0
            )
        self._reset_history.append(event)
        return event

    def accumulate(self, summary: DieShardSummary, *, rule_version: str, profile_version: str) -> None:
        """Accumulate a micro-batch shard summary under strict version locking."""
        if rule_version != self._spec.rule_version or profile_version != self._spec.profile_version:
            raise VersionLockError(
                f"Version mismatch: ({rule_version}, {profile_version}) != ({self._spec.rule_version}, {self._spec.profile_version})"
            )
        if summary.is_empty:
            return
        self._pending_summary = summary if self._pending_summary is None else self._combiner.merge_pair(self._pending_summary, summary)
        self._pending_slices += 1

    def compute_exact_gradients(self, summary: DieShardSummary) -> tuple[tuple[float, ...], float]:
        """Compute exact weight-normalized ridge gradients from shard sufficient statistics."""
        if summary.is_empty:
            return tuple(0.0 for _ in range(FEATURE_DIM)), 0.0
        w_exact = summary.total_weight_exact()
        gram, rhs = summary.gram_matrix_exact(), summary.rhs_vector_exact()
        sx = tuple(Fraction(val, QUANT_SCALE**2) for val in summary.sum_wx_q)
        sy = Fraction(summary.sum_wy_q, QUANT_SCALE**2)
        w_vec = tuple(Fraction(val) for val in self._state.weights)
        b_val, lam = Fraction(self._state.bias), Fraction(self._spec.ridge_lambda)

        grad_w = tuple(
            float((sum(gram[i][j] * w_vec[j] for j in range(FEATURE_DIM)) + b_val * sx[i] - rhs[i]) / w_exact + lam * w_vec[i])
            for i in range(FEATURE_DIM)
        )
        grad_b = float((sum(sx[j] * w_vec[j] for j in range(FEATURE_DIM)) + w_exact * b_val - sy) / w_exact)
        return grad_w, grad_b

    def apply_step(self) -> GradientStepResult:
        """Normalize accumulated micro-batches, clip gradient L2 norm, and update model state."""
        if self._pending_summary is None or self._pending_summary.is_empty:
            return GradientStepResult(
                self._spec.rule_version, self._spec.profile_version, 0, 0.0, 0, 0.0, 0.0,
                False, tuple(0.0 for _ in range(FEATURE_DIM)), 0.0, self._state,
            )
        summary, slices_used = self._pending_summary, self._pending_slices
        self._pending_summary = None
        self._pending_slices = 0

        raw_gw, raw_gb = self.compute_exact_gradients(summary)
        clipped_gw, clipped_gb, raw_norm, applied_norm, was_clipped = clip_gradient_vector(
            raw_gw, raw_gb, self._spec.max_grad_norm
        )
        lr = self._spec.learning_rate
        next_weights = tuple(self._state.weights[i] - lr * clipped_gw[i] for i in range(FEATURE_DIM))
        next_bias = self._state.bias - lr * clipped_gb
        eff_weight = float(summary.total_weight_exact())
        self._state = RidgeModelState(
            self._spec.rule_version, self._spec.profile_version, next_weights, next_bias,
            self._state.step_count + 1, self._state.total_weight_seen + eff_weight,
            self._state.total_billets_seen + summary.billet_count,
        )
        return GradientStepResult(
            self._spec.rule_version, self._spec.profile_version, slices_used, eff_weight,
            summary.billet_count, raw_norm, applied_norm, was_clipped, clipped_gw, clipped_gb, self._state,
        )

    def predict_porosity(self, features: Sequence[float]) -> float:
        """Predict residual closed-pore porosity percentage from normalized feature vector."""
        if len(features) != FEATURE_DIM:
            raise ValueError(f"Expected {FEATURE_DIM} features, got {len(features)}")
        return math.fsum(w * float(x) for w, x in zip(self._state.weights, features)) + self._state.bias
