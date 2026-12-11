"""Contracts and domain exceptions for SQLite WAL ceramic alignment state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class CeramicStateError(RuntimeError):
    """Base error for ceramic state persistence operations."""


class IdempotencyConflictError(CeramicStateError):
    """Raised when a batch_id is replayed with a mismatched payload digest."""


class RevisionConflictError(CeramicStateError):
    """Raised when optimistic lock expected_revision does not match stored revision."""


class RuleVersionConflictError(CeramicStateError):
    """Raised when a request targets a sintering rule version that is not active."""


@dataclass(frozen=True)
class SinterRuleRecord:
    """Versioned boron carbide hot-pressing rule configuration."""

    rule_version: str
    profile_version: str
    ridge_lambda: float
    learning_rate: float
    max_grad_norm: float
    is_active: bool
    activated_at: str


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Optimistically versioned regression model checkpoint."""

    rule_version: str
    profile_version: str
    revision: int
    weights: tuple[float, ...]
    bias: float
    total_weight: float
    aligned_billets: int
    quarantined_billets: int
    metadata: dict[str, Any] = field(default_factory=dict)
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "profile_version": self.profile_version,
            "revision": self.revision,
            "weights": list(self.weights),
            "bias": self.bias,
            "total_weight": self.total_weight,
            "aligned_billets": self.aligned_billets,
            "quarantined_billets": self.quarantined_billets,
            "metadata": dict(self.metadata),
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class BatchReceipt:
    """Idempotent ingestion receipt for a submitted billet batch."""

    batch_id: str
    payload_digest: str
    rule_version: str
    checkpoint_revision: int
    replayed: bool
    result_payload: dict[str, Any]


@dataclass(frozen=True)
class ShardLedgerEntry:
    """Stored graphite die shard payload enabling deterministic rollback replay."""

    batch_id: str
    die_id: str
    rule_version: str
    status: str
    billet_count: int
    payload: list[dict[str, Any]]


@dataclass(frozen=True)
class AdmissionRosterSnapshot:
    """Version-scoped persisted admission roster read back after restart."""

    rule_version: str
    profile_version: str
    roster_digest: str
    scope: str
    entries: tuple[dict[str, Any], ...]
    reconciliation: dict[str, Any]
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "profile_version": self.profile_version,
            "roster_digest": self.roster_digest,
            "scope": self.scope,
            "entries": list(self.entries),
            "roster": [entry for entry in self.entries if entry.get("action") != "quarantined"
                       and float(entry.get("effective_weight", 0.0)) > 0.0],
            "reconciliation": dict(self.reconciliation),
            "updated_at": self.updated_at,
        }
