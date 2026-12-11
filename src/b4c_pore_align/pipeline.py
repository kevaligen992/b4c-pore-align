"""End-to-end orchestration pipeline for boron carbide ceramic billet porosity alignment."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .billet_batch.contracts import BilletObservation
from .billet_batch.service import BilletBatchNormalizer, parse_observation_dict
from .ceramic_state.contracts import CheckpointSnapshot, RuleVersionConflictError, SinterRuleRecord
from .ceramic_state.service import CeramicStateStore, compute_payload_digest
from .densify_grad.contracts import RidgeModelState, RidgeRuleSpec
from .densify_grad.service import DensifyGradientEngine
from .die_combiner.service import DieShardCombiner
from .graphite_shield.service import (
    GraphiteDieShield,
    admission_roster_from_screen,
    build_admission_roster,
    load_default_envelope,
)
from .press_rescale.contracts import ChannelSpec, RescaleProfile, ScaledBilletFeature
from .press_rescale.service import PressFeatureRescaler, load_default_profile
from .void_check.service import VoidCheckAuditor, generate_synthetic_billets


class CeramicPorosityPipeline:
    """Coordinates all seven alignment subpackages over a SQLite WAL state store."""

    def __init__(self, db_path: str = ":memory:") -> None:
        cfg_dir = Path(__file__).resolve().parents[2] / "config"
        self._store = CeramicStateStore(db_path)
        self._normalizer = BilletBatchNormalizer()
        self._base_profile = load_default_profile(cfg_dir / "die_matrix.json")
        self._shield = GraphiteDieShield(load_default_envelope(cfg_dir / "sinter_envelope.json"))
        self._combiner = DieShardCombiner()
        self._auditor = VoidCheckAuditor()
        self._profiles: dict[str, RescaleProfile] = {self._base_profile.profile_version: self._base_profile}
        if self._store.get_active_rule() is None:
            self._store.activate_rule("b4c-hp-2026.1", self._base_profile.profile_version, 0.08, 0.15, 2.5)

    @property
    def store(self) -> CeramicStateStore:
        return self._store

    def close(self) -> None:
        self._store.close()

    def _profile_for(self, profile_version: str) -> RescaleProfile:
        if profile_version not in self._profiles:
            self._profiles[profile_version] = RescaleProfile(
                profile_version=profile_version, channels=dict(self._base_profile.channels),
                sentinel_values=self._base_profile.sentinel_values,
                extreme_scale_threshold=self._base_profile.extreme_scale_threshold,
                tiny_scale_threshold=self._base_profile.tiny_scale_threshold,
            )
        return self._profiles[profile_version]

    def activate_rule(
        self, *, rule_version: str, profile_version: str, ridge_lambda: float = 0.08,
        learning_rate: float = 0.15, max_grad_norm: float = 2.5,
        channel_overrides: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, Any]:
        """Activate a sintering rule version and bind its feature scaling profile."""
        if channel_overrides:
            merged = dict(self._base_profile.channels)
            for name, cfg in channel_overrides.items():
                if name in merged:
                    merged[name] = ChannelSpec(
                        name, float(cfg.get("center", merged[name].center)),
                        float(cfg.get("scale", merged[name].scale)), merged[name].unit,
                    )
            self._profiles[profile_version] = RescaleProfile(
                profile_version=profile_version, channels=merged, sentinel_values=self._base_profile.sentinel_values
            )
        else:
            self._profile_for(profile_version)
        rule, ckpt = self._store.activate_rule(rule_version, profile_version, ridge_lambda, learning_rate, max_grad_norm)
        return {
            "active_rule": {
                "rule_version": rule.rule_version, "profile_version": rule.profile_version,
                "ridge_lambda": rule.ridge_lambda, "learning_rate": rule.learning_rate,
                "max_grad_norm": rule.max_grad_norm, "activated_at": rule.activated_at,
            },
            "checkpoint": ckpt.to_dict(),
        }

    def health_status(self) -> dict[str, Any]:
        active = self._store.get_active_rule()
        ckpt = self._store.get_checkpoint(active.rule_version) if active else None
        return {
            "status": "ok", "service": "b4c_pore_align",
            "active_rule_version": active.rule_version if active else None,
            "active_profile_version": active.profile_version if active else None,
            "checkpoint_revision": ckpt.revision if ckpt else None,
        }

    def list_checkpoints(self, rule_version: str | None = None) -> dict[str, Any]:
        active = self._store.get_active_rule()
        target = rule_version or (active.rule_version if active else "")
        latest = self._store.get_checkpoint(target) if target else None
        return {"rule_version": target, "latest": latest.to_dict() if latest else None,
                "history": self._store.list_checkpoint_history(target or None)}

    def _resolve_active_rule(self, rule_version: str | None) -> SinterRuleRecord:
        active_rule = self._store.get_active_rule()
        if active_rule is None:
            raise RuleVersionConflictError("No active sintering rule configured")
        target = rule_version or active_rule.rule_version
        if target != active_rule.rule_version:
            raise RuleVersionConflictError(
                f"Admission reconciliation targets rule '{target}', "
                f"active rule is '{active_rule.rule_version}'"
            )
        return active_rule

    def build_admission_roster(
        self,
        billets: Sequence[BilletObservation | dict[str, Any]],
        *,
        micro_batch_size: int = 8,
        rule_version: str | None = None,
        profile_version: str | None = None,
        persist: bool = True,
        scope: str | None = None,
    ) -> dict[str, Any]:
        """Build the deterministic version-scoped admission roster for one input.

        Normalization and rescaling honor the requested micro-batch cuts, but the
        graphite shield adjudicates die health over the union of every billet, so
        the roster ids/actions/reasons/effective weights are identical for any
        micro-batch size, the full-batch topology, repeated execution, and a
        restart readback of the persisted roster.
        """
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        active_rule = self._resolve_active_rule(rule_version)
        target_rule = active_rule.rule_version
        target_profile = profile_version or active_rule.profile_version

        typed_obs = [
            x if isinstance(x, BilletObservation) else parse_observation_dict(x)
            for x in billets
        ]
        batch_rep = self._normalizer.normalize(typed_obs, expected_rule_version=target_rule)
        rescaler = PressFeatureRescaler(self._profile_for(target_profile))

        scaled_records: list[ScaledBilletFeature] = []
        active_records = batch_rep.active_records
        for start in range(0, len(active_records), micro_batch_size):
            chunk = active_records[start : start + micro_batch_size]
            scaled_records.extend(rescaler.rescale_batch(chunk).records)

        roster = build_admission_roster(
            scaled_records,
            shield=self._shield,
            rule_version=target_rule,
            profile_version=target_profile,
            scope=scope or f"micro_batch:{micro_batch_size}",
        )
        result = roster.to_dict()
        result["micro_batch_size"] = micro_batch_size
        result["ingestion"] = {
            "raw_count": batch_rep.raw_count,
            "active_count": batch_rep.active_count,
            "padding_dropped": batch_rep.padding_dropped,
            "empty_cavity_dropped": batch_rep.empty_cavity_dropped,
            "outside_soak_dropped": batch_rep.outside_soak_dropped,
            "duplicate_key_dropped": batch_rep.duplicate_key_dropped,
        }
        if persist:
            snapshot = self._store.replace_admission_roster(
                rule_version=target_rule,
                profile_version=target_profile,
                roster_digest=roster.roster_digest,
                entries=[entry.to_dict() for entry in roster.entries],
                reconciliation=result["reconciliation"],
                scope=roster.scope,
            )
            result["persisted"] = True
            result["updated_at"] = snapshot.updated_at
        else:
            result["persisted"] = False
        return result

    def build_admission_roster_from_chunks(
        self,
        micro_batches: Sequence[Sequence[BilletObservation | dict[str, Any]]],
        *,
        rule_version: str | None = None,
        profile_version: str | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Build the canonical roster from an explicit sequence of reported micro-batches."""
        flat: list[BilletObservation | dict[str, Any]] = []
        sizes: list[int] = []
        for chunk in micro_batches:
            chunk_list = list(chunk)
            sizes.append(len(chunk_list))
            flat.extend(chunk_list)
        chunk_size = max(sizes) if sizes else 8
        result = self.build_admission_roster(
            flat,
            micro_batch_size=max(1, chunk_size),
            rule_version=rule_version,
            profile_version=profile_version,
            persist=persist,
            scope="explicit_micro_batches",
        )
        result["reported_micro_batch_sizes"] = sizes
        return result

    def load_admission_roster(self, rule_version: str | None = None) -> dict[str, Any] | None:
        """Read the persisted roster for the active (or explicitly named) rule version.

        With no argument this always reads the currently active version, so a
        rule switch can never surface the previous version's conclusions in the
        new reconciliation.
        """
        active_rule = self._store.get_active_rule()
        target = rule_version or (active_rule.rule_version if active_rule else "")
        if not target:
            return None
        snapshot = self._store.load_admission_roster(target)
        return snapshot.to_dict() if snapshot is not None else None

    def _build_engine(self, rule: SinterRuleRecord, ckpt: CheckpointSnapshot | None = None) -> DensifyGradientEngine:
        spec = RidgeRuleSpec(rule.rule_version, rule.profile_version, rule.ridge_lambda, rule.learning_rate, rule.max_grad_norm)
        if ckpt is None:
            return DensifyGradientEngine(spec)
        init = RidgeModelState(
            ckpt.rule_version, ckpt.profile_version, ckpt.weights, ckpt.bias,
            ckpt.revision, ckpt.total_weight, ckpt.aligned_billets,
        )
        return DensifyGradientEngine(spec, initial_state=init)

    def align_batch(
        self, *, batch_id: str, billets: Sequence[BilletObservation | dict[str, Any]],
        micro_batch_size: int = 8, rule_version: str | None = None, expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Run full 7-module ceramic porosity alignment with idempotency and optimistic locking."""
        if not batch_id or not batch_id.strip():
            raise ValueError("batch_id must be non-empty")
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        active_rule = self._store.get_active_rule()
        if active_rule is None:
            raise RuleVersionConflictError("No active sintering rule configured")
        target_rule = rule_version or active_rule.rule_version
        if target_rule != active_rule.rule_version:
            raise RuleVersionConflictError(
                f"Batch '{batch_id}' targets rule '{target_rule}', active rule is '{active_rule.rule_version}'"
            )

        typed_obs = [x if isinstance(x, BilletObservation) else parse_observation_dict(x) for x in billets]
        digest = compute_payload_digest({
            "batch_id": batch_id, "rule_version": target_rule,
            "micro_batch_size": micro_batch_size, "billets": [o.to_dict() for o in typed_obs],
        })
        existing = self._store.lookup_receipt(batch_id, digest)
        if existing is not None:
            return {**existing.result_payload, "idempotent_replay": True}

        ckpt = self._store.get_checkpoint(target_rule)
        assert ckpt is not None
        lock_rev = ckpt.revision if expected_revision is None else int(expected_revision)

        batch_rep = self._normalizer.normalize(typed_obs, expected_rule_version=target_rule)
        scaled = PressFeatureRescaler(self._profile_for(active_rule.profile_version)).rescale_batch(batch_rep.active_records)
        shield_rep = self._shield.screen_batch(scaled.records)
        roster_view = admission_roster_from_screen(
            self._shield, scaled.records, shield_rep,
            rule_version=active_rule.rule_version, profile_version=active_rule.profile_version,
            scope=f"align:{batch_id}",
        )
        engine = self._build_engine(active_rule, ckpt)
        pre_state = engine.state

        accepted = shield_rep.accepted_records
        parts = []
        for idx in range(0, len(accepted), micro_batch_size):
            part = self._combiner.reduce_records(accepted[idx : idx + micro_batch_size], shard_label=f"{batch_id}:mb{idx}")
            parts.append(part)
            engine.accumulate(part, rule_version=active_rule.rule_version, profile_version=active_rule.profile_version)
        reduction = self._combiner.finalize(self._combiner.merge_all(parts))
        step_res = engine.apply_step()
        reconciliation = self._auditor.reconcile_batch(shield_rep, pre_state, step_res.new_state)

        shard_payloads: dict[str, list[dict[str, Any]]] = {}
        for rec in batch_rep.active_records:
            shard_payloads.setdefault(rec.observation.die_id, []).append(rec.observation.to_dict())

        response_body: dict[str, Any] = {
            "batch_id": batch_id, "rule_version": active_rule.rule_version,
            "profile_version": active_rule.profile_version, "idempotent_replay": False,
            "ingestion": {
                "raw_count": batch_rep.raw_count, "active_count": batch_rep.active_count,
                "padding_dropped": batch_rep.padding_dropped,
                "empty_cavity_dropped": batch_rep.empty_cavity_dropped,
                "outside_soak_dropped": batch_rep.outside_soak_dropped,
            },
            "rescaling": {
                "sentinel_isolated": scaled.sentinel_isolated_count,
                "extreme_compressed": scaled.extreme_compressed_count,
                "tiny_stabilized": scaled.tiny_stabilized_count,
                "zero_variance_fallback": scaled.zero_variance_fallback_count,
            },
            "shield": {
                "accepted_count": shield_rep.accepted_count, "quarantined_count": shield_rep.quarantined_count,
                "downweighted_count": shield_rep.downweighted_count,
                "nano_preserved_count": shield_rep.nano_preserved_count,
                "nano_quarantined_count": shield_rep.nano_quarantined_count,
                "nano_downweighted_count": shield_rep.nano_downweighted_count,
                "degraded_dies": list(shield_rep.degraded_dies),
                "roster_digest": roster_view.roster_digest,
            },
            "reduction": reduction.to_dict(),
            "gradient_step": {
                "micro_batches_consumed": step_res.micro_batches_consumed,
                "raw_grad_norm": step_res.raw_grad_norm, "applied_grad_norm": step_res.applied_grad_norm,
                "was_clipped": step_res.was_clipped,
                "weights": list(step_res.new_state.weights), "bias": step_res.new_state.bias,
            },
            "reconciliation": reconciliation.to_dict(),
        }
        updated = self._store.commit_checkpoint_and_receipt(
            batch_id=batch_id, payload_digest=digest, rule_version=active_rule.rule_version,
            profile_version=active_rule.profile_version, expected_revision=lock_rev,
            weights=step_res.new_state.weights, bias=step_res.new_state.bias,
            total_weight=ckpt.total_weight + step_res.effective_weight,
            aligned_billets=ckpt.aligned_billets + shield_rep.accepted_count,
            quarantined_billets=ckpt.quarantined_billets + shield_rep.quarantined_count,
            shard_payloads=shard_payloads, result_payload=response_body,
            metadata={"last_batch_id": batch_id, "degraded_dies": list(shield_rep.degraded_dies)},
        )
        self._store.upsert_admission_entries(
            rule_version=active_rule.rule_version, profile_version=active_rule.profile_version,
            batch_id=batch_id, entries=[entry.to_dict() for entry in roster_view.entries],
        )
        response_body["checkpoint_revision"] = updated.revision
        return response_body

    def retract_die_shard(
        self, *, die_id: str, reason: str = "late_microcrack_inspection", rule_version: str | None = None,
    ) -> dict[str, Any]:
        """Retract a late-flagged defective graphite die and rebuild exact checkpoint state."""
        active_rule = self._store.get_active_rule()
        if active_rule is None:
            raise RuleVersionConflictError("No active sintering rule configured")
        target = rule_version or active_rule.rule_version
        if target != active_rule.rule_version:
            raise RuleVersionConflictError(f"Retraction targets '{target}', active is '{active_rule.rule_version}'")

        affected, remaining = self._store.mark_die_retracted(target, die_id)
        engine = self._build_engine(active_rule)
        rescaler = PressFeatureRescaler(self._profile_for(active_rule.profile_version))
        by_batch: dict[str, list[BilletObservation]] = {}
        for entry in remaining:
            by_batch.setdefault(entry.batch_id, []).extend(parse_observation_dict(r) for r in entry.payload)

        total_aligned = total_quarantined = 0
        total_weight = 0.0
        for b_id in sorted(by_batch):
            norm = self._normalizer.normalize(by_batch[b_id], expected_rule_version=target)
            shielded = self._shield.screen_batch(rescaler.rescale_batch(norm.active_records).records)
            summary = self._combiner.reduce_records(shielded.accepted_records, shard_label=f"replay:{b_id}")
            engine.accumulate(summary, rule_version=active_rule.rule_version, profile_version=active_rule.profile_version)
            step = engine.apply_step()
            total_aligned += shielded.accepted_count
            total_quarantined += shielded.quarantined_count
            total_weight += step.effective_weight

        rebuilt = self._store.commit_rebuilt_checkpoint(
            rule_version=active_rule.rule_version, profile_version=active_rule.profile_version,
            die_id=die_id, reason=reason, affected_batches=affected,
            weights=engine.state.weights, bias=engine.state.bias,
            total_weight=total_weight, aligned_billets=total_aligned, quarantined_billets=total_quarantined,
        )
        return {
            "retracted_die_id": die_id, "reason": reason, "affected_shard_records": affected,
            "remaining_active_batches": len(by_batch), "rebuilt_checkpoint": rebuilt.to_dict(),
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Execute deterministic fault-injection replay covering faults, retraction, and 5-mode check."""
        obs = generate_synthetic_billets(48, seed=1407, include_faults=True)
        first = self.align_batch(batch_id="fault-replay-001", billets=obs, micro_batch_size=6)
        replay = self.align_batch(batch_id="fault-replay-001", billets=obs, micro_batch_size=6)
        retracted = self.retract_die_shard(die_id="DIE-G02", reason="post_sinter_ultrasonic_crack")
        five_mode = self._auditor.verify_five_mode_equivalence(obs, micro_batch_size=6)
        return {
            "initial_revision": first["checkpoint_revision"],
            "idempotent_replay_verified": replay["idempotent_replay"],
            "retraction": {
                "retracted_die_id": retracted["retracted_die_id"],
                "rebuilt_revision": retracted["rebuilt_checkpoint"]["revision"],
                "aligned_billets_after_retract": retracted["rebuilt_checkpoint"]["aligned_billets"],
            },
            "five_mode_equivalence": five_mode.to_dict(),
        }
