"""Rank-aware training preparation before model and dataset initialization."""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from humaniom.config.structured import REPO_ROOT, get_path
from humaniom.training.config.projection import (
    TrainingProjection,
    build_training_projection,
)
from humaniom.training.config.training import resolved_config_digest
from humaniom.training.runtime.context import RuntimeContext
from humaniom.training.runtime.coordination import (
    DEFAULT_POLL_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    CoordinationError,
    atomic_write_json,
    coordinate_config_consensus,
    format_coordination_error,
    read_json,
)
from humaniom.training.runtime.decision import (
    RuntimeDecision,
    select_runtime_decision,
)
from humaniom.training.runtime.lease import (
    DEFAULT_LEASE_TTL_SECONDS,
    ActiveRunLease,
)
from humaniom.training.runtime.locks import DEFAULT_LOCK_TTL_SECONDS, FileLock


@dataclass
class PreflightResult:
    runtime_decision: RuntimeDecision
    projection: TrainingProjection
    config_digest: str
    lease: ActiveRunLease | None = None
    artifact_warnings: tuple[str, ...] = ()

    def close(self) -> None:
        if self.lease is not None:
            self.lease.release()
            self.lease = None


def run_rank_aware_preflight(
    config: Mapping[str, Any],
    runtime: RuntimeContext,
    *,
    cache_path: Path | None = None,
    cache_builder: Callable[[], None] | None = None,
    artifact_writer: Callable[
        [RuntimeDecision, TrainingProjection], tuple[str, ...] | list[str] | None
    ]
    | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    lock_ttl_seconds: float = DEFAULT_LOCK_TTL_SECONDS,
    lease_ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
    decision_selector: Callable[..., RuntimeDecision] = select_runtime_decision,
    projection_builder: Callable[..., TrainingProjection] = build_training_projection,
) -> PreflightResult:
    """Run config consensus, rank-0 preparation, and projection consensus."""

    # Every rank must agree on the fully resolved training config before setup.
    config_digest = resolved_config_digest(config)
    coordinator = coordinate_config_consensus(
        runtime,
        config_digest,
        timeout_seconds=timeout_seconds,
        poll_seconds=poll_seconds,
    )
    output_dir = _resolve_output_dir(config)
    lease: ActiveRunLease | None = None
    artifact_warnings: tuple[str, ...] = ()

    # Rank 0 performs one-time setup; other ranks wait for its shared result.
    if runtime.is_global_rank0:
        # Prevent concurrent launches from preparing the same shared state.
        prepare_lock = FileLock(
            coordinator.directory / "prepare.lock",
            owner=runtime.attempt.to_dict(),
            timeout_seconds=timeout_seconds,
            ttl_seconds=lock_ttl_seconds,
            poll_seconds=poll_seconds,
        )
        try:
            with prepare_lock:
                # Mark this output directory as active while this run owns it.
                lease = ActiveRunLease(
                    output_dir / ".humaniom" / "active-run.lease",
                    runtime=runtime,
                    ttl_seconds=lease_ttl_seconds,
                    timeout_seconds=timeout_seconds,
                    poll_seconds=poll_seconds,
                ).acquire()
                # Choose the initial model once, then share it with all ranks.
                decision = decision_selector(
                    config,
                    config_digest=config_digest,
                    attempt_id=runtime.attempt.attempt_id,
                    generation=runtime.attempt.generation,
                )
                # Convert the config into the typed training arguments for this topology.
                projection = projection_builder(
                    config,
                    runtime.topology,
                    decision,
                )
                if cache_path is not None and cache_builder is not None:
                    _prepare_cache_once(
                        cache_path,
                        cache_builder,
                        runtime=runtime,
                        timeout_seconds=timeout_seconds,
                        lock_ttl_seconds=lock_ttl_seconds,
                        poll_seconds=poll_seconds,
                    )
                if artifact_writer is not None:
                    try:
                        warnings = artifact_writer(decision, projection) or ()
                        artifact_warnings = tuple(str(item) for item in warnings)
                    except Exception as exc:
                        artifact_warnings = (
                            "artifact writer failed (warning-only): "
                            f"{type(exc).__name__}: {exc}",
                        )

                # Publish the rank-0 decision and projection for the other ranks.
                atomic_write_json(
                    coordinator.directory / "runtime_decision.json",
                    decision.to_dict(),
                )
                atomic_write_json(
                    coordinator.directory / "training_projection.json",
                    projection.to_dict(),
                )
                try:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    atomic_write_json(
                        output_dir / "runtime_decision.json",
                        decision.to_dict(),
                    )
                    atomic_write_json(
                        output_dir / "training_projection.json",
                        projection.to_dict(),
                    )
                except Exception as exc:
                    artifact_warnings = (
                        *artifact_warnings,
                        "could not mirror runtime decision/projection to output_dir: "
                        f"{type(exc).__name__}: {exc}",
                    )
                coordinator.write(
                    "preflight-complete",
                    config_digest=config_digest,
                    runtime_decision_digest=decision.digest,
                    projection_digest=projection.digest,
                    artifact_warnings=list(artifact_warnings),
                )
        except Exception as exc:
            coordinator.write(
                "preflight-error",
                stage="rank0_preflight",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
            coordinator.write(
                "consensus-error",
                stage="rank0_preflight",
                error=f"{type(exc).__name__}: {exc}",
            )
            if lease is not None:
                lease.release()
            raise
    else:
        # Wait for rank 0, then rebuild the local projection from its decision.
        name, payload = coordinator.wait_for_any(
            "preflight-complete",
            "preflight-error",
        )
        if name.endswith("error"):
            raise CoordinationError(format_coordination_error(payload))
        decision = RuntimeDecision.from_dict(
            read_json(coordinator.directory / "runtime_decision.json")
        )
        projection = projection_builder(config, runtime.topology, decision)
        artifact_warnings = tuple(
            str(item) for item in (payload.get("artifact_warnings") or [])
        )

    # Each rank acknowledges that it derived the same decision and projection.
    preflight_marker = coordinator.read("preflight-complete")
    projection_success = (
        decision.config_digest == config_digest
        and decision.digest == preflight_marker.get("runtime_decision_digest")
        and projection.digest == preflight_marker.get("projection_digest")
    )
    coordinator.write(
        f"rank-{runtime.rank}.ack",
        success=projection_success,
        config_digest=config_digest,
        runtime_decision_digest=decision.digest,
        projection_digest=projection.digest,
        expected_projection_digest=preflight_marker.get("projection_digest"),
    )

    try:
        if runtime.is_global_rank0:
            # Rank 0 checks every acknowledgement before allowing training to start.
            acks = coordinator.wait_for_rank_acks("rank-")
            failures = [ack for ack in acks if not bool(ack.get("success"))]
            if failures:
                coordinator.write(
                    "consensus-error",
                    stage="projection_consensus",
                    error="Trainer projection digest mismatch",
                    failures=failures,
                )
                raise CoordinationError(
                    "Trainer projection digest mismatch across ranks"
                )
            coordinator.write(
                "consensus-complete",
                config_digest=config_digest,
                runtime_decision_digest=decision.digest,
                projection_digest=projection.digest,
                world_size=runtime.topology.world_size,
            )
        else:
            name, payload = coordinator.wait_for_any(
                "consensus-complete",
                "consensus-error",
            )
            if name.endswith("error"):
                raise CoordinationError(format_coordination_error(payload))
    except Exception as exc:
        if runtime.is_global_rank0 and not (
            coordinator.directory / "consensus-error"
        ).exists():
            coordinator.write(
                "consensus-error",
                stage="projection_consensus",
                error=f"{type(exc).__name__}: {exc}",
            )
        if lease is not None:
            lease.release()
        raise

    return PreflightResult(
        runtime_decision=decision,
        projection=projection,
        config_digest=config_digest,
        lease=lease,
        artifact_warnings=artifact_warnings,
    )


def _prepare_cache_once(
    cache_path: Path,
    cache_builder: Callable[[], None],
    *,
    runtime: RuntimeContext,
    timeout_seconds: float,
    lock_ttl_seconds: float,
    poll_seconds: float,
) -> None:
    if cache_path.exists():
        return
    lock = FileLock(
        Path(f"{cache_path}.lock"),
        owner=runtime.attempt.to_dict(),
        timeout_seconds=timeout_seconds,
        ttl_seconds=lock_ttl_seconds,
        poll_seconds=poll_seconds,
    )
    with lock:
        if not cache_path.exists():
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_builder()
            if not cache_path.exists():
                raise CoordinationError(
                    f"cache builder completed without creating {cache_path}"
                )


def _resolve_output_dir(config: Mapping[str, Any]) -> Path:
    value = Path(str(get_path(config, "experiment.output_dir")))
    return value if value.is_absolute() else REPO_ROOT / value
