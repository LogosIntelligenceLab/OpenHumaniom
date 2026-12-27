"""Canonical application entrypoint for registered humaniom tasks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from humaniom.training.runtime.commands import (
    build_application_command,
    run_local_workers,
    validate_text_cache_settings,
)
from humaniom.training.runtime.coordination import (
    CoordinationError,
    atomic_write_json,
    claim_launch_rank,
)
from humaniom.training.runtime.preflight import (
    PreflightResult,
    run_rank_aware_preflight,
)
from humaniom.training.runtime.context import (
    LaunchAttemptContext,
    RuntimeContext,
    RuntimeContextError,
    TopologySpec,
    snapshot_process_environment,
)
from humaniom.training.runtime.environment import apply_worker_environment
from humaniom.training.runtime.decision import select_runtime_decision
from humaniom.training.runtime.run_logging import install_training_log_tee
from humaniom.training.runtime.startup_report import emit_startup_report
from humaniom.config.structured import ConfigError, REPO_ROOT, get_path
from humaniom.training.config.projection import build_training_projection
from humaniom.training.config.training import (
    training_adapter,
    load_config,
    resolved_config_digest,
    validate_expected_topology,
)


@dataclass(frozen=True)
class ApplicationBootstrap:
    config_path: Path
    overrides: tuple[str, ...]
    config: dict[str, Any]
    runtime: RuntimeContext
    coordination_settings: dict[str, float]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Training YAML config.")
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        help="Override an existing config value with dotted key syntax.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-model", action="store_true", help="Validate prepared bundle weights and model assembly on CPU without training.")
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect the resolved configuration without starting training.",
    )
    parser.add_argument(
        "--print-projection",
        action="store_true",
        help="With --dry-run, print the training projection or bundle plan as JSON.",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=None,
        help="Dry-run topology override. Real runs take this from torchrun.",
    )
    parser.add_argument(
        "--local-world-size",
        type=int,
        default=None,
        help="Dry-run local topology override. Real runs take this from torchrun.",
    )
    parser.add_argument(
        "--nnodes",
        type=int,
        default=None,
        help="Dry-run node count override. Real runs take this from torchrun.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Additional dotted key=value overrides.",
    )
    return parser.parse_args(argv)


def prepare_application_bootstrap(
    args: argparse.Namespace,
    config: dict[str, Any],
    *,
    environment_snapshot: dict[str, str] | None = None,
) -> ApplicationBootstrap:
    """Resolve config and immutable process facts before importing heavy runtime code."""

    snapshot = (
        snapshot_process_environment()
        if environment_snapshot is None
        else dict(environment_snapshot)
    )
    coordination_settings = {
        "timeout_seconds": _snapshot_float(
            snapshot, "HUMANIOM_PREFLIGHT_TIMEOUT_SECONDS", 600.0
        ),
        "poll_seconds": _snapshot_float(
            snapshot, "HUMANIOM_PREFLIGHT_POLL_SECONDS", 0.1
        ),
        "lock_ttl_seconds": _snapshot_float(
            snapshot, "HUMANIOM_PREFLIGHT_LOCK_TTL_SECONDS", 1800.0
        ),
        "lease_ttl_seconds": _snapshot_float(
            snapshot, "HUMANIOM_ACTIVE_RUN_LEASE_TTL_SECONDS", 300.0
        ),
    }
    overrides = tuple([*args.set_overrides, *args.overrides])
    config_path = Path(args.config)
    validate_text_cache_settings(config)

    # runtime.worker_env is output of config resolution. It cannot influence the
    # same config's ${env:...} interpolation because the bootstrap snapshot and
    # config load both happen first.
    apply_worker_environment(config)
    output_dir = _resolved_output_dir(config)
    runtime = RuntimeContext.from_snapshot(snapshot, output_dir=output_dir)
    validate_expected_topology(config, runtime.topology)
    return ApplicationBootstrap(
        config_path=config_path,
        overrides=overrides,
        config=config,
        runtime=runtime,
        coordination_settings=coordination_settings,
    )


def _topology_from_dry_run_args(args: argparse.Namespace) -> TopologySpec:
    world_size = int(args.world_size or os.environ.get("WORLD_SIZE", "1") or 1)
    local_world_size = int(
        args.local_world_size
        or os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("GPUS_PER_NODE", "1"))
        or 1
    )
    nnodes = int(args.nnodes or (world_size // local_world_size))
    return TopologySpec(
        world_size=world_size,
        local_world_size=local_world_size,
        nnodes=nnodes,
    )


def _run_dry_run(args: argparse.Namespace, config: dict[str, Any]) -> int:
    try:
        validate_text_cache_settings(config)
        apply_worker_environment(config)
        topology = _topology_from_dry_run_args(args)
        validate_expected_topology(config, topology)
        config_digest = resolved_config_digest(config)
        decision = select_runtime_decision(
            config,
            config_digest=config_digest,
            attempt_id="dry-run",
            generation=0,
        )
        projection = build_training_projection(config, topology, decision)
    except (ConfigError, RuntimeContextError, ValueError) as exc:
        print(f"training dry-run error: {exc}", file=sys.stderr, flush=True)
        return 2

    if args.print_projection:
        print(json.dumps(projection.to_dict(), indent=2, sort_keys=True))
    else:
        print(
            "training dry-run ok: "
            f"checkpoint_mode={decision.checkpoint_mode} "
            f"selected={decision.selected_checkpoint_path or 'none'} "
            f"global_batch={projection.batch['effective_global']}",
            flush=True,
        )
    return 0


def _run_application(bootstrap: ApplicationBootstrap) -> int:
    application_command = build_application_command(
        bootstrap.config_path,
        bootstrap.overrides,
    )


    def write_artifacts(decision, projection):
        try:
            from humaniom.training.checkpointing.artifacts.writer import write_preflight_artifacts

            write_preflight_artifacts(
                bootstrap.config,
                application_command,
                bootstrap.config_path,
                list(bootstrap.overrides),
                training_projection=projection.to_dict(),
                runtime_decision=decision.to_dict(),
            )
        except Exception as exc:
            warning = f"could not write preflight artifacts: {type(exc).__name__}: {exc}"
            print(f"warning: {warning}", file=sys.stderr, flush=True)
            return [warning]
        return []

    preflight = run_rank_aware_preflight(
        bootstrap.config,
        bootstrap.runtime,
        artifact_writer=write_artifacts,
        **bootstrap.coordination_settings,
    )
    log_session = None
    result = 0
    try:
        try:
            output_dir = _resolved_output_dir(bootstrap.config)
            log_session = install_training_log_tee(output_dir, bootstrap.runtime)
            emit_startup_report(
                bootstrap.config,
                projection=preflight.projection,
                runtime_decision=preflight.runtime_decision,
                runtime=bootstrap.runtime,
                output_dir=output_dir,
                log_path=log_session.path,
            )
            result = _enter_runner(bootstrap, preflight)
        finally:
            preflight.close()
    except BaseException as exc:
        if log_session is not None:
            try:
                log_session.record_exception(exc)
            except Exception as log_error:
                try:
                    os.write(
                        2,
                        (
                            "[training-log-error] failed to persist exception: "
                            f"{type(log_error).__name__}: {log_error}\n"
                        ).encode("utf-8", errors="replace"),
                    )
                except OSError:
                    pass
        raise
    else:
        if log_session is not None:
            log_session.record_success()
        return result
    finally:
        if log_session is not None:
            log_session.close()


def _enter_runner(
    bootstrap: ApplicationBootstrap,
    preflight: PreflightResult,
) -> int:
    from humaniom.tasks.registry import get_task_plugin
    from humaniom.training.runner import train
    from humaniom.training.config.projection import (
        instantiate_training_arguments,
    )
    from humaniom.training.runtime.bootstrap import (
        _bind_cuda_device_for_distributed,
    )

    # TrainingArguments validates bf16 support during construction. Bind the
    # process-local torchrun device first so that validation never relies on
    # implicit CUDA initialization or the default device on another rank.
    requires_cuda = bool(
        preflight.projection.values.get("bf16", False)
        or preflight.projection.values.get("fp16", False)
    )
    _bind_cuda_device_for_distributed(require_cuda=requires_cuda)
    adapter = training_adapter(bootstrap.config)
    if adapter is not None:
        adapter.validate_device(bootstrap.config, bootstrap.runtime.local_rank)
    training_args = instantiate_training_arguments(preflight.projection)
    task = get_task_plugin(training_args.task_name)
    data_config = task.build_data_config(bootstrap.config)
    train(
        training_args=training_args,
        vla_variant_explicit=preflight.projection.vla_variant_explicit,
        data_config=data_config,
        runtime_decision=preflight.runtime_decision,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    snapshot = snapshot_process_environment()
    try:
        # Resolve relative paths from the same root for direct and distributed launches.
        os.chdir(REPO_ROOT)
        config = load_config(Path(args.config), [*args.set_overrides, *args.overrides])
        adapter = training_adapter(config)
        if adapter is not None:
            adapter.validate_launch(args)
            if args.dry_run or args.check_model:
                return adapter.preview(config, args)
            if "RANK" not in snapshot:
                with adapter.local_environment(config) as (env, logs):
                    return run_local_workers(args, env=env, log_dir=logs)
            config = adapter.worker_config(config)
        elif args.check_model:
            raise ConfigError("--check-model requires a prepared bundle config")
        if args.dry_run:
            return _run_dry_run(args, config)
        bootstrap = prepare_application_bootstrap(
            args, config,
            environment_snapshot=snapshot,
        )
    except subprocess.CalledProcessError as exc:
        return int(exc.returncode or 1)
    except (ConfigError, RuntimeContextError) as exc:
        _publish_bootstrap_error(snapshot, exc)
        phase = "dry-run" if args.dry_run else "bootstrap"
        print(f"training {phase} error: {exc}", file=sys.stderr, flush=True)
        return 2

    try:
        try:
            from torch.distributed.elastic.multiprocessing.errors import record
        except ImportError:
            return _run_application(bootstrap)
        return record(_run_application)(bootstrap)
    except (ConfigError, RuntimeContextError, CoordinationError) as exc:
        print(f"training bootstrap error: {exc}", file=sys.stderr, flush=True)
        return 2
    except subprocess.CalledProcessError as exc:
        print(
            f"training bootstrap subprocess failed with exit code {exc.returncode}",
            file=sys.stderr,
            flush=True,
        )
        return int(exc.returncode or 1)


def _resolved_output_dir(config: dict[str, Any]) -> Path:
    path = Path(str(get_path(config, "experiment.output_dir")))
    return path if path.is_absolute() else REPO_ROOT / path


def _snapshot_float(
    snapshot: dict[str, str], name: str, default: float
) -> float:
    value = snapshot.get(name)
    if value is None or str(value).strip() == "":
        return float(default)
    try:
        number = float(value)
    except ValueError as exc:
        raise RuntimeContextError(f"{name} must be numeric, got {value!r}") from exc
    if number <= 0:
        raise RuntimeContextError(f"{name} must be positive, got {number}")
    return number


def _publish_bootstrap_error(
    snapshot: dict[str, str], exc: Exception
) -> None:
    """Best-effort propagation when a rank fails before config consensus."""

    try:
        world_size = int(snapshot.get("WORLD_SIZE", "1") or 1)
        if world_size <= 1:
            return
        control_root = str(
            snapshot.get("HUMANIOM_LAUNCH_CONTROL_ROOT", "") or ""
        ).strip()
        attempt_id = str(
            snapshot.get("HUMANIOM_RUN_ATTEMPT_ID", "")
            or snapshot.get("TORCHELASTIC_RUN_ID", "")
            or ""
        ).strip()
        if not control_root or not attempt_id:
            return
        generation = int(snapshot.get("TORCHELASTIC_RESTART_COUNT", "0") or 0)
        rank = int(snapshot.get("RANK", "0") or 0)
        attempt = LaunchAttemptContext(
            control_root=Path(control_root),
            attempt_id=attempt_id,
            generation=generation,
        )
        claim_id = claim_launch_rank(attempt, rank)
        marker = {
            "schema": "humaniom.launch_marker.v1",
            "attempt_id": attempt.attempt_id,
            "generation": attempt.generation,
            "rank": rank,
            "rank_claim_id": claim_id,
            "stage": "bootstrap",
            "error": f"{type(exc).__name__}: {exc}",
        }
        atomic_write_json(attempt.directory / "bootstrap-error", marker)
    except Exception:
        return


if __name__ == "__main__":
    raise SystemExit(main())
