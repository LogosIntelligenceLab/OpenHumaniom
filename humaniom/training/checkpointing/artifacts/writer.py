"""Run-root and checkpoint-level artifact orchestration."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from humaniom.config.structured import ConfigError, REPO_ROOT, get_path, safe_dump_yaml
from humaniom.checkpointing.artifacts import (
    _copy_artifact_dir,
    _copy_artifact_file,
    _read_artifact_status,
    display_path,
)
from humaniom.contracts.artifacts import MODEL_CODE_MANIFEST, MODEL_CODE_STATUS
from humaniom.training.checkpointing.artifacts.data import (
    write_data_schema_artifacts,
    write_norm_artifacts,
    write_source_config_artifacts,
    write_text_embedding_artifacts,
)
from humaniom.models.checkpointing.dependencies import (
    write_dependency_artifacts,
    write_model_dependency_artifacts,
)
from humaniom.models.checkpointing.portable import (
    check_model_code_targets,
    write_portable_checkpoint_layer,
)
from humaniom.training.checkpointing.artifacts.serving import write_serving_manifest
from humaniom.training.checkpointing.policy import detach_checkpoint_metadata
from humaniom.training.checkpointing.artifacts.architecture import (
    write_architecture_manifests,
)
from humaniom.tasks.execution import TaskArtifactRequirements


def write_preflight_artifacts(
    config: dict[str, Any],
    command: list[str],
    source_config_path: Path | None = None,
    overrides: list[str] | None = None,
    *,
    training_projection: dict[str, Any],
    runtime_decision: dict[str, Any],
) -> None:
    """Write run-root artifacts once from the global-rank-0 preflight."""

    output_dir = REPO_ROOT / str(get_path(config, "experiment.output_dir"))
    output_dir.mkdir(parents=True, exist_ok=True)
    detach_checkpoint_metadata(output_dir)
    written: list[str] = []
    missing: list[str] = []
    warnings: list[str] = []

    (output_dir / "training_config.yaml").write_text(safe_dump_yaml(config), encoding="utf-8")
    written.append("training_config.yaml")
    (output_dir / "training_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    written.append("training_config.json")

    source_entries: list[dict[str, str]] = []
    if source_config_path is not None:
        resolved_source = source_config_path if source_config_path.is_absolute() else REPO_ROOT / source_config_path
        if resolved_source.is_file():
            (output_dir / "source_config.yaml").write_text(
                resolved_source.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            written.append("source_config.yaml")
        else:
            missing.append("source_config.yaml")
            warnings.append(f"source config not found: {display_path(resolved_source)}")
        try:
            source_entries = write_source_config_artifacts(output_dir, source_config_path)
            written.extend(entry["artifact"] for entry in source_entries)
        except (ConfigError, OSError) as exc:
            missing.append("source_configs")
            warnings.append(f"could not write source config artifacts: {exc}")
    (output_dir / "argv.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    written.append("argv.txt")
    (output_dir / "training_projection.json").write_text(
        json.dumps(training_projection, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    written.append("training_projection.json")
    (output_dir / "runtime_decision.json").write_text(
        json.dumps(runtime_decision, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    written.append("runtime_decision.json")

    config_manifest = {
        "version": 1,
        "entry_config": display_path(source_config_path) if source_config_path is not None else None,
        "overrides": list(overrides or []),
        "resolved_config_yaml": "training_config.yaml",
        "resolved_config_json": "training_config.json",
        "argv": "argv.txt",
        "training_projection": "training_projection.json",
        "runtime_decision": "runtime_decision.json",
        "sources": source_entries,
    }
    (output_dir / "config_manifest.json").write_text(
        json.dumps(config_manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    written.append("config_manifest.json")
    architecture_artifacts = write_architecture_manifests(
        config,
        output_dir,
    )
    written.extend(architecture_artifacts.values())

    task_artifacts = _task_artifact_requirements(config)
    norm_artifacts: dict[str, str] = {}
    if task_artifacts.action_state_norm:
        norm_artifacts, norm_missing, norm_warnings = write_norm_artifacts(
            config,
            output_dir,
        )
        written.extend(norm_artifacts.values())
        missing.extend(norm_missing)
        warnings.extend(norm_warnings)
    text_embedding_artifacts: dict[str, str] = {}
    if task_artifacts.text_embedding_cache:
        (
            text_embedding_artifacts,
            text_missing,
            text_warnings,
        ) = write_text_embedding_artifacts(config, output_dir)
        written.extend(text_embedding_artifacts.values())
        missing.extend(text_missing)
        warnings.extend(text_warnings)
    model_dependency_artifacts, model_missing, model_warnings = write_model_dependency_artifacts(
        config,
        output_dir,
    )
    written.extend(model_dependency_artifacts.values())
    missing.extend(model_missing)
    warnings.extend(model_warnings)
    data_artifacts, data_written = write_data_schema_artifacts(config, output_dir)
    written.extend(data_written)
    dependency_artifacts, dependency_written = write_dependency_artifacts(config, output_dir)
    written.extend(dependency_written)
    serving_artifacts: dict[str, str] = {}
    if task_artifacts.serving_manifest:
        serving_artifacts, serving_written = write_serving_manifest(
            config,
            output_dir,
            norm_artifacts=norm_artifacts,
            text_embedding_artifacts=text_embedding_artifacts,
            model_dependency_artifacts=model_dependency_artifacts,
            data_artifacts=data_artifacts,
            dependency_artifacts=dependency_artifacts,
        )
        written.extend(serving_written)

    status = "complete" if not missing else "incomplete"
    artifact_paths = {
        "training_config_yaml": "training_config.yaml",
        "training_config_json": "training_config.json",
        "source_config_yaml": "source_config.yaml",
        "config_manifest": "config_manifest.json",
        "argv": "argv.txt",
        "training_projection": "training_projection.json",
        "runtime_decision": "runtime_decision.json",
        **norm_artifacts,
        **text_embedding_artifacts,
        **model_dependency_artifacts,
        **data_artifacts,
        **dependency_artifacts,
        **serving_artifacts,
        **architecture_artifacts,
    }
    notes = [
        "Written once by global rank 0 inside the canonical training application.",
        "training_projection.json records the typed Trainer inputs used by every rank.",
        "runtime_decision.json records the selected initial model.",
        "Batch schema and DataBuildContext are validation and dump artifacts.",
    ]
    if task_artifacts.action_format:
        notes.append(
            "Action format records layout and configured source mask profiles."
        )
    if task_artifacts.serving_manifest:
        notes.append(
            "Dependency and serving manifests provide checkpoint self-description."
        )
    else:
        notes.append(
            "Serving artifacts are not applicable to this training task."
        )
    artifact_status = {
        "version": 1,
        "status": status,
        "scope": "rank0_preflight_v1",
        "artifacts": artifact_paths,
        "written": sorted(set(written)),
        "missing": sorted(set(missing)),
        "warnings": warnings,
        "notes": notes,
    }
    (output_dir / "artifact_status.json").write_text(
        json.dumps(artifact_status, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

def write_checkpoint_artifacts_from_run_root(checkpoint_dir: Path | str, run_dir: Path | str) -> dict[str, Any]:
    """Mirror run-root P0/P1 artifacts into a checkpoint directory.

    The function is best-effort by design. It writes `artifact_status.json`
    inside the checkpoint even when some source artifacts are missing, allowing
    training to continue while serving/migration tools can see what is absent.
    """

    checkpoint_path = Path(checkpoint_dir)
    run_path = Path(run_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    missing: list[str] = []
    warnings: list[str] = []
    artifact_paths: dict[str, str] = {}
    run_config = _read_json_mapping(run_path / "training_config.json")
    task_artifacts = _task_artifact_requirements(run_config)

    file_specs = {
        "training_config_yaml": "training_config.yaml",
        "training_config_json": "training_config.json",
        "source_config_yaml": "source_config.yaml",
        "config_manifest": "config_manifest.json",
        "argv": "argv.txt",
        "training_projection": "training_projection.json",
        "runtime_decision": "runtime_decision.json",
        "model_manifest": "model_manifest.json",
        "task_manifest": "task_manifest.json",
        "training_manifest": "training_manifest.json",
    }
    if task_artifacts.serving_manifest:
        file_specs["serving_manifest"] = "serving_manifest.json"
    for key, relative_path in file_specs.items():
        _copy_artifact_file(run_path, checkpoint_path, relative_path, key, artifact_paths, written, missing, warnings)

    dir_specs = {
        "source_configs": "source_configs",
        "data_artifacts": "artifacts/data",
        "dependency_artifacts": "artifacts/dependencies",
    }
    if task_artifacts.action_state_norm:
        dir_specs["norm_artifacts"] = "artifacts/norm"
    if (
        task_artifacts.text_embedding_cache
        or task_artifacts.serving_manifest
    ):
        dir_specs["inference_artifacts"] = "artifacts/inference"
    if (run_path / "artifacts/model").is_dir():
        dir_specs["model_artifacts"] = "artifacts/model"
    for key, relative_path in dir_specs.items():
        _copy_artifact_dir(run_path, checkpoint_path, relative_path, key, artifact_paths, written, missing, warnings)

    _copy_artifact_file(
        run_path,
        checkpoint_path,
        "artifact_status.json",
        "run_artifact_status",
        artifact_paths,
        written,
        missing,
        warnings,
        target_relative_path="run_artifact_status.json",
    )
    run_artifact_status = _read_artifact_status(run_path / "artifact_status.json")
    if (checkpoint_path.resolve() != run_path.resolve()
            and run_artifact_status and run_artifact_status.get("status") != "complete"):
        missing.append("run_artifact_status.incomplete")
        warnings.append("run-root artifact_status.json is not complete")

    required = {
        "training_config.yaml",
        "training_config.json",
        "source_config.yaml",
        "argv.txt",
        "training_projection.json",
        "runtime_decision.json",
        "artifacts/data/data_module_summary.json",
        "artifacts/data/data_manifest.json",
        "artifacts/dependencies/manifest.json",
        "artifacts/dependencies/environment.yaml",
        "artifacts/dependencies/python_packages.txt",
        "artifacts/dependencies/code_manifest.json",
        "model_manifest.json",
        "task_manifest.json",
        "training_manifest.json",
        "run_artifact_status.json",
    }
    if task_artifacts.action_format:
        required.update(
            {
                "artifacts/data/action_format.json",
                "artifacts/data/action_format.txt",
            }
        )
    if task_artifacts.action_state_norm:
        required.add("artifacts/norm/manifest.json")
    if task_artifacts.serving_manifest:
        required.update(
            {
                "artifacts/inference/serving_profile.yaml",
                "serving_manifest.json",
            }
        )
    if task_artifacts.text_embedding_cache:
        required.add("artifacts/inference/text_embeddings_manifest.json")
    if task_artifacts.text_embedding_cache and not (
        checkpoint_path / "artifacts/inference/text_embeddings.indexed"
    ).is_dir():
        required.add("artifacts/inference/text_embeddings")
    try:
        model_config = json.loads(
            (checkpoint_path / "config.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        model_config = {}
    package_spec = None
    try:
        from humaniom.models.registry import get_model_provider_for_config

        provider = get_model_provider_for_config(model_config)
        package_spec = provider.portable_package_spec(model_config)
        required.update(package_spec.checkpoint_required_artifacts)
    except (TypeError, ValueError) as exc:
        missing.append("model_provider")
        warnings.append(f"could not resolve checkpoint model provider: {exc}")
    status = "complete"
    artifact_status = {
        "version": 1,
        "status": status,
        "scope": "self_describing_checkpoint_v1",
        "artifacts": artifact_paths,
        "written": sorted(set(written)),
        "missing": sorted(set(missing)),
        "warnings": warnings,
        "source_run_dir": display_path(run_path),
        "notes": [
            "Mirrored from run-root artifacts during Trainer checkpoint save.",
            "Artifact mirroring is warning-only and must not change training numerical behavior.",
        ],
    }
    portable_status: dict[str, Any]
    if not task_artifacts.portable_transformers_layer:
        portable_status = {
            "version": 1,
            "status": "not_applicable",
            "scope": "task_artifact_applicability_v1",
            "written": [],
            "missing": [],
            "warnings": [],
        }
        check_model_code_targets(checkpoint_path, [MODEL_CODE_STATUS])
        (checkpoint_path / MODEL_CODE_STATUS).write_text(
            json.dumps(portable_status, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        artifact_paths["portable_status"] = MODEL_CODE_STATUS
        written.append(MODEL_CODE_STATUS)
    else:
        try:
            portable_status = write_portable_checkpoint_layer(
                checkpoint_path
            )
            artifact_paths["portable_status"] = MODEL_CODE_STATUS
            artifact_paths["portable_code_manifest"] = MODEL_CODE_MANIFEST
            written.extend(
                [
                    MODEL_CODE_STATUS,
                    MODEL_CODE_MANIFEST,
                    "processor_config.json",
                ]
            )
        except Exception as exc:
            portable_status = {
                "version": 1,
                "status": "incomplete",
                "scope": "portable_transformers_checkpoint_v1",
                "written": [],
                "missing": ["portable_checkpoint_layer"],
                "warnings": [str(exc)],
            }
            check_model_code_targets(checkpoint_path, [MODEL_CODE_STATUS])
            (checkpoint_path / MODEL_CODE_STATUS).write_text(
                json.dumps(
                    portable_status,
                    indent=2,
                    sort_keys=False,
                )
                + "\n",
                encoding="utf-8",
            )
            missing.append("portable_checkpoint_layer")
            warnings.append(
                f"could not write portable checkpoint layer: {exc}"
            )
            status = "incomplete"
    # Portable materialization may create family-required Processor files.
    # Validate those paths only after generation and preserve earlier failures.
    missing_required = sorted(
        item for item in required if not (checkpoint_path / item).exists()
    )
    if package_spec is not None:
        for alternatives in package_spec.checkpoint_any_of_artifacts:
            if not any(
                (checkpoint_path / relative).exists()
                for relative in alternatives
            ):
                missing_required.append("one_of:" + "|".join(alternatives))
        missing_required.sort()
    for item in missing_required:
        if item not in missing:
            missing.append(item)
    has_copy_failure = any(item.startswith("copy_failed:") for item in missing)
    has_incomplete_source = "run_artifact_status.incomplete" in missing
    if missing_required or has_copy_failure or has_incomplete_source:
        status = "incomplete"
    artifact_status["status"] = status
    artifact_status["artifacts"] = artifact_paths
    artifact_status["written"] = sorted(set(written))
    artifact_status["missing"] = sorted(set(missing))
    artifact_status["warnings"] = warnings
    artifact_status["portable"] = {
        "status": portable_status.get("status", "incomplete"),
        "status_file": MODEL_CODE_STATUS,
    }
    (checkpoint_path / "artifact_status.json").write_text(
        json.dumps(artifact_status, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return artifact_status


def _task_artifact_requirements(
    config: dict[str, Any],
) -> TaskArtifactRequirements:
    """Resolve applicability without hardcoding a concrete task in training."""

    task_name = str(get_path(config, "task.name", "joint_vlm_video_action"))
    try:
        from humaniom.tasks.registry import task_artifact_requirements

        return task_artifact_requirements(task_name, config)
    except (AttributeError, TypeError, ValueError):
        return TaskArtifactRequirements()


def _read_json_mapping(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}
