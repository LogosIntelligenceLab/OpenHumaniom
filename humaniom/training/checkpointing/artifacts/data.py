"""Data, norm, text-cache, and schema artifact packaging."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from humaniom.config.structured import collect_config_sources, get_path, safe_dump_yaml
from humaniom.contracts.artifacts import NORM_MANIFEST_SCHEMA, TEXT_EMBEDDINGS_MANIFEST_SCHEMA
from humaniom.data.action.format_summary import (
    build_action_format_artifact,
    render_action_format_text,
)
from humaniom.data.action.norm_compatibility import (
    action_norm_runtime_artifact,
)
from humaniom.data.contracts import (
    data_build_context_from_config,
    video_action_v2_schema,
)
from humaniom.data.text.embeddings import (
    write_composite_indexed_text_embedding_store,
)
from humaniom.data.text.cache_manifest import (
    cache_manifest_path,
)
from humaniom.checkpointing.artifacts import (
    _read_artifact_status,
    display_path,
    resolve_repo_path,
)


def write_source_config_artifacts(output_dir: Path, source_config_path: Path) -> list[dict[str, str]]:
    """Copy the resolved include chain into `output_dir/source_configs`."""

    source_dir = output_dir / "source_configs"
    source_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, str]] = []
    for index, source in enumerate(collect_config_sources(source_config_path)):
        artifact_path = source_dir / f"{index:02d}_{source.name}"
        shutil.copyfile(source, artifact_path)
        entries.append(
            {
                "path": display_path(source),
                "artifact": display_path(artifact_path, base=output_dir),
            }
        )
    return entries

def write_norm_artifacts(config: dict[str, Any], output_dir: Path) -> tuple[dict[str, str], list[str], list[str]]:
    """Copy action/state norm files and write a file manifest."""

    norm_dir = output_dir / "artifacts" / "norm"
    norm_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {"norm_manifest": "artifacts/norm/manifest.json"}
    missing: list[str] = []
    warnings: list[str] = []
    manifest: dict[str, Any] = {
        "version": 1,
        "schema": NORM_MANIFEST_SCHEMA,
        "interface": {
            "action_layout": get_path(config, "data.action.layout"),
            "action_dim": get_path(config, "model.action_head.max_dim"),
            "future_action_steps": get_path(config, "data.action.future_steps"),
            "target_action_fps": get_path(config, "data.action.target_fps"),
        },
        "items": {},
        "missing": missing,
    }
    norm_specs = [
        ("action", "data.norm.action_path", "action_norm.json", True),
        ("state", "data.norm.state_path", "state_norm.json", False),
    ]
    for name, config_path, artifact_name, required in norm_specs:
        configured_path = get_path(config, config_path)
        if not configured_path:
            if (
                name == "action"
                and bool(get_path(config, "data.norm.ignore_missing", False))
            ):
                action_dim = int(
                    get_path(config, "model.action_head.max_dim", 0) or 0
                )
                if action_dim <= 0:
                    missing.append("norm.action")
                    warnings.append(
                        "cannot write identity action norm without a positive action dimension"
                    )
                    continue
                artifact_path = norm_dir / artifact_name
                artifact_path.write_text(
                    json.dumps(
                        {
                            "mean": [0.0] * action_dim,
                            "std": [1.0] * action_dim,
                            "meta": {
                                "normalization": "identity",
                                "reason": "data.norm.ignore_missing=true",
                            },
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                manifest["items"][name] = {
                    "artifact_path": f"artifacts/norm/{artifact_name}",
                    "identity": True,
                }
                artifacts["action_norm"] = f"artifacts/norm/{artifact_name}"
                continue
            if required:
                missing.append(f"norm.{name}")
                warnings.append(f"{name} norm path is unset: {config_path}")
            continue
        source_path = resolve_repo_path(str(configured_path))
        artifact_path = norm_dir / artifact_name
        record: dict[str, Any] = {
            "artifact_path": f"artifacts/norm/{artifact_name}",
        }
        if source_path.is_file():
            if name == "action":
                payload = json.loads(source_path.read_text(encoding="utf-8"))
                artifact_path.write_text(
                    json.dumps(
                        action_norm_runtime_artifact(payload),
                        indent=2,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            else:
                shutil.copyfile(source_path, artifact_path)
            artifacts[f"{name}_norm"] = f"artifacts/norm/{artifact_name}"
        else:
            record["missing"] = True
            missing.append(f"norm.{name}")
            warnings.append(f"{name} norm not found: {display_path(source_path)}")
        manifest["items"][name] = record
    (norm_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return artifacts, missing, warnings


def write_resolved_action_norm_artifact(
    output_dir: Path | str,
    resolution: dict[str, Any],
) -> dict[str, str]:
    """Package the action norm selected after DatasetPlan construction."""

    resolved_path = resolution.get("resolved_path")
    if not resolved_path:
        return {}
    source_path = resolve_repo_path(str(resolved_path))
    if not source_path.is_file():
        raise FileNotFoundError(
            f"resolved action norm not found: {display_path(source_path)}"
        )

    output_path = Path(output_dir)
    norm_dir = output_path / "artifacts" / "norm"
    norm_dir.mkdir(parents=True, exist_ok=True)
    artifact_relative = "artifacts/norm/action_norm.json"
    manifest_relative = "artifacts/norm/manifest.json"
    artifact_path = output_path / artifact_relative
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    runtime_payload = action_norm_runtime_artifact(payload)
    artifact_path.write_text(
        json.dumps(
            runtime_payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    manifest_path = output_path / manifest_relative
    manifest = _read_artifact_status(manifest_path) or {
        "version": 1,
        "schema": NORM_MANIFEST_SCHEMA,
        "interface": {},
        "items": {},
        "missing": [],
    }
    items = dict(manifest.get("items", {}) or {})
    items["action"] = {
        "artifact_path": artifact_relative,
        "resolution": {
            key: resolution[key]
            for key in (
                "status",
                "generation_digest",
                "semantic_validation",
            )
            if resolution.get(key) is not None
        },
    }
    manifest["items"] = items
    manifest["missing"] = [
        item for item in (manifest.get("missing", []) or [])
        if item != "norm.action"
    ]
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    artifacts = {
        "action_norm": artifact_relative,
        "norm_manifest": manifest_relative,
    }
    status_path = output_path / "artifact_status.json"
    status = _read_artifact_status(status_path)
    if status is not None:
        status_artifacts = dict(status.get("artifacts", {}) or {})
        status_artifacts.update(artifacts)
        status["artifacts"] = status_artifacts
        status["written"] = sorted(
            set(status.get("written", []) or []).union(artifacts.values())
        )
        status["missing"] = [
            item for item in (status.get("missing", []) or [])
            if item != "norm.action"
        ]
        status["warnings"] = [
            warning
            for warning in (status.get("warnings", []) or [])
            if not str(warning).startswith(
                ("action norm path is unset", "action norm not found")
            )
        ]
        status["status"] = (
            "complete" if not status["missing"] else "incomplete"
        )
        notes = list(status.get("notes", []) or [])
        note = (
            "Phase 2 packaged the action norm selected after exact "
            "DatasetPlan train-pool resolution."
        )
        if note not in notes:
            notes.append(note)
        status["notes"] = notes
        status_path.write_text(
            json.dumps(status, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )

    serving_path = output_path / "serving_manifest.json"
    serving_manifest = _read_artifact_status(serving_path)
    if serving_manifest is not None:
        serving_artifacts = dict(serving_manifest.get("artifacts", {}) or {})
        norm_group = dict(serving_artifacts.get("norm", {}) or {})
        norm_group["manifest"] = manifest_relative
        norm_group["action"] = artifact_relative
        serving_artifacts["norm"] = norm_group
        serving_manifest["artifacts"] = serving_artifacts
        text_path = (serving_artifacts.get("text_embeddings") or {}).get("path")
        if text_path:
            serving_manifest["status"] = "artifact_pending"
        serving_path.write_text(
            json.dumps(serving_manifest, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
    return artifacts


def write_text_embedding_artifacts(
    config: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Package the task text embedding cache required by the serve policy."""

    inference_dir = output_dir / "artifacts" / "inference"
    inference_dir.mkdir(parents=True, exist_ok=True)
    artifact_relative = "artifacts/inference/text_embeddings.indexed"
    manifest_relative = "artifacts/inference/text_embeddings_manifest.json"
    artifacts = {"text_embeddings_manifest": manifest_relative}
    missing: list[str] = []
    warnings: list[str] = []
    portable_config = (
        get_path(config, "serving.portable_text_embeddings", {}) or {}
    )
    configured_paths = list(portable_config.get("paths", []) or [])
    portable_path = portable_config.get("path")
    if not configured_paths and portable_path:
        configured_paths = [portable_path]
    source_kind = "serving.portable_text_embeddings"
    if not configured_paths and bool(
        portable_config.get("use_training_cache", True)
    ):
        configured_paths = get_path(config, "data.text_embeddings.paths", []) or []
        if not configured_paths:
            configured_path = get_path(config, "data.text_embeddings.path")
            configured_paths = [configured_path] if configured_path else []
        source_kind = "data.text_embeddings"
    configured_paths = [
        str(path).strip() for path in configured_paths if str(path).strip()
    ]
    manifest: dict[str, Any] = {
        "version": 1,
        "schema": TEXT_EMBEDDINGS_MANIFEST_SCHEMA,
        "source_path": None,
        "source_paths": [],
        "source_kind": source_kind,
        "artifact_path": artifact_relative,
        "format": "indexed",
        "duplicate_policy": "first_source_wins",
    }
    if configured_paths:
        source_paths = [resolve_repo_path(path) for path in configured_paths]
        manifest["source_path"] = display_path(source_paths[0])
        manifest["source_paths"] = [display_path(path) for path in source_paths]
        _record_text_embedding_provenance(
            config,
            manifest=manifest,
            source_paths=source_paths,
            missing=missing,
            warnings=warnings,
        )
        absent_sources = [path for path in source_paths if not path.exists()]
        for source_path in absent_sources:
            warnings.append(
                f"text embedding cache not found: {display_path(source_path)}"
            )
        if absent_sources:
            missing.append("inference.text_embeddings")
        else:
            from humaniom.data.text.embeddings import detect_text_embedding_store_format

            for path in source_paths:
                detect_text_embedding_store_format(str(path))
            target_path = output_dir / artifact_relative
            if len(source_paths) > 1:
                manifest["entry_count"] = write_composite_indexed_text_embedding_store(
                    target_path, source_paths, overwrite=True,
                )
            else:
                if target_path.exists():
                    shutil.rmtree(target_path)
                shutil.copytree(source_paths[0], target_path)
            manifest["files"] = {
                name: {"bytes": (target_path / name).stat().st_size}
                for name in ("meta.json", "index.jsonl", "data.bin")
            }
            artifacts["text_embeddings"] = artifact_relative
    else:
        missing.append("inference.text_embeddings")
        if bool(portable_config.get("use_training_cache", True)):
            warnings.append(
                "text embedding cache path is unset: "
                "serving.portable_text_embeddings.path|paths or "
                "data.text_embeddings.path|paths"
            )
        else:
            warnings.append(
                "portable text embedding cache is unset and training-cache "
                "packaging is disabled: "
                "serving.portable_text_embeddings.path|paths"
            )
    (output_dir / manifest_relative).write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return artifacts, missing, warnings


def _record_text_embedding_provenance(
    config: dict[str, Any],
    *,
    manifest: dict[str, Any],
    source_paths: list[Path],
    missing: list[str],
    warnings: list[str],
) -> None:
    """Attach producer manifests and enforce the family text-cache contract."""

    from humaniom.models.registry import get_model_provider

    provider = get_model_provider(str(get_path(config, "model.family")))
    requires_manifest = (
        provider.requires_text_embedding_cache_manifest()
    )
    expected_dim = int(
        get_path(config, "data.text_embeddings.dim", 0) or 0
    )
    records: list[dict[str, Any]] = []
    for source_path in source_paths:
        producer_manifest_path = cache_manifest_path(source_path)
        if not producer_manifest_path.is_file():
            if requires_manifest:
                warnings.append(
                    f"{provider.family} text embedding cache requires a "
                    "producer manifest: "
                    f"{display_path(source_path)}"
                )
            continue
        try:
            producer_manifest = json.loads(
                producer_manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(
                "text embedding producer manifest is invalid for "
                f"{display_path(source_path)}: {exc}"
            )
            continue
        if not isinstance(producer_manifest, dict):
            warnings.append(
                "text embedding producer manifest must be a JSON object for "
                f"{display_path(source_path)}"
            )
            continue
        records.append(
            {
                "source_path": display_path(source_path),
                "producer": producer_manifest,
            }
        )
        if requires_manifest:
            errors = provider.validate_text_embedding_cache_manifest(
                producer_manifest,
                expected_dim=expected_dim,
            )
            warnings.extend(
                f"{provider.family} text embedding cache "
                f"{display_path(source_path)}: {error}"
                for error in errors
            )
            if errors and "inference.text_embeddings_provenance" not in missing:
                missing.append("inference.text_embeddings_provenance")

    if len(records) == 1:
        manifest["producer"] = records[0]["producer"]
    elif records:
        manifest["producers"] = records

    if not requires_manifest:
        return
    if len(records) != len(source_paths):
        if "inference.text_embeddings_provenance" not in missing:
            missing.append("inference.text_embeddings_provenance")
        return
    contracts = {
        json.dumps(
            {
                "encoder": record["producer"].get("encoder"),
                "tokenizer": record["producer"].get("tokenizer"),
                "embedding": {
                    key: value
                    for key, value in dict(
                        record["producer"].get("embedding", {}) or {}
                    ).items()
                    if key != "task_count"
                },
                "fingerprint": record["producer"].get("fingerprint"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        for record in records
    }
    if len(contracts) > 1:
        if "inference.text_embeddings_provenance" not in missing:
            missing.append("inference.text_embeddings_provenance")
        warnings.append(
            f"{provider.family} text embedding caches must use one identical producer "
            "contract"
        )

def write_data_schema_artifacts(config: dict[str, Any], output_dir: Path) -> tuple[dict[str, str], list[str]]:
    """Dump task-applicable data context and batch-schema artifacts."""

    data_dir = output_dir / "artifacts" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    from humaniom.tasks.registry import get_task_plugin, task_artifact_requirements

    task_plugin = get_task_plugin(str(get_path(config, "task.name")))
    requirements = task_artifact_requirements(task_plugin.name, config)
    schema_builder = getattr(task_plugin, "data_schema_artifacts", None)
    if schema_builder is not None:
        data_build_context, batch_schema = schema_builder(config)
    elif requirements.data_artifact_profile == "video_action":
        data_build_context = data_build_context_from_config(config).to_dict()
        batch_schema = video_action_v2_schema(config).to_dict()
    elif requirements.data_artifact_profile == "joint_vlm_video_action":
        from humaniom.data.contracts import (
            joint_vlm_video_action_v1_schema,
        )

        data_build_context = data_build_context_from_config(config).to_dict()
        batch_schema = joint_vlm_video_action_v1_schema(config).to_dict()
    else:
        raise ValueError(
            "Unknown task data artifact profile: "
            f"{requirements.data_artifact_profile!r}"
        )

    context_json = data_dir / "data_build_context.json"
    context_yaml = data_dir / "data_build_context.yaml"
    schema_json = data_dir / "batch_schema.json"
    schema_yaml = data_dir / "batch_schema.yaml"
    context_json.write_text(json.dumps(data_build_context, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    context_yaml.write_text(safe_dump_yaml(data_build_context), encoding="utf-8")
    schema_json.write_text(json.dumps(batch_schema, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    schema_yaml.write_text(safe_dump_yaml(batch_schema), encoding="utf-8")

    artifacts = {
        "data_build_context_json": "artifacts/data/data_build_context.json",
        "data_build_context_yaml": "artifacts/data/data_build_context.yaml",
        "batch_schema_json": "artifacts/data/batch_schema.json",
        "batch_schema_yaml": "artifacts/data/batch_schema.yaml",
    }
    if requirements.action_format:
        action_format = build_action_format_artifact(config)
        action_format_json = data_dir / "action_format.json"
        action_format_text = data_dir / "action_format.txt"
        action_format_json.write_text(
            json.dumps(
                action_format,
                indent=2,
                sort_keys=False,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        action_format_text.write_text(
            render_action_format_text(action_format) + "\n",
            encoding="utf-8",
        )
        artifacts.update(
            {
                "action_format_json": (
                    "artifacts/data/action_format.json"
                ),
                "action_format_text": (
                    "artifacts/data/action_format.txt"
                ),
            }
        )
    return artifacts, list(artifacts.values())

def write_data_module_runtime_artifacts(
    output_dir: Path | str,
    data_module_summary: dict[str, Any],
    data_manifest: dict[str, Any],
    resolved_data_plan: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Write Phase 2 DataModule metadata after dataset construction.

    The payloads must already be JSON-safe and must not require reading dataset
    samples. This function updates existing launch/serving manifests when they
    are present and remains usable for direct entrypoint launches.
    """

    output_path = Path(output_dir)
    data_dir = output_path / "artifacts" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    summary_relative = "artifacts/data/data_module_summary.json"
    manifest_relative = "artifacts/data/data_manifest.json"
    (output_path / summary_relative).write_text(
        json.dumps(data_module_summary, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    (output_path / manifest_relative).write_text(
        json.dumps(data_manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    artifacts = {
        "data_module_summary": summary_relative,
        "data_manifest": manifest_relative,
    }
    runtime_batch_schema = data_manifest.get("batch_schema")
    if isinstance(runtime_batch_schema, dict):
        schema_json_relative = "artifacts/data/batch_schema.json"
        schema_yaml_relative = "artifacts/data/batch_schema.yaml"
        (output_path / schema_json_relative).write_text(
            json.dumps(runtime_batch_schema, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        (output_path / schema_yaml_relative).write_text(
            safe_dump_yaml(runtime_batch_schema),
            encoding="utf-8",
        )
        artifacts.update(
            {
                "batch_schema_json": schema_json_relative,
                "batch_schema_yaml": schema_yaml_relative,
            }
        )
    if resolved_data_plan is not None:
        artifacts.update(
            _write_resolved_data_plan_artifacts(
                output_path,
                resolved_data_plan,
            )
        )

    status_path = output_path / "artifact_status.json"
    status = _read_artifact_status(status_path)
    if status is None:
        status = {
            "version": 1,
            "status": "incomplete",
            "scope": "phase2_runtime_data",
            "artifacts": {},
            "written": [],
            "missing": ["launch_artifact_status"],
            "warnings": ["Launch artifact_status.json was missing before DataModule artifacts were written."],
            "notes": [],
        }
    status_artifacts = dict(status.get("artifacts", {}) or {})
    status_artifacts.update(artifacts)
    status["artifacts"] = status_artifacts
    status["written"] = sorted(set(status.get("written", []) or []).union(artifacts.values()))
    notes = list(status.get("notes", []) or [])
    runtime_note = (
        "Phase 2 DataModule summary, data manifest, and runtime-resolved batch "
        "schema were written after dataset construction."
        if isinstance(runtime_batch_schema, dict)
        else "Phase 2 DataModule summary and data manifest were written after dataset construction."
    )
    if runtime_note not in notes:
        notes.append(runtime_note)
    if resolved_data_plan is not None:
        resolved_note = (
            "The resolved DatasetPlan records semantic pool, video, shape-bucket, "
            "fixed-batch, and finite sampling identities."
        )
        if resolved_note not in notes:
            notes.append(resolved_note)
    status["notes"] = notes
    status_path.write_text(json.dumps(status, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    serving_path = output_path / "serving_manifest.json"
    serving_manifest = _read_artifact_status(serving_path)
    if serving_manifest is not None:
        serving_artifacts = dict(serving_manifest.get("artifacts", {}) or {})
        data_group = dict(serving_artifacts.get("data", {}) or {})
        data_group.update(
            {
                "manifest": manifest_relative,
                "module_summary": summary_relative,
            }
        )
        if artifacts.get("batch_schema_json"):
            data_group["batch_schema"] = artifacts["batch_schema_json"]
        if artifacts.get("resolved_data_plan"):
            data_group["resolved_plan"] = artifacts["resolved_data_plan"]
        serving_artifacts["data"] = data_group
        serving_manifest["artifacts"] = serving_artifacts
        if serving_manifest.get("status") == "artifact_pending":
            serving_manifest["status"] = "ready"
        serving_path.write_text(
            json.dumps(serving_manifest, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
    return artifacts


def _write_resolved_data_plan_artifacts(
    output_path: Path,
    artifact: dict[str, Any],
) -> dict[str, str]:
    """Write the canonical ResolvedDataPlan and focused audit projections."""

    data_dir = output_path / "artifacts" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    resolved = dict(artifact.get("resolved") or {})
    train_pool = dict(resolved.get("train_pool") or {})
    eval_pool = dict(resolved.get("eval_pool") or {})
    text_coverage = dict(resolved.get("text_coverage") or {})
    text_producer = dict(resolved.get("text_embedding_producer") or {})
    video_pipeline = dict(resolved.get("video_pipeline") or {})
    sampling = dict(resolved.get("sampling") or {})

    json_payloads = {
        "resolved_data_plan.json": artifact,
        "dataset_plan.json": resolved.get("source_plan") or {},
        "split_summary.json": resolved.get("split_summary") or {},
        "text_coverage_summary.json": {
            "coverage": text_coverage,
            "producer": text_producer,
        },
        "video_resolution_summary.json": video_pipeline,
        "shape_bucket_summary.json": resolved.get("shape_buckets") or {},
        "batch_plan.json": resolved.get("fixed_batch_plan") or {},
        "sampling_summary.json": sampling,
    }
    for name, payload in json_payloads.items():
        (data_dir / name).write_text(
            json.dumps(
                payload,
                indent=2,
                sort_keys=False,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

    # The resolved plan can be hundreds of megabytes. Stream the safe
    # libyaml representation when available and preserve the portable fallback.
    try:
        import yaml
    except ImportError:
        yaml = None

    resolved_yaml = data_dir / "dataset_plan.resolved.yaml"
    c_safe_dumper = getattr(yaml, "CSafeDumper", None)
    if c_safe_dumper is None:
        resolved_yaml.write_text(safe_dump_yaml(artifact), encoding="utf-8")
    else:
        with resolved_yaml.open("w", encoding="utf-8") as stream:
            yaml.dump(artifact, stream=stream, Dumper=c_safe_dumper, sort_keys=False, allow_unicode=False)
    (data_dir / "dataset_plan.source.yaml").write_text(
        safe_dump_yaml(resolved.get("source_plan") or {}),
        encoding="utf-8",
    )
    digest_values = {
        "dataset_plan.digest": artifact.get("dataset_plan_digest"),
        "train_pool.digest": train_pool.get("digest"),
        "eval_pool.digest": eval_pool.get("digest"),
        "text_coverage.digest": text_coverage.get("digest"),
        "video_pipeline.digest": video_pipeline.get("digest"),
        "sampling.digest": sampling.get("digest"),
    }
    for name, value in digest_values.items():
        (data_dir / name).write_text(str(value or "") + "\n", encoding="utf-8")

    names = [
        *json_payloads,
        "dataset_plan.resolved.yaml",
        "dataset_plan.source.yaml",
        *digest_values,
    ]
    return {
        _resolved_data_plan_artifact_key(name): f"artifacts/data/{name}"
        for name in names
    }


def _resolved_data_plan_artifact_key(name: str) -> str:
    mapping = {
        "resolved_data_plan.json": "resolved_data_plan",
        "dataset_plan.json": "dataset_plan_json",
        "dataset_plan.resolved.yaml": "dataset_plan_resolved_yaml",
        "dataset_plan.source.yaml": "dataset_plan_source_yaml",
        "dataset_plan.digest": "dataset_plan_digest",
        "train_pool.digest": "train_pool_digest",
        "eval_pool.digest": "eval_pool_digest",
        "text_coverage.digest": "text_coverage_digest",
        "video_pipeline.digest": "video_pipeline_digest",
        "sampling.digest": "sampling_digest",
        "sampling_summary.json": "sampling_summary",
        "split_summary.json": "split_summary",
        "text_coverage_summary.json": "text_coverage_summary",
        "video_resolution_summary.json": "video_resolution_summary",
        "shape_bucket_summary.json": "shape_bucket_summary",
        "batch_plan.json": "batch_plan",
    }
    return mapping[name]
