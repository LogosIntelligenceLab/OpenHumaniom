"""Validation and artifact metadata for the Wan video-action data boundary.

Nothing in this module initializes datasets, models, CUDA, or distributed
state. Runtime metadata is derived from the typed data config consumed by the
dataset backend.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import json
from typing import Any

from torch.utils.data import ConcatDataset, Subset

from humaniom.contracts.robot_identity import (
    canonicalize_identity,
    format_unknown_robot_error,
    is_known_robot_name,
    require_robot_embedding_name,
)
from humaniom.data.contracts import (
    BatchSchema,
    DataBuildContext,
    DataPipelineConfig,
    DataSourceConfig,
    video_action_v2_schema,
)
from humaniom.data.config import VideoActionDataConfig
from humaniom.data.config.source import SourceManifest


_REPO_ROOT = Path(__file__).resolve().parents[2]


def data_build_context_from_data_config(data_config: VideoActionDataConfig) -> DataBuildContext:
    """Build the serializable context from the typed runtime data config."""

    data_paths = _string_list(data_config.data_paths)
    if not data_paths:
        data_paths = _string_list(data_config.data_path)
    split_paths = _string_list(data_config.split_jsons)
    if not split_paths:
        split_paths = _string_list(data_config.split_json)

    source = DataSourceConfig(
        config_path=_primary_path(data_paths),
        split_json=_primary_path(split_paths),
        text_embedding_cache=_optional_str(data_config.text_embedding_cache_path),
        action_norm_path=_optional_str(data_config.norm_path),
        state_norm_path=_optional_str(data_config.state_norm_path),
    )
    pipeline = DataPipelineConfig(
        video_backend=_optional_str(data_config.video_backend),
        video_height=_optional_int(data_config.video_height),
        video_width=_optional_int(data_config.video_width),
        video_fps=_optional_float(data_config.video_fps),
        future_video_frames=_optional_int(data_config.future_video_num_frames),
        action_layout=_optional_str(data_config.action_layout),
        action_dim=_optional_int(data_config.max_action_dim),
        future_action_steps=_optional_int(data_config.future_action_steps),
        history_action_steps=_optional_int(data_config.history_action_steps),
        target_action_fps=_optional_float(data_config.target_action_fps),
        state_input_enabled=_as_bool(data_config.state_input_enabled),
        state_required=_as_bool(data_config.require_state_input),
    )
    dataloader = {
        "num_workers": _optional_int(data_config.dataloader_num_workers),
        "persistent_workers": _as_bool(data_config.dataloader_persistent_workers),
        "prefetch_factor": _optional_int(data_config.dataloader_prefetch_factor),
        "pin_memory": _as_bool(data_config.dataloader_pin_memory),
    }
    return DataBuildContext(source=source, pipeline=pipeline, dataloader=dataloader)


def batch_schema_from_data_config(data_config: VideoActionDataConfig) -> BatchSchema:
    """Resolve the current batch schema from typed data configuration."""

    config = {
        "data": {
            "video": {
                "height": data_config.video_height,
                "width": data_config.video_width,
                "future_frames": data_config.future_video_num_frames,
            },
            "action": {
                "future_steps": data_config.future_action_steps,
                "history_steps": data_config.history_action_steps,
            },
            "state": {
                "missing_policy": (
                    "error" if data_config.require_state_input else "zero_mask"
                ),
            },
        },
        "model": {
            "action_head": {
                "max_dim": data_config.max_action_dim,
            },
            "state_input": {
                "enabled": _as_bool(data_config.state_input_enabled),
            },
        },
    }
    return video_action_v2_schema(config)


def validate_data_context_against_batch_schema(context: DataBuildContext, schema: BatchSchema) -> None:
    """Fail on internal data-contract contradictions before Trainer creation."""

    if schema.name != "video_action_v2":
        raise ValueError(f"Unsupported Wan video-action batch schema: {schema.name}")
    required_keys = {field.key for field in schema.fields if field.required}
    missing_contract_keys = {"current_video", "future_video", "future_actions"} - required_keys
    if missing_contract_keys:
        raise ValueError(f"Batch schema is missing required Wan fields: {sorted(missing_contract_keys)}")

    positive_values = {
        "video_height": context.pipeline.video_height,
        "video_width": context.pipeline.video_width,
        "future_video_frames": context.pipeline.future_video_frames,
        "action_dim": context.pipeline.action_dim,
        "future_action_steps": context.pipeline.future_action_steps,
        "target_action_fps": context.pipeline.target_action_fps,
    }
    invalid = {name: value for name, value in positive_values.items() if value is not None and value <= 0}
    if invalid:
        raise ValueError(f"DataBuildContext contains non-positive interface values: {invalid}")
    if context.pipeline.state_required and not context.pipeline.state_input_enabled:
        raise ValueError("state_required=True requires state_input_enabled=True")


def summarize_data_module(
    data_module: Mapping[str, Any],
    context: DataBuildContext,
    schema: BatchSchema,
    required_robot_identities: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Create a JSON-safe DataModule summary without reading dataset samples."""

    summary = {
        "version": 1,
        "schema": "humaniom.data_module_summary.v1",
        "batch_schema": {"name": schema.name, "version": schema.version},
        "train_dataset": _dataset_summary(data_module.get("train_dataset")),
        "eval_dataset": _dataset_summary(data_module.get("eval_dataset")),
        "collator": _class_name(data_module.get("data_collator")),
        "interface": context.pipeline.to_dict(),
        "required_robot_identities": list(required_robot_identities),
    }
    geometries = image_geometries_from_dataset(
        [data_module.get("train_dataset"), data_module.get("eval_dataset")]
    )
    if geometries:
        summary["image_geometries"] = geometries
    return summary


def image_geometries_from_dataset(datasets: Any) -> list[dict]:
    """Record actual leaf geometry through wrappers, without reading samples."""
    from humaniom.contracts.image_geometry import validate_source_image_geometry

    found: dict[str, dict] = {}
    seen: set[int] = set()

    def visit(current: Any) -> None:
        if current is None or id(current) in seen:
            return
        seen.add(id(current))
        geometry = getattr(current, "image_geometry", None)
        if geometry is not None:
            cameras = [{"source_key": camera["source_key"], "output_hw": camera["source_hw"]}
                       for camera in geometry["cameras"]]
            validated = validate_source_image_geometry(geometry, cameras)
            found[json.dumps(validated, sort_keys=True)] = validated
        if isinstance(current, (list, tuple)):
            for child in current:
                visit(child)
        for attr in ("dataset", "lerobot_dataset", "_action_dataset", "_video_dataset"):
            visit(getattr(current, attr, None))
        for attr in ("datasets", "_datasets"):
            for child in getattr(current, attr, None) or ():
                visit(child)
        for source in getattr(current, "sources", None) or ():
            visit(getattr(source, "dataset", None))

    visit(datasets)
    return [found[key] for key in sorted(found)]


def data_manifest_from_data_config(
    data_config: VideoActionDataConfig,
    context: DataBuildContext,
    schema: BatchSchema,
    data_module_summary: Mapping[str, Any],
    required_robot_identities: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Create the data manifest from already-resolved typed metadata."""

    data_paths = _string_list(data_config.data_paths)
    if not data_paths:
        data_paths = _string_list(data_config.data_path)
    split_paths = _string_list(data_config.split_jsons)
    if not split_paths:
        split_paths = _string_list(data_config.split_json)
    text_embedding_path = context.source.text_embedding_cache
    dataset_plan = getattr(data_config, "dataset_plan", None)
    source_sizes = getattr(data_config, "source_sizes", {}) or {}
    if dataset_plan is not None:
        data_paths = [
            str(
                getattr(binding, "manifest_repo_path", None)
                or getattr(binding, "manifest_logical_path", None)
                or binding.manifest_path
            )
            for binding in dataset_plan.sources
            if bool(getattr(binding, "enabled", True))
        ]
        split_paths = [
            str(
                getattr(binding.split, "path_repo_relative", None)
                or getattr(binding.split, "path_logical", None)
                or binding.split.path
            )
            for binding in dataset_plan.sources
            if bool(getattr(binding, "enabled", True))
            and getattr(binding.split, "path", None)
        ]

    manifest = {
        "version": 1,
        "schema": "humaniom.data_manifest.v1",
        "data": {
            "config_paths": data_paths,
            "split_jsons": split_paths,
        },
        "pipeline": context.pipeline.to_dict(),
        "dataloader": dict(context.dataloader),
        "batch_schema": {"name": schema.name, "version": schema.version},
        "text_embeddings": {
            "path": text_embedding_path,
            "exists": _path_exists(text_embedding_path),
        },
        "norm": {
            "action_artifact": "artifacts/norm/action_norm.json",
            "state_artifact": "artifacts/norm/state_norm.json" if context.source.state_norm_path else None,
            "manifest": "artifacts/norm/manifest.json",
        },
        "data_module": {
            "train_dataset": data_module_summary.get("train_dataset"),
            "eval_dataset": data_module_summary.get("eval_dataset"),
            "collator": data_module_summary.get("collator"),
        },
        "identity": {
            "required_robot_identities": list(required_robot_identities),
        },
        "sources": {
            "status": "resolved" if dataset_plan is not None else "not_scanned",
            "items": _source_stats_items(data_module_summary),
        },
        "notes": [
            "The typed data builder records resolved metadata only and does not scan dataset samples.",
            "Source-level repo/robot metadata will be added when the typed data builder owns source construction.",
        ],
    }
    if dataset_plan is not None:
        manifest["dataset_plan"] = {
            "digest": dataset_plan.digest(),
            "resolved": dataset_plan.to_dict(),
            "source_sizes": {
                str(source_id): _video_size_to_dict(size)
                for source_id, size in sorted(source_sizes.items())
            },
        }
        manifest["sampling"] = dataset_plan.sampling.to_dict()
    return manifest


def required_robot_identities_from_dataset(dataset: Any) -> tuple[str, ...]:
    """Collect resolved source identities without reading dataset samples."""

    identities: set[str] = set()
    seen_objects: set[int] = set()

    def visit(current: Any) -> None:
        if current is None or id(current) in seen_objects:
            return
        seen_objects.add(id(current))
        manifest = getattr(current, "data_configs", None)
        if isinstance(manifest, SourceManifest):
            identities.update(required_robot_identities_from_manifest(manifest))
        if isinstance(current, Subset):
            visit(current.dataset)
        elif isinstance(current, ConcatDataset):
            for child in current.datasets:
                visit(child)
        # Indexed multi-source datasets keep the restored runtime datasets
        # behind these private implementation slots instead of attaching
        # them to route descriptors. Descend into them so model-owned robot
        # vocabularies still reflect the actual source manifests.
        for child_attr in (
            "_action_dataset",
            "_video_dataset",
        ):
            visit(getattr(current, child_attr, None))
        for source in getattr(current, "sources", None) or ():
            visit(getattr(source, "dataset", None))
        child = getattr(current, "dataset", None)
        if child is not current:
            visit(child)

    visit(dataset)
    return tuple(sorted(identities))


def required_robot_identities_from_manifest(
    manifest: SourceManifest,
) -> tuple[str, ...]:
    """Resolve canonical robot names declared by a source manifest."""

    identities: set[str] = set()
    for config in manifest.lerobot_datasets:
        name = canonicalize_identity(
            raw_robot_name=config.robot_name,
            tag=config.tag,
            repo_id=config.repo_id,
            source_yaml=getattr(config, "_source_yaml", None),
        )
        _validate_source_robot_identity(config, name)
        embedding_name = (config.meta or {}).get("robot_embedding_name")
        identities.add(
            require_robot_embedding_name(embedding_name)
            if embedding_name is not None
            else str(name)
        )
    return tuple(sorted(identities))


def _validate_source_robot_identity(config: Any, name: str | None) -> None:
    if is_known_robot_name(name):
        return
    raise ValueError(
        format_unknown_robot_error(
            raw_robot_name=getattr(config, "robot_name", None),
            canonical_name=name,
            tag=getattr(config, "tag", None) or getattr(config, "name", None),
            repo_id=getattr(config, "repo_id", None) or getattr(config, "name", None),
            source_yaml=getattr(config, "_source_yaml", None),
            source_type=getattr(config, "source_type", None),
        )
    )


def _dataset_summary(dataset: Any) -> dict[str, Any] | None:
    if dataset is None:
        return None
    summary = {
        "class": _class_name(dataset),
        "samples": _safe_len(dataset),
    }
    source_stats = getattr(dataset, "source_stats", None)
    if source_stats:
        summary["sources"] = [
            {
                "id": str(getattr(source, "source_id", getattr(source, "name", ""))),
                "name": str(getattr(source, "name", "")),
                "samples": int(getattr(source, "length", 0)),
                "split_mode": getattr(source, "split_mode", None),
                "video_size": _video_size_to_dict(
                    getattr(source, "video_size", None)
                ),
            }
            for source in source_stats
        ]
    return summary


def _source_stats_items(data_module_summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    train = data_module_summary.get("train_dataset") or {}
    sources = train.get("sources") if isinstance(train, Mapping) else None
    return [dict(item) for item in sources or []]


def _video_size_to_dict(value: Any) -> dict[str, int] | None:
    if value is None:
        return None
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    if isinstance(value, Mapping):
        if "height" in value and "width" in value:
            return {"height": int(value["height"]), "width": int(value["width"])}
        return None
    height = getattr(value, "height", None)
    width = getattr(value, "width", None)
    if height is None or width is None:
        return None
    return {"height": int(height), "width": int(width)}


def _class_name(value: Any) -> str | None:
    if value is None:
        return None
    cls = value.__class__
    return f"{cls.__module__}.{cls.__qualname__}"


def _safe_len(value: Any) -> int | str:
    try:
        return int(len(value))
    except Exception:
        return "unknown"


def _path_exists(value: str | None) -> bool:
    if not value:
        return False
    path = Path(value)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return path.exists()


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    try:
        return [str(item).strip() for item in value if str(item).strip()]
    except TypeError:
        text = str(value).strip()
        return [text] if text else []


def _primary_path(values: list[str]) -> str | None:
    return values[0] if values else None


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)
