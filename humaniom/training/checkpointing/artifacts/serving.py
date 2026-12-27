"""Serving-profile packaging and self-describing serving manifest generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from humaniom.config.structured import (
    get_path,
    load_and_validate_serving_profile,
    safe_dump_yaml,
)
from humaniom.checkpointing.artifacts import display_path
from humaniom.contracts.artifacts import SERVING_MANIFEST_SCHEMA
from humaniom.models.registry import get_model_provider


def write_serving_manifest(
    config: dict[str, Any],
    output_dir: Path,
    *,
    norm_artifacts: dict[str, str],
    text_embedding_artifacts: dict[str, str],
    model_dependency_artifacts: dict[str, str],
    data_artifacts: dict[str, str],
    dependency_artifacts: dict[str, str],
) -> tuple[dict[str, str], list[str]]:
    """Write the loader contract consumed by ``Policy.from_pretrained``."""

    manifest_path = output_dir / "serving_manifest.json"
    serving_profile, profile_path = load_and_validate_serving_profile(config)
    profile_artifact = "artifacts/inference/serving_profile.yaml"
    profile_target = output_dir / profile_artifact
    profile_target.parent.mkdir(parents=True, exist_ok=True)
    profile_target.write_text(safe_dump_yaml(serving_profile), encoding="utf-8")
    inference_defaults = _serving_profile_defaults(serving_profile)
    loader_key = get_path(serving_profile, "loader.key")
    adapter_key = get_path(serving_profile, "adapter.key")
    server_defaults = dict(get_path(serving_profile, "server", {}) or {})
    policy_defaults = dict(get_path(serving_profile, "policy", {}) or {})
    policy_thresholds = dict(policy_defaults.get("thresholds", {}) or {})
    model_family = get_path(config, "model.family")
    model_variant = get_path(config, "model.variant")
    model_provider = get_model_provider(model_family)
    requires_text_embeddings = bool(
        model_provider.requires_text_embedding_cache_manifest()
    )
    has_required_serve_artifacts = bool(
        norm_artifacts.get("action_norm")
        and (
            text_embedding_artifacts.get("text_embeddings")
            or not requires_text_embeddings
        )
    )
    model_descriptor = model_provider.descriptor(
        model_variant
    )
    model_dependencies = model_provider.serving_model_dependencies(
        config,
        model_dependency_artifacts,
    )
    model_metadata = {
        "family": model_family,
        "variant": model_variant,
        "capabilities": [
            capability.key
            for capability in model_descriptor.capabilities
        ],
        "vla_variant": get_path(config, "model.vla.variant"),
        **dict(model_provider.serving_model_metadata(config)),
    }
    manifest = {
        "version": 2,
        "schema": SERVING_MANIFEST_SCHEMA,
        "status": "artifact_pending" if has_required_serve_artifacts else "incomplete",
        "loader": {
            "key": loader_key,
        },
        "adapter": {
            "key": adapter_key,
        },
        "model": model_metadata,
        "interface": {
            "video": {
                "height": get_path(config, "data.video.height"),
                "width": get_path(config, "data.video.width"),
                "fps": get_path(config, "data.video.fps"),
                "future_frames": get_path(
                    config, "data.video.future_frames"
                ),
                "num_frames": _video_num_frames(config),
                "multiview_layout": get_path(
                    config, "data.video.multiview_layout"
                ),
            },
            "action": {
                "layout": get_path(config, "data.action.layout"),
                "dim": get_path(config, "model.action_head.max_dim"),
                "future_steps": get_path(config, "data.action.future_steps"),
                "history_steps": get_path(config, "data.action.history_steps"),
                "target_fps": get_path(config, "data.action.target_fps"),
            },
            "state": {
                "enabled": bool(get_path(config, "model.state_input.enabled", False)),
                "required": (
                    bool(get_path(config, "model.state_input.enabled", False))
                    and str(get_path(config, "data.state.missing_policy", "zero_mask")).lower()
                    == "error"
                ),
            },
        },
        "policy": {
            "thresholds": policy_thresholds,
        },
        "artifacts": {
            "norm": {
                "manifest": norm_artifacts.get("norm_manifest"),
                "action": norm_artifacts.get("action_norm"),
                "state": norm_artifacts.get("state_norm"),
            },
            "text_embeddings": {
                "required": requires_text_embeddings,
                "manifest": text_embedding_artifacts.get("text_embeddings_manifest"),
                "path": text_embedding_artifacts.get("text_embeddings"),
            },
            "model_dependencies": model_dependencies,
            "data": {
                "build_context": data_artifacts.get("data_build_context_json"),
                "batch_schema": data_artifacts.get("batch_schema_json"),
                "action_format": data_artifacts.get("action_format_json"),
                "action_format_text": data_artifacts.get("action_format_text"),
                "manifest": data_artifacts.get("data_manifest"),
                "module_summary": data_artifacts.get("data_module_summary"),
            },
            "dependencies": {
                "manifest": dependency_artifacts.get("dependency_manifest"),
                "environment": dependency_artifacts.get("dependency_environment"),
                "python_packages": dependency_artifacts.get("dependency_python_packages"),
                "code_manifest": dependency_artifacts.get("dependency_code_manifest"),
            },
            "configs": {
                "resolved_training": "training_config.yaml",
                "serving_profile": profile_artifact,
                "serving_profile_source": display_path(profile_path) if profile_path is not None else None,
            },
        },
        "inference": {
            "defaults": inference_defaults,
        },
        "server": {
            "defaults": server_defaults,
        },
        "dependencies": {
            "minimum_runtime_version": {
                "python": "3.10",
            },
        },
        "notes": [
            "Serve loaders should treat checkpoint config and artifact manifests as authoritative.",
            "Model-specific overrides require an explicit dangerous-override flag.",
            "The serving profile is packaging metadata and does not change training numerical behavior.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    artifacts = {
        "serving_manifest": "serving_manifest.json",
        "serving_profile": profile_artifact,
    }
    return artifacts, list(artifacts.values())

def _video_num_frames(config: dict[str, Any]) -> int:
    future_frames = int(
        get_path(config, "data.video.future_frames", 10) or 10
    )
    return future_frames + 1

def _serving_profile_defaults(profile: dict[str, Any]) -> dict[str, Any]:
    defaults = {
        key: value
        for key, value in profile.items()
        if key not in {"version", "kind", "model", "loader", "adapter", "server"}
    }
    runtime = dict(defaults.get("runtime", {}) or {})
    runtime.pop("env", None)
    if runtime:
        defaults["runtime"] = runtime
    else:
        defaults.pop("runtime", None)
    artifacts = dict(defaults.get("artifacts", {}) or {})
    norm = dict(artifacts.get("norm", {}) or {})
    norm.pop("path", None)
    norm.pop("fallback_path", None)
    artifacts["norm"] = norm
    text_embeddings = dict(artifacts.get("text_embeddings", {}) or {})
    text_embeddings.pop("path", None)
    text_embeddings.pop("fallback_path", None)
    if text_embeddings:
        artifacts["text_embeddings"] = text_embeddings
    else:
        artifacts.pop("text_embeddings", None)
    artifacts.pop("wan_model", None)
    defaults["artifacts"] = artifacts
    return defaults
