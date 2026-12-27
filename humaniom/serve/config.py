"""Typed inference config and checkpoint-default resolution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from humaniom.config.structured import ConfigError, REPO_ROOT, get_path, load_structured_config
from humaniom.contracts.video_action import reasoner_image_keys

from .artifacts import CheckpointPackage, indexed_text_embedding_files


_DANGEROUS_PATHS = (
    "loader.key",
    "adapter.key",
    "artifacts.norm.path",
    "artifacts.text_embeddings.path",
    "policy.checkpoint_action_layout",
    "policy.action_dim",
    "policy.model_action_layout",
    "image.mapping",
    "image.order",
    "reasoner.image_keys",
)
_FORBIDDEN_ROBOT_OVERRIDES = (
    "model.robot_identity",
    "model.generator_config.robot_identity",
    "identity.robot_identity",
    "policy.robot_identity",
)


@dataclass(frozen=True)
class ServerSettings:
    """Generic websocket server settings."""

    host: str = "0.0.0.0"
    port: int = 10097
    protocol: str = "policy_envelope_v1"
    send_initial_metadata: bool = True
    image_decode_mode: str = "rgb"


@dataclass(frozen=True)
class ResolvedInferenceConfig:
    """Loader-neutral inference settings after checkpoint and YAML resolution."""

    package: CheckpointPackage
    runtime_key: str
    loader_key: str | None
    adapter_key: str | None
    device: str
    seed: int
    environment: dict[str, str]
    server: ServerSettings
    settings: dict[str, Any]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    source_config: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": {
                "path": str(self.package.root),
                "self_describing": self.package.is_self_describing,
            },
            "loader": {"key": self.loader_key} if self.loader_key is not None else {},
            "adapter": {"key": self.adapter_key} if self.adapter_key is not None else {},
            "runtime": {
                "key": self.runtime_key,
                "device": self.device,
                "seed": self.seed,
                "env": dict(self.environment),
            },
            "server": {
                "host": self.server.host,
                "port": self.server.port,
                "protocol": self.server.protocol,
                "send_initial_metadata": self.server.send_initial_metadata,
                "image_decode_mode": self.server.image_decode_mode,
            },
            **deepcopy(self.settings),
            "warnings": list(self.warnings),
        }


def load_inference_config(path: Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load and validate an inference YAML with include and dotlist support."""

    config = load_structured_config(path, list(overrides or []))
    if str(config.get("kind", "")).strip() != "inference":
        raise ConfigError("kind must be inference")
    return config


def resolve_inference_config(
    *,
    model_path: str | Path | None,
    config: dict[str, Any] | None = None,
    config_path: Path | None = None,
    checkpoint: str | None = None,
    runtime_key: str | None = None,
    device: str | None = None,
    host: str | None = None,
    port: int | None = None,
    allow_dangerous_overrides: bool = False,
) -> ResolvedInferenceConfig:
    """Merge checkpoint defaults, inference YAML, and generic CLI overrides."""

    user_config = deepcopy(config or {})
    configured_model = get_path(user_config, "model.path")
    selected_model = model_path or configured_model
    if not selected_model:
        raise ConfigError("model.path or --model is required")
    checkpoint_selector = checkpoint or get_path(user_config, "model.checkpoint", "auto")
    package = CheckpointPackage.from_pretrained(selected_model, checkpoint=str(checkpoint_selector))
    forbidden_robot_overrides = [
        path
        for path in _FORBIDDEN_ROBOT_OVERRIDES
        if get_path(user_config, path) is not None
    ]
    if forbidden_robot_overrides:
        raise ConfigError(
            "Inference config cannot override checkpoint robot identity: "
            + ", ".join(forbidden_robot_overrides)
        )
    package.validate_robot_identity()
    package.validate_interface()
    manifest_config = _manifest_defaults(package)
    selected_runtime = _select_runtime_key(manifest_config, user_config, cli_runtime=runtime_key)
    merged = _deep_merge(manifest_config, user_config)
    if "reasoner" in merged:
        try:
            reasoner_image_keys(merged["reasoner"])
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    _apply_runtime_override(merged, selected_runtime)
    runtime_device = str(device or get_path(merged, "runtime.device", "cuda"))
    seed_value = get_path(merged, "runtime.seed", 42)
    runtime_seed = 42 if seed_value is None else int(seed_value)
    environment = {
        str(key): str(value)
        for key, value in (get_path(merged, "runtime.env", {}) or {}).items()
        if value is not None
    }
    if selected_runtime != "policy_websocket":
        raise ConfigError(f"Unsupported serving runtime {selected_runtime!r}")
    server = _resolve_server_settings(merged, host=host, port=port)

    for group in ("norm", "text_embeddings"):
        if "fallback_path" in (get_path(merged, f"artifacts.{group}") or {}):
            raise ConfigError(f"Unsupported artifacts.{group}.fallback_path. Package the artifact with the checkpoint.")
    packaged_action_norm = package.action_norm_path()
    packaged_text_embeddings = package.text_embeddings_path()
    dangerous_conflicts = _dangerous_conflicts(manifest_config, user_config)
    if get_path(user_config, "artifacts.norm.path") is not None and packaged_action_norm is not None:
        dangerous_conflicts.append("artifacts.norm.path")
    if get_path(user_config, "artifacts.text_embeddings.path") is not None and packaged_text_embeddings is not None:
        dangerous_conflicts.append("artifacts.text_embeddings.path")
    dangerous_conflicts = sorted(set(dangerous_conflicts))
    if package.is_self_describing and dangerous_conflicts and not allow_dangerous_overrides:
        raise ConfigError(
            "Dangerous inference override(s) differ from checkpoint defaults: "
            + ", ".join(dangerous_conflicts)
            + ". Pass --allow-dangerous-overrides only for an intentional, logged override."
        )

    _apply_atomic_overrides(merged, user_config)
    _resolve_checkpoint_action_mask(package, merged)
    text_missing_policy = str(
        get_path(merged, "text_embeddings.missing_policy", "error") or "error"
    ).strip().lower()
    if text_missing_policy != "error" or get_path(merged, "text_embeddings.encoder"):
        raise ConfigError("Only precomputed text embeddings are supported")
    merged.setdefault("text_embeddings", {})["missing_policy"] = text_missing_policy
    loader_key = get_path(merged, "loader.key") or package.loader_key
    adapter_key = get_path(merged, "adapter.key") or package.adapter_key
    if not loader_key:
        raise ConfigError("policy_websocket runtime requires loader.key")
    if not adapter_key:
        raise ConfigError("policy_websocket runtime requires adapter.key")
    loader_key = str(loader_key)
    adapter_key = str(adapter_key)

    action_norm = packaged_action_norm
    explicit_norm = _explicit_artifact_path(get_path(merged, "artifacts.norm.path"))
    if explicit_norm is not None:
        action_norm = explicit_norm
    if action_norm is None:
        raise ConfigError("Action norm is unavailable. Package artifacts/norm/action_norm.json with the checkpoint.")

    text_embeddings = packaged_text_embeddings
    explicit_text = _explicit_artifact_path(get_path(merged, "artifacts.text_embeddings.path"), indexed_text=True)
    if explicit_text is not None:
        text_embeddings = explicit_text
    text_embeddings_required = get_path(
        package.serving_manifest,
        "artifacts.text_embeddings.required",
        get_path(merged, "artifacts.text_embeddings.required", True),
    )
    if text_embeddings is None and bool(text_embeddings_required):
        raise ConfigError("Text embeddings are unavailable. Package the required inference cache with the checkpoint.")

    merged.setdefault("artifacts", {})
    merged["artifacts"].setdefault("norm", {})
    merged["artifacts"]["norm"]["resolved_path"] = str(action_norm)
    merged["artifacts"].setdefault("text_embeddings", {})
    if text_embeddings is not None:
        merged["artifacts"]["text_embeddings"]["resolved_path"] = str(text_embeddings)

    settings = _settings_without_control_sections(merged)
    warnings = list(package.warnings)
    if dangerous_conflicts and allow_dangerous_overrides:
        warnings.append(
            "dangerous overrides enabled: " + ", ".join(dangerous_conflicts)
        )
    return ResolvedInferenceConfig(
        package=package,
        runtime_key=selected_runtime,
        loader_key=loader_key,
        adapter_key=adapter_key,
        device=runtime_device,
        seed=runtime_seed,
        environment=environment,
        server=server,
        settings=settings,
        warnings=tuple(warnings),
        source_config=config_path,
    )


def _manifest_defaults(package: CheckpointPackage) -> dict[str, Any]:
    if not package.serving_manifest:
        return {}
    defaults = package.inference_defaults()
    resolved: dict[str, Any] = deepcopy(defaults)
    if package.loader_key:
        resolved.setdefault("loader", {})["key"] = package.loader_key
    if package.adapter_key:
        resolved.setdefault("adapter", {})["key"] = package.adapter_key
    server_defaults = package.server_defaults()
    if server_defaults:
        resolved["server"] = _deep_merge(resolved.get("server", {}), server_defaults)
    return resolved


def _select_runtime_key(
    manifest_config: dict[str, Any],
    user_config: dict[str, Any],
    *,
    cli_runtime: str | None = None,
) -> str:
    if cli_runtime is not None:
        parsed_cli_runtime = _normalize_runtime_key(cli_runtime)
        if parsed_cli_runtime != "auto":
            return parsed_cli_runtime
    explicit_runtime = get_path(user_config, "runtime.key")
    if explicit_runtime is not None:
        parsed_explicit_runtime = _normalize_runtime_key(explicit_runtime)
        if parsed_explicit_runtime != "auto":
            return parsed_explicit_runtime
    manifest_runtime = get_path(manifest_config, "runtime.key")
    if manifest_runtime is not None:
        return _normalize_runtime_key(manifest_runtime)
    return "policy_websocket"


def _normalize_runtime_key(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_")


def _apply_runtime_override(config: dict[str, Any], runtime_key: str) -> None:
    runtime = config.setdefault("runtime", {})
    runtime["key"] = runtime_key


def _resolve_server_settings(
    merged: dict[str, Any],
    *,
    host: str | None,
    port: int | None,
) -> ServerSettings:
    server_port = int(port if port is not None else get_path(merged, "server.port", 10097))
    if not 1 <= server_port <= 65535:
        raise ConfigError(f"server.port must be in [1, 65535], got {server_port}")
    if "image_decode_color" in (merged.get("server") or {}) or get_path(merged, "server.image_decode_mode", "rgb") != "rgb":
        raise ConfigError("Use server.image_decode_mode=rgb for camera decoding")
    server_protocol = str(
        get_path(merged, "server.protocol", ServerSettings.protocol)
    ).strip().lower()
    if server_protocol != ServerSettings.protocol:
        raise ConfigError(
            f"server.protocol must be {ServerSettings.protocol}, "
            f"got {server_protocol!r}"
        )
    server = ServerSettings(
        host=str(host or get_path(merged, "server.host", "0.0.0.0")),
        port=server_port,
        protocol=server_protocol,
        send_initial_metadata=_as_bool(get_path(merged, "server.send_initial_metadata", True)),
        image_decode_mode=str(get_path(merged, "server.image_decode_mode", "rgb")),
    )
    return server


def _settings_without_control_sections(merged: dict[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(value)
        for key, value in merged.items()
        if key not in {"version", "kind", "model", "loader", "adapter", "runtime", "server"}
    }


def _resolve_checkpoint_action_mask(
    package: CheckpointPackage,
    merged: dict[str, Any],
) -> None:
    source_id = get_path(merged, "policy.action_mask.source_id")
    profile = get_path(merged, "policy.action_mask.profile")
    if source_id is None and profile is None:
        return
    if source_id is None:
        raise ConfigError(
            "policy.action_mask.profile requires policy.action_mask.source_id"
        )

    contract = package.resolve_action_mask_contract(
        source_id=str(source_id),
        profile=None if profile is None else str(profile),
    )
    layout = dict(contract.get("layout") or {})
    checkpoint_layout = get_path(merged, "policy.checkpoint_action_layout")
    if checkpoint_layout is not None and str(checkpoint_layout) != str(
        layout.get("name")
    ):
        raise ConfigError(
            "Checkpoint action-mask layout disagrees with inference policy: "
            f"artifact={layout.get('name')!r} policy={checkpoint_layout!r}"
        )

    active_dimensions = [
        {
            "start": int(item["start"]),
            "stop": int(item["stop"]),
        }
        for item in contract["active_dimensions"]
    ]
    active_count = sum(
        item["stop"] - item["start"] for item in active_dimensions
    )
    compact = ",".join(
        f"{item['start']}:{item['stop']}" for item in active_dimensions
    )
    action_mask = merged.setdefault("policy", {}).setdefault(
        "action_mask",
        {},
    )
    action_mask.update(
        {
            "resolved_source_id": str(contract["source_id"]),
            "resolved_profile": str(contract["action_mask_profile"]),
            "resolved_active_dimensions": active_dimensions,
            "resolved_active_dimensions_compact": compact,
            "resolved_active_dimension_count": active_count,
            "resolved_artifact_path": str(contract["artifact_path"]),
        }
    )


def _explicit_artifact_path(value: Any, *, indexed_text: bool = False) -> Path | None:
    if value is None or str(value).strip() == "":
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    if indexed_text:
        if not path.is_dir():
            raise ConfigError(f"Expected an indexed text embedding directory: {path}")
        tuple(indexed_text_embedding_files(path))
        return path
    if not path.is_file():
        raise ConfigError(f"Inference artifact not found: {path}")
    return path


def _dangerous_conflicts(base: dict[str, Any], override: dict[str, Any]) -> list[str]:
    conflicts: list[str] = []
    for path in _DANGEROUS_PATHS:
        base_value = get_path(base, path)
        override_value = get_path(override, path)
        if override_value is not None and base_value is not None and override_value != base_value:
            conflicts.append(path)
    return conflicts


def _apply_atomic_overrides(merged: dict[str, Any], override: dict[str, Any]) -> None:
    for path in _DANGEROUS_PATHS:
        value = get_path(override, path)
        if value is not None:
            _set_path(merged, path, deepcopy(value))


def _set_path(config: dict[str, Any], dotted_path: str, value: Any) -> None:
    current = config
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)
