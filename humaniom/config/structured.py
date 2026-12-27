"""Project-wide structured YAML loading for training and serving configs."""

from __future__ import annotations

import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml

from humaniom.contracts.video_action import reasoner_image_keys
from humaniom.utils.env import get_project_env


REPO_ROOT = Path(__file__).resolve().parents[2]
INTERPOLATION_RE = re.compile(r"\$\{([^{}]+)\}")


class ConfigError(ValueError):
    """Raised when a structured launch config is invalid."""


def safe_dump_yaml(data: Any) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=False)


def load_structured_config(
    path: Path,
    overrides: list[str],
    *,
    strict_overrides: bool = False,
    allowed_missing_override_prefixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    config = _load_with_includes(path)
    config = _apply_overrides(
        config,
        overrides,
        strict=strict_overrides,
        allowed_missing_prefixes=allowed_missing_override_prefixes,
    )
    return _interpolate_config(config)


def collect_config_sources(path: Path) -> list[Path]:
    """Return config files participating in include resolution, includes first."""
    sources = _collect_config_sources(_resolve_path(path), set())
    unique_sources: list[Path] = []
    seen: set[Path] = set()
    for source in sources:
        if source not in seen:
            unique_sources.append(source)
            seen.add(source)
    return unique_sources


def load_and_validate_serving_profile(
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], Path]:
    """Load a training serving profile and validate its input contract."""

    profile_value = get_path(config, "serving.profile")
    if not profile_value:
        raise ConfigError(
            "serving.profile is required to build a portable serving manifest"
        )
    profile_path = Path(str(profile_value))
    if not profile_path.is_absolute():
        profile_path = REPO_ROOT / profile_path
    profile_path = profile_path.resolve()
    profile = load_structured_config(profile_path, [])
    if str(profile.get("kind", "")).strip() != "inference":
        raise ConfigError(
            f"serving.profile must have kind=inference: {profile_path}"
        )

    video_conflicts: list[str] = []
    for field in ("height", "width"):
        training_value = get_path(config, f"data.video.{field}")
        serving_value = get_path(profile, f"video.{field}")
        if training_value is None or serving_value is None:
            video_conflicts.append(
                f"{field}=training:{training_value!r},serving:{serving_value!r}"
            )
            continue
        try:
            matches = int(training_value) == int(serving_value)
        except (TypeError, ValueError):
            matches = False
        if not matches:
            video_conflicts.append(
                f"{field}=training:{training_value!r},serving:{serving_value!r}"
            )
    if video_conflicts:
        raise ConfigError(
            "serving.profile video defaults disagree with the training data contract: "
            + ", ".join(video_conflicts)
            + f"; profile={profile_path}"
        )

    image_mapping = get_path(profile, "image.mapping")
    image_order = get_path(profile, "image.order")
    if not isinstance(image_mapping, dict) or not image_mapping:
        raise ConfigError(
            f"serving.profile image.mapping must be a non-empty mapping: {profile_path}"
        )
    invalid_mapping = [
        f"{key!r}:{value!r}"
        for key, value in image_mapping.items()
        if (
            not str(key).strip()
            or isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        )
    ]
    if invalid_mapping:
        raise ConfigError(
            "serving.profile image.mapping requires non-empty keys and "
            "non-negative integer view ids: "
            + ", ".join(invalid_mapping)
        )
    if len(set(image_mapping.values())) != len(image_mapping):
        raise ConfigError(
            f"serving.profile image.mapping view ids must be unique: {profile_path}"
        )
    if (
        not isinstance(image_order, list)
        or len(image_order) != len(image_mapping)
        or len(set(image_order)) != len(image_order)
        or set(image_order) != set(image_mapping)
    ):
        raise ConfigError(
            "serving.profile image.order must contain every image.mapping key "
            f"exactly once: {profile_path}"
        )
    if get_path(config, "model.family") == "unified":
        try:
            cameras = reasoner_image_keys(profile.get("reasoner"))
        except ValueError as exc:
            raise ConfigError(f"Invalid serving.profile {profile_path}: {exc}") from exc
        if not set(cameras).issubset(image_mapping):
            raise ConfigError("serving.profile reasoner.image_keys must be present in image.mapping")
    return profile, profile_path


def get_path(config: dict[str, Any], dotted_path: str, default: Any = None) -> Any:
    current: Any = config
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def _read_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"YAML root must be a mapping: {path}")
    return data


def _resolve_path(path: str | Path, *, base_dir: Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if base_dir is not None and (base_dir / candidate).exists():
        return (base_dir / candidate).resolve()
    return (REPO_ROOT / candidate).resolve()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _load_with_includes(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    path = _resolve_path(path)
    seen = set() if seen is None else seen
    if path in seen:
        chain = " -> ".join(str(item) for item in [*seen, path])
        raise ConfigError(f"Config include cycle detected: {chain}")
    seen.add(path)

    raw = _read_yaml(path)
    include_values = raw.pop("includes", raw.pop("include", []))
    if isinstance(include_values, (str, Path)):
        include_values = [include_values]
    if not isinstance(include_values, list):
        raise ConfigError(f"includes must be a list or string: {path}")

    merged: dict[str, Any] = {}
    for include_value in include_values:
        include_path = _resolve_path(str(include_value), base_dir=path.parent)
        merged = _deep_merge(merged, _load_with_includes(include_path, seen))

    seen.remove(path)
    return _deep_merge(merged, raw)


def _collect_config_sources(path: Path, stack: set[Path]) -> list[Path]:
    path = _resolve_path(path)
    if path in stack:
        chain = " -> ".join(str(item) for item in [*stack, path])
        raise ConfigError(f"Config include cycle detected: {chain}")
    stack.add(path)

    raw = _read_yaml(path)
    include_values = raw.get("includes", raw.get("include", []))
    if isinstance(include_values, (str, Path)):
        include_values = [include_values]
    if not isinstance(include_values, list):
        raise ConfigError(f"includes must be a list or string: {path}")

    sources: list[Path] = []
    for include_value in include_values:
        include_path = _resolve_path(str(include_value), base_dir=path.parent)
        sources.extend(_collect_config_sources(include_path, stack))
    sources.append(path)
    stack.remove(path)
    return sources


def _set_path(config: dict[str, Any], dotted_path: str, value: Any) -> None:
    current: dict[str, Any] = config
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        child = current.get(part)
        if child is None:
            child = {}
            current[part] = child
        if not isinstance(child, dict):
            raise ConfigError(f"Cannot set {dotted_path}: {part} is not a mapping")
        current = child
    current[parts[-1]] = value


def _parse_override_scalar(value: str) -> Any:
    text = value.strip()
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none", "~"}:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return value


def _apply_overrides(
    config: dict[str, Any],
    overrides: list[str],
    *,
    strict: bool = False,
    allowed_missing_prefixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    updated = deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Override must use key=value syntax: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ConfigError(f"Override key is empty: {item}")
        missing_is_allowed = any(
            key.startswith(prefix) for prefix in allowed_missing_prefixes
        )
        if strict and not _path_exists(updated, key) and not missing_is_allowed:
            raise ConfigError(
                f"Unknown override path: {key}. Add the field to the structured config schema first."
            )
        _set_path(updated, key, _parse_override_scalar(value))
    return updated


def _path_exists(config: dict[str, Any], dotted_path: str) -> bool:
    current: Any = config
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return False
        current = current[part]
    return True


def _lookup_interpolation(config: dict[str, Any], expression: str) -> str:
    expression = expression.strip()
    if expression.startswith("project_env:"):
        env_expr = expression.removeprefix("project_env:")
        suffix, separator, default = env_expr.partition(",")
        suffix = suffix.strip()
        if not suffix:
            raise ConfigError(f"Invalid project env interpolation: {expression}")
        value = get_project_env(suffix)
        if value is not None:
            return value
        if separator:
            return default
        raise ConfigError(f"Project environment variable is required but unset: {suffix}")
    if expression.startswith("env:"):
        env_expr = expression.removeprefix("env:")
        name, separator, default = env_expr.partition(",")
        name = name.strip()
        if not name:
            raise ConfigError(f"Invalid env interpolation: {expression}")
        if name in os.environ:
            return os.environ[name]
        if separator:
            return default
        raise ConfigError(f"Environment variable is required but unset: {name}")

    value = get_path(config, expression)
    if value is None:
        raise ConfigError(f"Interpolation target is missing: {expression}")
    return str(value)


def _interpolate_once(value: Any, root: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        return {key: _interpolate_once(child, root) for key, child in value.items()}
    if isinstance(value, list):
        return [_interpolate_once(child, root) for child in value]
    if not isinstance(value, str):
        return value
    return INTERPOLATION_RE.sub(lambda match: _lookup_interpolation(root, match.group(1)), value)


def _interpolate_config(config: dict[str, Any]) -> dict[str, Any]:
    resolved = deepcopy(config)
    for _ in range(10):
        updated = _interpolate_once(resolved, resolved)
        if updated == resolved:
            return updated
        resolved = updated
    raise ConfigError("Interpolation did not converge after 10 passes")
