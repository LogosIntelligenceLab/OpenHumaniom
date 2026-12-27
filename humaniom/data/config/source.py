"""Typed source manifests for runtime data discovery."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from humaniom.data.path_aliases import resolve_portable_path

if TYPE_CHECKING:
    from humaniom.data.config.dataset_plan import SourceBinding


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_VARIABLE_PATTERN = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass
class SourceSelectionConfig:
    """Experiment selection controls separated from intrinsic source metadata."""

    episodes: list[int] | None = None
    episode_ids: list[str] | None = None
    weight: float | None = None
    sample_fraction: float = 1.0
    sample_seed: int = 42


@dataclass
class LeRobotSourceConfig:
    repo_id: str
    plugin: str | None = None
    tag: str | None = None
    tags: list[str] | None = None
    robot_name: str | None = None
    dataset_mlp_name: str | None = None
    meta: dict | None = None
    root: str | None = None
    keep_steps_path: str | None = None
    filter_static_steps: bool = False
    static_filter_key: str = "action"
    static_filter_eps: float = 1e-4
    delta_action: bool = False
    state_mode: str = "MEAN_STD"
    flip_aug: bool = False
    action_mask_profile: str | None = None
    task_override: str | None = None
    multi_text_training: bool = False
    select_video_keys: list[str] | None = None
    select_action_keys: list[str] | None = None
    select_state_keys: list[str] | None = None
    use_state_input: bool = False
    state_input_keys: list[str] | None = None
    require_state_input: bool = False
    selection: SourceSelectionConfig = field(default_factory=SourceSelectionConfig)


@dataclass
class ManifestSelectionConfig:
    """Cross-source selection and split controls for one manifest."""

    split_json: str | None = None
    split_jsons: list[str] = field(default_factory=list)
    split_apply_tags: list[str] = field(default_factory=list)
    eval_lerobot_tags: list[str] = field(default_factory=list)
    data_paths: list[str] = field(default_factory=list)
    lerobot_overrides: dict[str, Any] = field(default_factory=dict)
    lerobot_policies: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SourceManifest:
    """Resolved source inventory consumed by runtime and offline tools."""

    lerobot_datasets: list[LeRobotSourceConfig] = field(default_factory=list)
    has_action: bool = True
    selection: ManifestSelectionConfig = field(
        default_factory=ManifestSelectionConfig
    )

    @classmethod
    def from_yaml(
        cls,
        path: str | os.PathLike[str],
        variables: Mapping[str, Any] | None = None,
    ) -> "SourceManifest":
        raw = _expand_environment(
            _load_yaml_with_includes(path),
            variables=variables,
            path=path,
        )
        return cls.from_mapping(
            raw,
            variables=None,
            path=path,
            source_path=str(Path(path).expanduser().resolve()),
        )

    @classmethod
    def from_mapping(
        cls,
        raw_value: Mapping[str, Any],
        variables: Mapping[str, Any] | None = None,
        *,
        path: str | os.PathLike[str] = "<generated>",
        source_path: str | None = None,
    ) -> "SourceManifest":
        if not isinstance(raw_value, Mapping):
            raise ValueError(
                f"SOURCE_MANIFEST_INVALID_TOP_LEVEL: expected mapping: {path}"
            )
        raw = _expand_environment(dict(raw_value), variables=variables, path=path)

        # Published manifests are bound to norm artifacts by their byte digest.
        for key in ("mm_datasets", "native_video_datasets"):
            if raw.get(key) == []:
                raw.pop(key)
        known_top_level = {
            "lerobot_datasets",
            "has_action",
            "selection",
            *ManifestSelectionConfig.__dataclass_fields__,
        }
        unknown = sorted(set(raw) - known_top_level)
        if unknown:
            raise ValueError(
                "SOURCE_MANIFEST_UNKNOWN_FIELD: "
                f"path={path} fields={unknown}"
            )

        selection_raw = _extract_nested_fields(
            raw,
            nested_key="selection",
            field_names=set(ManifestSelectionConfig.__dataclass_fields__),
            context=f"manifest {path}",
        )
        selection = ManifestSelectionConfig(**selection_raw)
        _validate_string_list(selection.split_jsons, "selection.split_jsons", path)
        _validate_string_list(
            selection.split_apply_tags,
            "selection.split_apply_tags",
            path,
        )
        _validate_string_list(
            selection.eval_lerobot_tags,
            "selection.eval_lerobot_tags",
            path,
        )
        _validate_string_list(selection.data_paths, "selection.data_paths", path)
        if not isinstance(selection.lerobot_overrides, dict):
            raise ValueError(
                "SOURCE_MANIFEST_INVALID_FIELD: "
                f"selection.lerobot_overrides must be mapping: {path}"
            )
        if not isinstance(selection.lerobot_policies, list) or not all(
            isinstance(item, dict) for item in selection.lerobot_policies
        ):
            raise ValueError(
                "SOURCE_MANIFEST_INVALID_FIELD: "
                f"selection.lerobot_policies must be list[mapping]: {path}"
            )

        manifest = cls(
            lerobot_datasets=[
                _lerobot_source(item, path)
                for item in _mapping_list(
                    raw.get("lerobot_datasets"),
                    "lerobot_datasets",
                    path,
                )
            ],
            has_action=bool(raw.get("has_action", True)),
            selection=selection,
        )
        source_yaml = source_path or str(path)
        _apply_portable_path_aliases(manifest)
        for item in manifest.lerobot_datasets:
            setattr(item, "_source_yaml", source_yaml)
        return manifest

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def source_manifest_from_binding(
    binding: SourceBinding,
    *,
    variables: Mapping[str, Any] | None = None,
) -> SourceManifest:
    return SourceManifest.from_yaml(binding.manifest_path, variables=variables)


def validate_source_metadata(repo_id: str, metadata: Mapping[str, Any] | None) -> None:
    """Reject retired annotation policies before any windows are read."""
    if not metadata:
        return
    for key in (
        "stage3_subtasks", "text_overlay", "use_published_subtasks", "include_atomic_actions",
        "archived_frame_quality", "stage3_archive_quality", "reviewed_component_quality", "reviewed_gripper_opening",
    ):
        if metadata.get(key) is not None:
            raise ValueError(f"{repo_id}/meta.{key} is retired. Migrate the source manifest before loading.")


def _lerobot_source(
    item: dict[str, Any],
    path: str | os.PathLike[str],
) -> LeRobotSourceConfig:
    raw = dict(item)
    metadata = raw.get("meta")
    if isinstance(metadata, dict):
        validate_source_metadata(raw.get("repo_id"), metadata)
        for key in ("eef_basis", "body_wrist_basis"):
            basis = metadata.get(key)
            if isinstance(basis, dict) and "file" in basis:
                raise ValueError(f"{raw.get('repo_id')}/meta.{key} in {path}: external wrist calibration is unsupported")
    selection_raw = _extract_nested_fields(
        raw,
        nested_key="selection",
        field_names={
            "episodes",
            "weight",
            "sample_fraction",
            "sample_seed",
        },
        context=f"LeRobot source in {path}",
    )
    return _strict_dataclass(
        LeRobotSourceConfig,
        raw,
        context=f"LeRobot source {raw.get('repo_id')!r} in {path}",
        selection=_strict_dataclass(
            SourceSelectionConfig,
            selection_raw,
            context=f"LeRobot source selection in {path}",
        ),
    )


def _apply_portable_path_aliases(manifest: SourceManifest) -> None:
    for dataset in manifest.lerobot_datasets:
        dataset.root = resolve_portable_path(dataset.root)


def _strict_dataclass(
    config_type,
    raw: dict[str, Any],
    *,
    context: str,
    **extra: Any,
):
    field_names = {item.name for item in fields(config_type)}
    unknown = sorted(set(raw) - field_names)
    if unknown:
        raise ValueError(
            "SOURCE_MANIFEST_UNKNOWN_FIELD: "
            f"{context} fields={unknown}"
        )
    values = dict(raw)
    values.update(extra)
    return config_type(**values)


def _extract_nested_fields(
    raw: dict[str, Any],
    *,
    nested_key: str,
    field_names: set[str],
    context: str,
) -> dict[str, Any]:
    nested = raw.pop(nested_key, None) or {}
    if not isinstance(nested, dict):
        raise ValueError(
            f"SOURCE_MANIFEST_INVALID_FIELD: {context} {nested_key} must be mapping"
        )
    unknown_nested = sorted(set(nested) - field_names)
    if unknown_nested:
        raise ValueError(
            "SOURCE_MANIFEST_UNKNOWN_FIELD: "
            f"{context} {nested_key} fields={unknown_nested}"
        )
    resolved = dict(nested)
    for name in field_names:
        if name not in raw:
            continue
        if name in resolved:
            raise ValueError(
                "SOURCE_MANIFEST_CONFLICT: "
                f"{context} defines both {name} and {nested_key}.{name}"
            )
        resolved[name] = raw.pop(name)
    return resolved


def _mapping_list(
    value: Any,
    field_name: str,
    path: str | os.PathLike[str],
) -> list[dict[str, Any]]:
    items = value or []
    if not isinstance(items, list) or not all(
        isinstance(item, dict) for item in items
    ):
        raise ValueError(
            "SOURCE_MANIFEST_INVALID_FIELD: "
            f"{field_name} must be list[mapping]: {path}"
        )
    return items


def _validate_string_list(
    value: Any,
    field_name: str,
    path: str | os.PathLike[str],
) -> None:
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError(
            "SOURCE_MANIFEST_INVALID_FIELD: "
            f"{field_name} must be list[str]: {path}"
        )


def _expand_environment(
    value: Any,
    *,
    variables: Mapping[str, Any] | None = None,
    path: str | os.PathLike[str] | None = None,
) -> Any:
    if isinstance(value, dict):
        return {
            key: _expand_environment(item, variables=variables, path=path)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _expand_environment(item, variables=variables, path=path)
            for item in value
        ]
    if not isinstance(value, str):
        return value

    expanded = value
    if "${" in expanded:
        expanded = _expand_environment_variables(expanded)
    if "{" in expanded:
        expanded = _expand_template_variables(
            expanded,
            variables=variables,
            path=path,
        )
    return expanded


def _expand_environment_variables(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        raise ValueError(
            f"SOURCE_MANIFEST_MISSING_ENV: environment variable {name!r} is not set"
        )

    return _ENV_PATTERN.sub(replace, value)


def _expand_template_variables(
    value: str,
    *,
    variables: Mapping[str, Any] | None,
    path: str | os.PathLike[str] | None,
) -> str:
    if variables is None:
        return value

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            return match.group(0)
        return str(variables[name])

    return _VARIABLE_PATTERN.sub(replace, value)


def _merge_yaml_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    concat_keys = {
        "mm_datasets",
        "native_video_datasets",
        "lerobot_datasets",
        "data_paths",
        "lerobot_policies",
        "split_jsons",
        "split_apply_tags",
        "eval_lerobot_tags",
    }
    for key, value in (override or {}).items():
        if key in concat_keys and isinstance(value, list):
            previous = out.get(key) or []
            out[key] = [*previous, *value] if isinstance(previous, list) else list(value)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge_yaml_dict(out[key], value)
        else:
            out[key] = value
    return out


def _load_yaml_with_includes(
    path: str | os.PathLike[str],
    *,
    _seen: set[str] | None = None,
) -> dict[str, Any]:
    import yaml

    absolute_path = str(Path(path).expanduser().resolve())
    seen = set() if _seen is None else _seen
    if absolute_path in seen:
        raise ValueError(
            f"SOURCE_MANIFEST_INCLUDE_CYCLE: path={absolute_path}"
        )
    seen.add(absolute_path)

    raw = yaml.load(Path(absolute_path).read_text(encoding="utf-8"),
                    Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"SOURCE_MANIFEST_INVALID_TOP_LEVEL: expected mapping: {absolute_path}"
        )

    includes = raw.pop("include", raw.pop("includes", None))
    if includes is None:
        includes = []
    elif isinstance(includes, str):
        includes = [includes]
    if not isinstance(includes, list) or not all(
        isinstance(item, str) for item in includes
    ):
        raise ValueError(
            "SOURCE_MANIFEST_INVALID_INCLUDE: "
            f"expected string or list[str]: {absolute_path}"
        )

    merged: dict[str, Any] = {}
    base_dir = Path(absolute_path).parent
    for include in includes:
        include_path = Path(include).expanduser()
        if not include_path.is_absolute():
            include_path = base_dir / include_path
        merged = _merge_yaml_dict(
            merged,
            _load_yaml_with_includes(include_path, _seen=seen),
        )
    return _merge_yaml_dict(merged, raw)
