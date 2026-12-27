"""Human-readable action layout and source-mask artifact helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from humaniom.contracts.action import ActionLayoutSpec, action_layout_components, get_action_layout
from humaniom.data.action.masking import (
    action_mask_profile_groups,
    build_action_mask_profile,
)
from humaniom.data.config.dataset_plan import load_dataset_plan
from humaniom.data.config.source import SourceManifest


ACTION_FORMAT_SCHEMA = "humaniom.action_format.v1"

def _source_motion_summary(repository) -> dict[str, Any]:
    if not repository.plugin:
        return {}
    from humaniom.data.sources.lerobot.loaders.registry import resolve_normalization_contract

    contract = resolve_normalization_contract(repository)
    if contract is None:
        return {}
    return {"motion_contract": contract,
            "source_metadata": dict(repository.meta or {})}


def build_action_format_artifact(config: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the canonical layout and configured per-source active dimensions."""

    layout = get_action_layout(
        _get_path(config, "data.action.layout", "extended_hand_162")
    )
    action_dim = int(
        _get_path(config, "model.action_head.max_dim", layout.dim) or layout.dim
    )
    if action_dim < int(layout.dim):
        raise ValueError(
            f"action_dim={action_dim} is smaller than layout={layout.name!r} "
            f"dimension {layout.dim}"
        )

    components = _layout_components(layout, action_dim=action_dim)
    sources = _source_contracts(config, layout=layout, action_dim=action_dim)
    payload: dict[str, Any] = {
        "version": 1,
        "schema": ACTION_FORMAT_SCHEMA,
        "indexing": "zero_based_half_open",
        "layout": {
            "name": layout.name,
            "dimension": action_dim,
            "components": components,
        },
        "sources": sources,
        "notes": [
            "Ranges use zero-based half-open notation: [start, stop).",
            "A configured profile is intersected with the source-native action_dim_mask at runtime.",
            (
                "source-native means active dimensions remain sample/plugin-defined "
                "and are not inferred from norm values."
            ),
        ],
    }
    return payload


def render_action_format_text(artifact: Mapping[str, Any]) -> str:
    """Render an action-format artifact for operators and startup logs."""

    layout = dict(artifact.get("layout") or {})
    lines = [
        "humaniom action format",
        f"schema: {artifact.get('schema')}",
        (
            f"layout: {layout.get('name')} "
            f"dimension={layout.get('dimension')} "
            "indexing=zero-based half-open"
        ),
        "components:",
    ]
    for component in layout.get("components") or []:
        lines.append(
            f"  {component.get('range')}: {component.get('name')} "
            f"(width={component.get('width')})"
        )
    lines.append("sources:")
    sources = list(artifact.get("sources") or [])
    if not sources:
        lines.append("  none")
    for source in sources:
        source_id = source.get("source_id")
        contracts = list(source.get("contracts") or [])
        if not contracts:
            lines.append(f"  {source_id}: no action-bearing LeRobot repository")
            continue
        for contract in contracts:
            profile = contract.get("action_mask_profile") or "source-native"
            active = contract.get("active_dimensions_compact") or "source-native"
            active_count = contract.get("active_dimension_count")
            count_text = (
                "sample-defined"
                if active_count is None
                else f"{active_count}/{layout.get('dimension')}"
            )
            lines.extend(
                [
                    f"  {source_id}:",
                    f"    profile: {profile}",
                    f"    repositories: {', '.join(contract.get('repositories') or [])}",
                    f"    active dimensions: {active} ({count_text})",
                    (
                        "    enabled components: "
                        + _comma_list(contract.get("enabled_components"))
                    ),
                    (
                        "    masked components: "
                        + _comma_list(contract.get("masked_components"))
                    ),
                ]
            )
    return "\n".join(lines)


def startup_action_format_lines(
    config: Mapping[str, Any],
) -> list[str]:
    """Return compact per-source lines for the rank-0 startup report."""

    try:
        artifact = build_action_format_artifact(config)
    except Exception as exc:
        return [f"action_format: unresolved={type(exc).__name__}"]

    layout = dict(artifact.get("layout") or {})
    lines = [
        (
            f"action_format: layout={layout.get('name')} "
            f"dim={layout.get('dimension')} "
            f"indexing=zero_based_half_open "
            f"artifact=artifacts/data/action_format.txt"
        )
    ]
    for source in artifact.get("sources") or []:
        source_id = source.get("source_id")
        contracts = list(source.get("contracts") or [])
        if not contracts:
            lines.append(
                f"action_source[{source_id}]: profile=none active=none"
            )
            continue
        for contract_index, contract in enumerate(contracts):
            label = (
                str(source_id)
                if len(contracts) == 1
                else f"{source_id}#{contract_index + 1}"
            )
            profile = contract.get("action_mask_profile") or "source-native"
            active = contract.get("active_dimensions_compact") or "source-native"
            count = contract.get("active_dimension_count")
            count_text = (
                "sample_defined"
                if count is None
                else f"{count}/{layout.get('dimension')}"
            )
            lines.append(
                f"action_source[{label}]: profile={profile} "
                f"active={active} count={count_text} "
                f"enabled={_csv(contract.get('enabled_components'))} "
                f"masked={_csv(contract.get('masked_components'))}"
            )
    return lines


def _source_contracts(
    config: Mapping[str, Any],
    *,
    layout: ActionLayoutSpec,
    action_dim: int,
) -> list[dict[str, Any]]:
    plan = load_dataset_plan(config)
    if plan is None:
        return []

    result: list[dict[str, Any]] = []
    for binding in plan.enabled_sources:
        manifest = SourceManifest.from_yaml(
            binding.manifest_path,
            variables=plan.variables,
        )
        grouped: dict[str | None, list[dict[str, Any]]] = {}
        for repository in manifest.lerobot_datasets:
            profile = _effective_action_mask_profile(manifest, repository)
            grouped.setdefault(profile, []).append(
                {
                    "repo_id": str(repository.repo_id),
                    "plugin": str(repository.plugin or "default"),
                    "robot_name": manifest.selection.lerobot_overrides.get("robot_name", repository.robot_name),
                    **_source_motion_summary(repository),
                }
            )

        contracts: list[dict[str, Any]] = []
        for profile, repositories in grouped.items():
            contract = _profile_contract(
                profile,
                layout=layout,
                action_dim=action_dim,
            )
            contract["repositories"] = [
                item["repo_id"] for item in repositories
            ]
            contract["repository_details"] = repositories
            contracts.append(contract)
        result.append(
            {
                "source_id": str(binding.id),
                "manifest": (
                    binding.manifest_repo_path or binding.manifest_logical_path
                ),
                "contracts": contracts,
            }
        )
    return result


def _effective_action_mask_profile(manifest: SourceManifest, repository: Any) -> str | None:
    overrides = manifest.selection.lerobot_overrides
    if "action_mask_profile" in overrides:
        value = overrides["action_mask_profile"]
    else:
        value = repository.action_mask_profile
    normalized = str(value or "").strip().lower()
    return normalized or None


def _profile_contract(
    profile: str | None,
    *,
    layout: ActionLayoutSpec,
    action_dim: int,
) -> dict[str, Any]:
    components = _layout_components(layout, action_dim=action_dim)
    if profile is None:
        return {
            "mask_kind": "source_native",
            "action_mask_profile": None,
            "active_dimensions": None,
            "active_dimensions_compact": None,
            "active_dimension_count": None,
            "enabled_components": ["source-native"],
            "masked_components": ["source-native"],
        }

    profile_mask = build_action_mask_profile(
        profile,
        action_layout=layout,
    ).cpu()
    active_indices = [
        index for index, enabled in enumerate(profile_mask.tolist()) if enabled
    ]
    if action_dim > int(profile_mask.numel()):
        mask_values = [
            *profile_mask.tolist(),
            *([False] * (action_dim - int(profile_mask.numel()))),
        ]
    else:
        mask_values = profile_mask.tolist()[:action_dim]
    enabled_components: list[str] = []
    masked_components: list[str] = []
    partial_components: list[str] = []
    for component in components:
        start = int(component["start"])
        stop = int(component["stop"])
        values = mask_values[start:stop]
        if values and all(values):
            enabled_components.append(str(component["name"]))
        elif any(values):
            partial_components.append(str(component["name"]))
        else:
            masked_components.append(str(component["name"]))
    groups = action_mask_profile_groups(profile) or frozenset()
    if "robot_base_velocity" in groups:
        enabled_components = [
            (
                "robot_base_velocity(x|y|yaw)"
                if name == "reserved_motion"
                else name
            )
            for name in enabled_components
        ]
    ranges = _contiguous_ranges(active_indices)
    return {
        "mask_kind": "configured_profile",
        "action_mask_profile": profile,
        "active_dimensions": [
            {
                "start": start,
                "stop": stop,
                "range": f"[{start}, {stop})",
            }
            for start, stop in ranges
        ],
        "active_dimensions_compact": ",".join(
            f"{start}:{stop}" for start, stop in ranges
        ),
        "active_dimension_count": len(active_indices),
        "enabled_components": enabled_components,
        "partial_components": partial_components,
        "masked_components": masked_components,
    }


def _layout_components(
    layout: ActionLayoutSpec,
    *,
    action_dim: int,
) -> list[dict[str, Any]]:
    components = action_layout_components(layout)
    if action_dim > int(layout.dim):
        components.append(("model_padding", int(layout.dim), action_dim))
    return [
        {
            "name": name,
            "start": start,
            "stop": stop,
            "range": f"[{start}, {stop})",
            "width": stop - start,
        }
        for name, start, stop in components
        if stop > start
    ]


def _contiguous_ranges(indices: list[int]) -> list[tuple[int, int]]:
    if not indices:
        return []
    ranges: list[tuple[int, int]] = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index == previous + 1:
            previous = index
            continue
        ranges.append((start, previous + 1))
        start = previous = index
    ranges.append((start, previous + 1))
    return ranges


def _get_path(
    config: Mapping[str, Any],
    path: str,
    default: Any = None,
) -> Any:
    current: Any = config
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]
    return current


def _comma_list(value: Any) -> str:
    values = list(value or [])
    return ", ".join(str(item) for item in values) if values else "none"


def _csv(value: Any) -> str:
    values = list(value or [])
    return ",".join(str(item) for item in values) if values else "none"


__all__ = [
    "ACTION_FORMAT_SCHEMA",
    "build_action_format_artifact",
    "render_action_format_text",
    "startup_action_format_lines",
]
