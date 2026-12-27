"""Action normalization statistics and source semantics for runtime artifacts."""

from __future__ import annotations

import copy
from typing import Any, Mapping

from humaniom.data.action.norm_groups import action_statistics
from humaniom.data.resolved_plan import canonical_payload_digest
from humaniom.data.sources.lerobot.loaders.registry import LOADER_RULES


_RUNTIME_NUMERIC_KEYS = (
    "mean",
    "std",
    "min",
    "max",
    "q_low",
    "q_high",
)
_RUNTIME_NUMERIC_TABLE_KEYS = ("by_robot",)
_NORMALIZATION_SEMANTIC_KEYS = frozenset(
    {
        "action_representation",
        "base_velocity_layout_slot",
        "base_velocity_representation",
        "base_velocity_width",
        "delta_action",
        "gripper_representation",
        "hand_representation",
        "human_motion",
        *(key for rule in LOADER_RULES for key in rule.semantic_keys),
        "unitree_g1_wbc",
        "joint_representation",
        "native_hand_joint_action",
        "mask_action_to_goal",
        "rotation_representation",
        "sample_horizon",
        "sample_step",
        "source_action_layout",
        "source_fps",
        "tail_stopping_supervision",
        "tcp_delta_reference",
        "tcp_frame",
        "tcp_reference_scope",
    }
)
_NONRUNTIME_TOP_LEVEL_KEYS = frozenset(
    {
        "by_tag",
        "count",
        "count_per_dim",
        "per_source",
    }
)
_NONRUNTIME_META_KEYS = frozenset(
    {
        "action_interface",
        "action_interface_digest",
        "action_semantics",
        "action_semantics_digest",
        "action_slot_role_schema",
        "action_slot_roles",
        "clean_split",
        "contributors_by_dim_group",
        "manifest",
        "source_manifests",
        "split",
        "split_jsons",
        "train_pool",
        "train_pool_digest",
    }
)


def action_norm_runtime_artifact(
    norm_dict: Mapping[str, Any],
) -> dict[str, Any]:
    """Remove dataset provenance and aggregation-only statistics."""

    action_statistics(norm_dict)
    runtime = copy.deepcopy(dict(norm_dict))
    for key in _NONRUNTIME_TOP_LEVEL_KEYS:
        runtime.pop(key, None)
    for table_key in _RUNTIME_NUMERIC_TABLE_KEYS:
        table = runtime.get(table_key)
        if not isinstance(table, dict):
            continue
        for stats in table.values():
            if not isinstance(stats, dict):
                continue
            stats.pop("count", None)
            stats.pop("count_per_dim", None)

    for robots in (runtime.get('by_dataset_robot') or {}).values():
        for stats in robots.values():
            stats.pop('count', None)
            stats.pop('count_per_dim', None)

    meta = runtime.get("meta")
    if isinstance(meta, dict):
        for key in _NONRUNTIME_META_KEYS:
            meta.pop(key, None)
    return runtime


def action_norm_stats_payload(norm_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Extract only numerical values that runtime normalization may consume."""

    def extract_stats(value: Mapping[str, Any]) -> dict[str, Any]:
        value = action_statistics(value)
        return {
            key: value[key]
            for key in _RUNTIME_NUMERIC_KEYS
            if key in value
        }

    payload = extract_stats(norm_dict)
    if (norm_dict.get('norm_grouping') or {}).get('scope') == 'dataset_robot':
        payload['norm_grouping'] = dict(norm_dict['norm_grouping'])
        payload['by_dataset_robot'] = {
            str(dataset): {str(robot): extract_stats(stats) for robot, stats in sorted(robots.items())}
            for dataset, robots in sorted(norm_dict.get('by_dataset_robot', {}).items())
        }
    for table_key in _RUNTIME_NUMERIC_TABLE_KEYS:
        table = norm_dict.get(table_key)
        if not isinstance(table, Mapping):
            continue
        payload[table_key] = {
            str(name): extract_stats(stats)
            for name, stats in sorted(table.items(), key=lambda item: str(item[0]))
            if isinstance(stats, Mapping)
        }
    return payload


def action_norm_normalization_semantics(
    args,
) -> list[dict[str, Any]]:
    """Return action properties that affect how norm values are interpreted."""

    plan = getattr(args, "dataset_plan", None)
    if plan is None:
        return []

    from humaniom.data.action.normalization import (
        _action_semantics_identity,
    )

    identity = _action_semantics_identity(args)
    canonical_payload = identity.get("canonical_payload")
    contracts = (
        canonical_payload.get("contracts")
        if isinstance(canonical_payload, Mapping)
        else None
    )
    if not isinstance(contracts, list):
        return []

    unique: dict[str, dict[str, Any]] = {}
    for contract in contracts:
        canonical_contract = (
            contract.get("canonical_contract")
            if isinstance(contract, Mapping)
            else None
        )
        if not isinstance(canonical_contract, Mapping):
            continue
        semantic = {
            key: canonical_contract[key]
            for key in sorted(_NORMALIZATION_SEMANTIC_KEYS)
            if key in canonical_contract
        }
        if not semantic:
            continue
        unique[canonical_payload_digest(semantic)] = semantic
    return [unique[digest] for digest in sorted(unique)]
