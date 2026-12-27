"""Action normalization helpers shared by Wan data modules."""

from __future__ import annotations

import json
import math
import os
import random
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import ConcatDataset, Subset

from humaniom.contracts.robot_identity import canonicalize_identity
from humaniom.data.action.norm_groups import action_statistics
from humaniom.data.action.norm_compatibility import (
    action_norm_normalization_semantics,
    action_norm_runtime_artifact,
)
from humaniom.data.config.runtime import VideoActionDataConfig
from humaniom.data.config.source import SourceManifest
from humaniom.data.sources.lerobot.loaders.registry import (
    resolve_normalization_contract,
    resolve_normalization_representation,
)
from humaniom.data.resolved_plan import canonical_payload_digest
from humaniom.utils.env import get_project_env
from tqdm import tqdm


def _is_dist_ready() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _dist_rank() -> int:
    return torch.distributed.get_rank() if _is_dist_ready() else 0


def _norm_for_runtime_lookup(
    norm_dict: dict,
    *,
    by_robot: bool,
    identity_robot_names: tuple[str, ...] = (),
) -> dict:
    """Resolve whether runtime datasets may consume per-robot norm tables.

    Artifacts can retain ``by_robot`` statistics for diagnostics.  When the
    training config selects global lookup, those tables must not reach dataset
    adapters because they otherwise silently take precedence over the shared
    top-level statistics. Explicit identity robots are the only exception:
    they receive an identity transform while other robots keep the configured
    global or per-robot lookup policy.
    """

    action_statistics(norm_dict)
    identity_names = tuple(
        sorted(
            {
                str(name).strip()
                for name in identity_robot_names
                if str(name).strip()
            }
        )
    )
    if (norm_dict.get('norm_grouping') or {}).get('scope') == 'dataset_robot':
        if not by_robot or identity_names:
            raise ValueError('Dataset/robot norm requires by_robot lookup without identity overrides')
    if by_robot and not identity_names:
        return norm_dict

    resolved = dict(norm_dict)
    if by_robot:
        by_robot_stats = dict(resolved.get("by_robot") or {})
    else:
        resolved.pop("by_robot", None)
        by_robot_stats = {}

    if identity_names:
        mean = resolved.get("mean")
        std = resolved.get("std")
        if (
            not isinstance(mean, list)
            or not isinstance(std, list)
            or len(mean) != len(std)
        ):
            raise ValueError(
                "identity robot normalization requires top-level mean/std vectors"
            )
        identity_stats = {
            "mean": [0.0] * len(mean),
            "std": [1.0] * len(std),
        }
        for name in identity_names:
            by_robot_stats[name] = dict(identity_stats)
        resolved["by_robot"] = by_robot_stats
    return resolved


def _normalized_manifest_key(value: str) -> str:
    return Path(str(value)).as_posix()


@lru_cache(maxsize=512)
def _load_dataset_plan_manifest(
    manifest_path: str,
    manifest_digest: str,
) -> SourceManifest:
    """Resolve the effective training source used to compute normalization."""

    del manifest_digest
    from humaniom.data.backends.wan_base import WanDatasetBase

    manifest = SourceManifest.from_yaml(manifest_path)
    WanDatasetBase._apply_lerobot_overrides(manifest)
    WanDatasetBase._apply_lerobot_policies(manifest, split="train")
    return manifest


def _source_binding_manifest(source) -> SourceManifest:
    return _load_dataset_plan_manifest(
        str(source.manifest_path),
        str(source.manifest_digest),
    )


def _dataset_plan_manifest_keys(
    args: VideoActionDataConfig,
) -> dict[str, str]:
    plan = args.dataset_plan
    if plan is None:
        return {}
    result: dict[str, str] = {}
    for source in plan.enabled_sources:
        if not _source_binding_manifest(source).has_action:
            continue
        result[str(source.id)] = _normalized_manifest_key(
            source.manifest_repo_path or source.manifest_logical_path
        )
    return result


def indexed_dataset_plan_action_pool_identity(
    args: VideoActionDataConfig,
) -> dict[str, Any]:
    """Identify the data used to compute action statistics.

    Cache locations can change when an index is rebuilt on another mount.
    Use the source manifests and split definitions to check compatibility.
    """

    plan = args.dataset_plan
    if plan is None:
        raise ValueError(
            "DATA_PLAN_NORM_POOL_IDENTITY_MISSING: compiled backend has no plan"
        )
    action_sources = []
    action_source_strides = {}
    for source in plan.enabled_sources:
        manifest = _source_binding_manifest(source)
        if manifest.has_action:
            action_sources.append(source.digest_payload())
            if source.id in args.clip_anchor_stride_by_source:
                action_source_strides[source.id] = args.clip_anchor_stride_by_source[source.id]
    payload = {
        "schema": "humaniom.compiled_action_pool.v1",
        "canonicalization_version": 1,
        "clip_anchor_stride": int(args.clip_anchor_stride),
        "sources": action_sources,
    }
    if action_source_strides:
        payload["clip_anchor_stride_by_source"] = action_source_strides
    return {
        "digest": canonical_payload_digest(payload),
        "canonical_payload": payload,
    }


def _resolved_source_plugin(config) -> tuple[str, int]:
    """Return the lazily selected source plugin and its semantic version."""
    from humaniom.data.sources.lerobot.loaders.registry import (
        resolve_lerobot_plugin,
    )

    plugin = resolve_lerobot_plugin(config)
    return str(plugin.name), int(plugin.version)


def _effective_action_mask_profile(manifest: SourceManifest, config) -> str | None:
    overrides = manifest.selection.lerobot_overrides
    if "action_mask_profile" in overrides:
        value = overrides["action_mask_profile"]
    else:
        value = config.action_mask_profile
    normalized = str(value or "").strip().lower()
    return normalized or None


def _dataset_plan_robot_names(
    args: VideoActionDataConfig,
) -> set[str]:
    plan = args.dataset_plan
    if plan is None:
        return set()
    result: set[str] = set()
    for source in plan.enabled_sources:
        manifest = _source_binding_manifest(source)
        if not manifest.has_action:
            continue
        for config in manifest.lerobot_datasets:
            name = canonicalize_identity(
                raw_robot_name=manifest.selection.lerobot_overrides.get("robot_name", config.robot_name),
                tag=config.tag,
                repo_id=config.repo_id,
                source_yaml=source.manifest_repo_path
                or source.manifest_logical_path,
                source_type=config.plugin,
            )
            if name:
                result.add(str(name))
    return result


def _canonical_action_contract(config, registered_contract, action_mask_profile):
    """Use the same source semantics for interface and normalization identities."""
    if registered_contract is not None:
        contract = registered_contract
    else:
        contract = {
            "contract_version": "manifest_declared_v1",
            "delta_action": bool(config.delta_action),
        }
    if action_mask_profile is not None:
        contract["action_mask_profile"] = action_mask_profile
    return contract


def _action_interface_identity(
    args: VideoActionDataConfig,
) -> dict[str, Any]:
    def canonical_contract(
        config,
        *,
        action_mask_profile: str | None,
    ) -> dict[str, Any]:
        registered_contract = (
            resolve_normalization_contract(config, action_layout=args.action_layout) if config.plugin else None
        )
        return _canonical_action_contract(config, registered_contract, action_mask_profile)

    plan = args.dataset_plan
    sources: list[dict[str, Any]] = []
    if plan is not None:
        for source in plan.enabled_sources:
            manifest = _source_binding_manifest(source)
            sources.append(
                {
                    "source_id": str(source.id),
                    "repositories": [
                        {
                            "repo_id": str(config.repo_id),
                            "plugin": str(config.plugin or "default"),
                            # Keep the published interface digest stable.
                            "nero_action_format": None,
                            **(
                                {
                                    "action_mask_profile": (
                                        _effective_action_mask_profile(
                                            manifest,
                                            config,
                                        )
                                    )
                                }
                                if _effective_action_mask_profile(
                                    manifest,
                                    config,
                                )
                                is not None
                                else {}
                            ),
                            "delta_action": bool(config.delta_action),
                            "select_action_keys": list(
                                config.select_action_keys or []
                            ),
                            "canonical_contract": canonical_contract(
                                config,
                                action_mask_profile=(
                                    _effective_action_mask_profile(
                                        manifest,
                                        config,
                                    )
                                ),
                            ),
                        }
                        for config in manifest.lerobot_datasets
                    ],
                }
            )
    payload = {
        "schema": "humaniom.action_interface.v1",
        "action_layout": str(args.action_layout),
        "max_action_dim": int(args.max_action_dim),
        "target_action_fps": (
            None
            if args.target_action_fps is None
            else float(args.target_action_fps)
        ),
        "future_action_steps": int(args.future_action_steps),
        "add_joint_in_action": bool(args.add_joint_in_action),
        "sources": sources,
    }
    if args.source_runtime_profiles:
        payload["source_runtime_profiles"] = {
            source_id: profile.to_dict()
            for source_id, profile in sorted(
                args.source_runtime_profiles.items()
            )
        }
    return {
        "digest": canonical_payload_digest(payload),
        "canonical_payload": payload,
    }


def _action_semantics_identity(
    args: VideoActionDataConfig,
) -> dict[str, Any]:
    """Describe action behavior without binding it to dataset membership."""
    unique_contracts: dict[str, dict[str, Any]] = {}
    plan = args.dataset_plan
    if plan is None:
        plan_sources = ()
    else:
        plan_sources = plan.enabled_sources
    for source in plan_sources:
        manifest = _source_binding_manifest(source)
        if not manifest.has_action:
            continue
        for config in manifest.lerobot_datasets:
            plugin, plugin_version = _resolved_source_plugin(config)
            action_mask_profile = _effective_action_mask_profile(manifest, config)
            canonical_contract = _canonical_action_contract(
                config, resolve_normalization_contract(config, action_layout=args.action_layout), action_mask_profile
            )
            canonical_contract["plugin"] = plugin
            canonical_contract["plugin_version"] = int(plugin_version)
            contract = {
                "canonical_contract": canonical_contract,
                "select_action_keys": list(config.select_action_keys or []),
            }
            digest = canonical_payload_digest(contract)
            unique_contracts[digest] = contract
    payload = {
        "schema": "humaniom.action_semantics.v1",
        "contracts": [
            unique_contracts[digest]
            for digest in sorted(unique_contracts)
        ],
    }
    return {
        "digest": canonical_payload_digest(payload),
        "canonical_payload": payload,
    }


def _norm_policy_identity(
    args: VideoActionDataConfig,
) -> dict[str, Any]:
    method = str(args.norm_method).strip().lower()
    identity_robot_names = tuple(sorted(args.norm_identity_robot_names))
    payload = {
        "schema": (
            "humaniom.action_norm_policy.v2"
            if identity_robot_names
            else "humaniom.action_norm_policy.v1"
        ),
        "method": method,
        "max_items": (
            None if args.norm_max_items is None else int(args.norm_max_items)
        ),
        "runtime_lookup": "by_robot" if bool(args.norm_by_robot) else "global",
        "weighting": "train_pool_rows",
        "masking": "time_padding_and_action_dim_mask_v1",
    }
    if identity_robot_names:
        payload["identity_robot_names"] = list(identity_robot_names)
    if method in {"q01q99", "q01_q99", "quantile", "percentile"}:
        payload["quantile_low"] = float(args.norm_quantile_low)
        payload["quantile_high"] = float(args.norm_quantile_high)
    return {
        "digest": canonical_payload_digest(payload),
        "canonical_payload": payload,
    }


def _apply_identity_robot_policy(
    norm_dict: dict,
    *,
    args: VideoActionDataConfig,
) -> None:
    identity_names = tuple(sorted(args.norm_identity_robot_names))
    if not identity_names:
        return
    by_robot = norm_dict.get("by_robot")
    if not isinstance(by_robot, Mapping):
        raise ValueError(
            "DATA_PLAN_NORM_ROBOT_COVERAGE_MISMATCH: artifact lacks by_robot"
        )
    action_dim = int(args.max_action_dim)
    for robot_name in identity_names:
        stats = by_robot.get(robot_name)
        if not isinstance(stats, Mapping):
            raise ValueError(
                "DATA_PLAN_NORM_ROBOT_COVERAGE_MISMATCH: "
                f"missing identity robot={robot_name!r}"
            )
        updated = dict(stats)
        updated["mean"] = [0.0] * action_dim
        updated["std"] = [1.0] * action_dim
        by_robot[robot_name] = updated


def _resolved_train_pool_identity(
    args: VideoActionDataConfig,
    train_dataset,
) -> Mapping[str, Any] | None:
    plan = args.dataset_plan
    if plan is None:
        return None
    identity = getattr(train_dataset, "resolved_pool_identity", None)
    if not isinstance(identity, Mapping) or not identity.get("digest"):
        raise ValueError(
            "DATA_PLAN_NORM_POOL_IDENTITY_MISSING: "
            "DatasetPlan train dataset did not expose resolved pool identity"
        )
    return identity


def bind_dataset_plan_norm_artifact(
    norm_dict: dict,
    *,
    args: VideoActionDataConfig,
    train_pool_identity: Mapping[str, Any] | None,
) -> dict:
    plan = args.dataset_plan
    if plan is None:
        return norm_dict

    manifest_keys = _dataset_plan_manifest_keys(args)
    expected_manifests = set(manifest_keys.values())
    action_interface = _action_interface_identity(args)
    action_semantics = _action_semantics_identity(args)
    normalization_semantics = action_norm_normalization_semantics(args)
    norm_policy = _norm_policy_identity(args)
    meta = dict(norm_dict.get("meta") or {})
    meta.update(
        {
            "action_layout": str(args.action_layout),
            "target_action_fps": (
                None
                if args.target_action_fps is None
                else float(args.target_action_fps)
            ),
            "source_manifests": sorted(expected_manifests),
            "train_pool": {
                "digest": str(
                    (train_pool_identity or {}).get("digest", "") or ""
                )
            },
            "action_interface": action_interface,
            "action_semantics": action_semantics,
            "normalization_semantics": normalization_semantics,
            "norm_policy": {
                "mode": "global_masked_per_dim",
                "weighting": "train_pool_rows",
                "runtime_lookup": (
                    "by_robot" if bool(args.norm_by_robot) else "global"
                ),
                "digest": norm_policy["digest"],
                "canonical_payload": norm_policy["canonical_payload"],
            },
        }
    )
    norm_dict["meta"] = meta
    norm_dict["action_layout"] = str(args.action_layout)

    _apply_identity_robot_policy(norm_dict, args=args)

    representation = resolve_normalization_representation(str(args.action_layout))
    meta.update(representation)
    norm_dict.update(representation)
    return norm_dict


_NORM_VECTOR_FIELDS = ("mean", "std", "min", "max", "q_low", "q_high")
_NORM_NESTED_TABLES = ("per_source", "by_robot", "by_tag")


def _norm_contributor_error(message: str) -> ValueError:
    return ValueError(f"DATA_PLAN_NORM_CONTRIBUTOR_MISMATCH: {message}")


def _nonnegative_norm_count(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _norm_contributor_error(
            f"{label} must be a non-negative integer, got {value!r}"
        )
    return int(value)


def _validate_norm_vectors(
    stats: Mapping[str, Any], *, action_dim: int, label: str, contributor: bool = False,
) -> None:
    """Check numeric vectors consistently for runtime and per-source statistics."""
    for field_name in _NORM_VECTOR_FIELDS:
        values = stats.get(field_name)
        if values is None and field_name not in {"mean", "std"}:
            continue
        if not isinstance(values, list) or len(values) != action_dim:
            length = len(values) if isinstance(values, list) else None
            message = f"{label}.{field_name} length={length} expected={action_dim}"
            if contributor:
                raise _norm_contributor_error(message)
            raise ValueError(f"DATA_PLAN_NORM_INTERFACE_MISMATCH: {message}")
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                requirement = "finite"
            elif field_name == "std" and value < 0:
                requirement = "non-negative"
            else:
                continue
            message = f"{label}.{field_name}[{index}] must be {requirement}, got {value!r}"
            if contributor:
                raise _norm_contributor_error(message)
            raise ValueError(f"DATA_PLAN_NORM_NUMERIC_MISMATCH: {message}")


def _validate_norm_stats_tree(
    stats: Mapping[str, Any], *, action_dim: int, label: str,
) -> None:
    count = _nonnegative_norm_count(stats.get("count"), label=f"{label}.count")
    raw_counts = stats.get("count_per_dim")
    if not isinstance(raw_counts, list) or len(raw_counts) != action_dim:
        actual_length = len(raw_counts) if isinstance(raw_counts, list) else None
        raise _norm_contributor_error(
            f"{label}.count_per_dim length={actual_length} expected={action_dim}"
        )
    counts = tuple(
        _nonnegative_norm_count(value, label=f"{label}.count_per_dim[{index}]")
        for index, value in enumerate(raw_counts)
    )
    for index, dim_count in enumerate(counts):
        if dim_count > count:
            raise _norm_contributor_error(
                f"{label}.count_per_dim[{index}]={dim_count} exceeds count={count}"
            )

    _validate_norm_vectors(stats, action_dim=action_dim, label=label, contributor=True)
    mean, std = stats["mean"], stats["std"]
    for index, dim_count in enumerate(counts):
        if dim_count == 0 and (float(mean[index]) != 0.0 or float(std[index]) != 1.0):
            raise _norm_contributor_error(
                f"{label} inactive dim={index} requires mean=0 and std=1, "
                f"got mean={mean[index]!r}/std={std[index]!r}"
            )

    for table_name in _NORM_NESTED_TABLES:
        table = stats.get(table_name)
        if table is None:
            continue
        if not isinstance(table, Mapping):
            raise _norm_contributor_error(
                f"{label}.{table_name} must be a mapping"
            )
        for child_name, child_stats in table.items():
            if not isinstance(child_stats, Mapping):
                raise _norm_contributor_error(
                    f"{label}.{table_name}[{child_name!r}] must be a mapping"
                )
            _validate_norm_stats_tree(
                child_stats,
                action_dim=action_dim,
                label=f"{label}.{table_name}[{child_name!r}]",
            )


def _validate_norm_artifact_exact_provenance(
    norm_dict: dict,
    *,
    args: VideoActionDataConfig,
    train_pool_identity: Mapping[str, Any] | None = None,
) -> None:
    """Fail fast when a DatasetPlan norm does not describe its data contract."""

    plan = args.dataset_plan
    if plan is None:
        return
    meta = norm_dict.get("meta") if isinstance(norm_dict, dict) else None
    if not isinstance(meta, dict):
        raise ValueError(
            "DATA_PLAN_NORM_CONTRIBUTOR_MISMATCH: DatasetPlan norm requires metadata"
        )

    if train_pool_identity is not None:
        expected_pool_digest = str(train_pool_identity.get("digest", "") or "")
        artifact_pool = meta.get("train_pool")
        artifact_pool_digest = (
            str(artifact_pool.get("digest", "") or "")
            if isinstance(artifact_pool, Mapping)
            else str(meta.get("train_pool_digest", "") or "")
        )
        if not expected_pool_digest:
            raise ValueError(
                "DATA_PLAN_NORM_POOL_IDENTITY_MISSING: runtime train pool digest is empty"
            )
        if artifact_pool_digest != expected_pool_digest:
            raise ValueError(
                "DATA_PLAN_NORM_TRAIN_POOL_MISMATCH: "
                f"artifact={artifact_pool_digest or 'missing'} "
                f"runtime={expected_pool_digest}"
            )

    layout = norm_dict.get("action_layout") or meta.get("action_layout")
    if str(layout or "") != str(args.action_layout):
        raise ValueError(
            "DATA_PLAN_NORM_INTERFACE_MISMATCH: "
            f"artifact layout={layout!r} runtime layout={args.action_layout!r}"
        )
    action_dim = int(args.max_action_dim)
    mean = norm_dict.get("mean")
    std = norm_dict.get("std")
    if (
        not isinstance(mean, list)
        or not isinstance(std, list)
        or len(mean) != action_dim
        or len(std) != action_dim
    ):
        raise ValueError(
            "DATA_PLAN_NORM_INTERFACE_MISMATCH: "
            f"artifact action dim does not match runtime dim={action_dim}"
        )
    artifact_fps = meta.get("target_action_fps")
    if artifact_fps is not None and args.target_action_fps is not None:
        if abs(float(artifact_fps) - float(args.target_action_fps)) > 1e-6:
            raise ValueError(
                "DATA_PLAN_NORM_INTERFACE_MISMATCH: "
                f"artifact target_fps={artifact_fps} runtime target_fps={args.target_action_fps}"
            )

    expected_action_interface = _action_interface_identity(args)["digest"]
    artifact_action_interface = meta.get("action_interface")
    artifact_action_interface_digest = (
        str(artifact_action_interface.get("digest", "") or "")
        if isinstance(artifact_action_interface, Mapping)
        else str(meta.get("action_interface_digest", "") or "")
    )
    if artifact_action_interface_digest != expected_action_interface:
        raise ValueError(
            "DATA_PLAN_NORM_INTERFACE_MISMATCH: "
            f"artifact action_interface={artifact_action_interface_digest or 'missing'} "
            f"runtime={expected_action_interface}"
        )

    expected_manifests = set(_dataset_plan_manifest_keys(args).values())
    source_manifests = meta.get("source_manifests")
    if isinstance(source_manifests, list):
        artifact_manifests = {
            _normalized_manifest_key(value) for value in source_manifests
        }
    elif meta.get("manifest"):
        artifact_manifests = {
            _normalized_manifest_key(str(meta["manifest"]))
        }
    else:
        artifact_manifests = set()
    if artifact_manifests != expected_manifests:
        raise ValueError(
            "DATA_PLAN_NORM_CONTRIBUTOR_MISMATCH: "
            f"artifact sources={sorted(artifact_manifests)} "
            f"runtime sources={sorted(expected_manifests)}"
        )

    _validate_norm_stats_tree(
        norm_dict,
        action_dim=action_dim,
        label="artifact",
    )
    per_source = norm_dict.get("per_source")
    if not isinstance(per_source, Mapping):
        raise _norm_contributor_error(
            "DatasetPlan norm lacks per-source statistics"
        )
    normalized_per_source: dict[str, Mapping[str, Any]] = {}
    for source_name, source_stats in per_source.items():
        normalized_name = _normalized_manifest_key(str(source_name))
        if normalized_name in normalized_per_source:
            raise _norm_contributor_error(
                f"duplicate normalized per-source key={normalized_name!r}"
            )
        normalized_per_source[normalized_name] = source_stats
    if set(normalized_per_source) != expected_manifests:
        raise _norm_contributor_error(
            f"per_source keys={sorted(normalized_per_source)} "
            f"expected={sorted(expected_manifests)}"
        )

    top_count = norm_dict["count"]
    summed_count = sum(source["count"] for source in normalized_per_source.values())
    if top_count != summed_count:
        raise _norm_contributor_error(
            f"artifact.count={top_count} per_source_sum={summed_count}"
        )
    for dim, top_dim_count in enumerate(norm_dict["count_per_dim"]):
        source_dim_sum = sum(source["count_per_dim"][dim] for source in normalized_per_source.values())
        if top_dim_count != source_dim_sum:
            raise _norm_contributor_error(
                f"dim={dim} artifact.count_per_dim={top_dim_count} "
                f"per_source_sum={source_dim_sum}"
            )

    norm_policy = meta.get("norm_policy")
    if isinstance(norm_policy, dict):
        lookup = str(norm_policy.get("runtime_lookup", "") or "")
        if lookup == "global" and bool(args.norm_by_robot):
            raise ValueError(
                "DATA_PLAN_NORM_LOOKUP_POLICY_MISMATCH: artifact requires global lookup"
            )
        if lookup == "by_robot" and not bool(args.norm_by_robot):
            raise ValueError(
                "DATA_PLAN_NORM_LOOKUP_POLICY_MISMATCH: artifact requires by-robot lookup"
            )
    expected_norm_policy = _norm_policy_identity(args)["digest"]
    artifact_norm_policy_digest = (
        str(norm_policy.get("digest", "") or "")
        if isinstance(norm_policy, Mapping)
        else str(meta.get("norm_policy_digest", "") or "")
    )
    if artifact_norm_policy_digest != expected_norm_policy:
        raise ValueError(
            "DATA_PLAN_NORM_POLICY_MISMATCH: "
            f"artifact={artifact_norm_policy_digest or 'missing'} "
            f"runtime={expected_norm_policy}"
        )

    _validate_identity_robots(norm_dict.get("by_robot"), args=args, require_all_robots=True)

    if "contributors_by_dim_group" in meta or (
        str(args.action_layout) == "extended_hand_162" and len(expected_manifests) > 1
    ):
        raise _norm_contributor_error("unsupported mixed hand normalization layout")


def _validate_identity_robots(by_robot, *, args: VideoActionDataConfig, require_all_robots: bool) -> None:
    """Check identity overrides after validating the statistics for the selected lookup."""
    identity_names = set(args.norm_identity_robot_names)
    if not identity_names:
        return
    expected = _dataset_plan_robot_names(args)
    invalid = sorted(identity_names - expected)
    if invalid:
        raise ValueError(
            "DATA_PLAN_NORM_ROBOT_COVERAGE_MISMATCH: identity robot(s) "
            f"not present in target data: {invalid}"
        )
    if not isinstance(by_robot, Mapping):
        raise ValueError("DATA_PLAN_NORM_ROBOT_COVERAGE_MISMATCH: artifact lacks by_robot")
    missing = sorted((expected if require_all_robots else identity_names) - set(by_robot))
    if missing:
        kind = "robot(s)" if require_all_robots else "identity robot(s)"
        raise ValueError(f"DATA_PLAN_NORM_ROBOT_COVERAGE_MISMATCH: missing {kind} {missing}")
    for name in sorted(identity_names):
        stats = by_robot[name] if require_all_robots else action_statistics(by_robot[name])
        if any(value != 0 for value in stats["mean"]) or any(value != 1 for value in stats["std"]):
            raise ValueError(
                "DATA_PLAN_NORM_IDENTITY_POLICY_MISMATCH: "
                f"robot={name!r} requires {args.max_action_dim}D mean=0/std=1"
            )


def _artifact_normalization_semantics(
    norm_dict: Mapping[str, Any],
) -> list[Mapping[str, Any]] | None:
    meta = norm_dict.get("meta")
    if not isinstance(meta, Mapping):
        return None
    semantics = meta.get("normalization_semantics")
    if isinstance(semantics, list) and all(
        isinstance(item, Mapping) for item in semantics
    ):
        return semantics
    return None


def _validate_norm_artifact_for_runtime(
    norm_dict: dict,
    *,
    args: VideoActionDataConfig,
    train_pool_identity: Mapping[str, Any] | None = None,
    require_exact_provenance: bool = False,
) -> dict[str, Any]:
    """Validate runtime numerical values and action interpretation."""

    from humaniom.data.action.norm_groups import validate_scoped_robot_statistics

    if isinstance(norm_dict, Mapping):
        validate_scoped_robot_statistics(norm_dict, dimension=int(args.max_action_dim))

    if isinstance(norm_dict, Mapping) and isinstance(norm_dict.get("meta"), Mapping):
        if "compatibility_attestation" in norm_dict["meta"]:
            raise ValueError("Unsupported compatibility_attestation. Recompute the training statistics.")

    if require_exact_provenance:
        _validate_norm_artifact_exact_provenance(
            norm_dict,
            args=args,
            train_pool_identity=train_pool_identity,
        )
        return {"status": "matched", "differences": []}

    if not isinstance(norm_dict, Mapping):
        raise ValueError(
            "DATA_PLAN_NORM_INTERFACE_MISMATCH: norm artifact must be a mapping"
        )
    action_dim = int(args.max_action_dim)
    top_stats = action_statistics(norm_dict)
    _validate_norm_vectors(
        top_stats,
        action_dim=action_dim,
        label="artifact",
    )

    meta = norm_dict.get("meta")
    meta = meta if isinstance(meta, Mapping) else {}
    layout = norm_dict.get("action_layout") or meta.get("action_layout")
    if layout is not None and str(layout) != str(args.action_layout):
        raise ValueError(
            "DATA_PLAN_NORM_INTERFACE_MISMATCH: "
            f"artifact layout={layout!r} runtime layout={args.action_layout!r}"
        )
    artifact_fps = meta.get("target_action_fps")
    if artifact_fps is not None and args.target_action_fps is not None:
        if abs(float(artifact_fps) - float(args.target_action_fps)) > 1e-6:
            raise ValueError(
                "DATA_PLAN_NORM_INTERFACE_MISMATCH: "
                f"artifact target_fps={artifact_fps} "
                f"runtime target_fps={args.target_action_fps}"
            )

    norm_policy = meta.get("norm_policy")
    if isinstance(norm_policy, Mapping):
        lookup = str(norm_policy.get("runtime_lookup", "") or "")
        runtime_lookup = "by_robot" if bool(args.norm_by_robot) else "global"
        if lookup and lookup != runtime_lookup:
            raise ValueError(
                "DATA_PLAN_NORM_LOOKUP_POLICY_MISMATCH: "
                f"artifact={lookup} runtime={runtime_lookup}"
            )
        canonical_policy = norm_policy.get("canonical_payload")
        artifact_method = (
            str(canonical_policy.get("method", "") or "").strip().lower()
            if isinstance(canonical_policy, Mapping)
            else ""
        )
        runtime_method = str(args.norm_method).strip().lower()
        if artifact_method and artifact_method != runtime_method:
            raise ValueError(
                "DATA_PLAN_NORM_POLICY_MISMATCH: "
                f"artifact method={artifact_method} "
                f"runtime method={runtime_method}"
            )

    if not bool(args.norm_skip_action_semantics_validation):
        artifact_semantics = _artifact_normalization_semantics(norm_dict)
        runtime_semantics = action_norm_normalization_semantics(args)
        if artifact_semantics is not None and runtime_semantics:
            artifact_contracts = {
                canonical_payload_digest(dict(item))
                for item in artifact_semantics
            }
            runtime_contracts = {
                canonical_payload_digest(dict(item))
                for item in runtime_semantics
            }
            unreviewed = sorted(runtime_contracts - artifact_contracts)
            if unreviewed:
                raise ValueError(
                    "DATA_PLAN_NORM_ACTION_SEMANTICS_MISMATCH: "
                    f"runtime contracts not represented by artifact={unreviewed}"
                )

    by_robot = norm_dict.get("by_robot")
    if bool(args.norm_by_robot) and not isinstance(by_robot, Mapping):
        raise ValueError(
            "DATA_PLAN_NORM_LOOKUP_POLICY_MISMATCH: "
            "runtime requires by-robot statistics"
        )
    if isinstance(by_robot, Mapping) and (args.norm_by_robot or args.norm_identity_robot_names):
        for robot_name, robot_stats in by_robot.items():
            if not isinstance(robot_stats, Mapping):
                raise ValueError(
                    "DATA_PLAN_NORM_INTERFACE_MISMATCH: "
                    f"by_robot[{robot_name!r}] must be a mapping"
                )
            _validate_norm_vectors(
                action_statistics(robot_stats),
                action_dim=action_dim,
                label=f"artifact.by_robot[{robot_name!r}]",
            )

    _validate_identity_robots(by_robot, args=args, require_all_robots=False)
    return {"status": "not_applicable", "differences": []}


@torch.no_grad()
def compute_action_norm_online(
    dataset,
    max_items: int | None = None,
    chunk_size: int = 1,
    *,
    group_by_robot: bool = False,
    group_by_source: bool = False,
    norm_method: str = "mean_std",
    quantile: tuple[float, float] = (0.01, 0.99),
) -> dict:
    """Compute global or per-robot action normalization stats from a dataset.

    The dataset must expose `get_action_only(index)` or
    `get_action_only_with_meta(index)` and return action tensors plus optional
    pad masks. The returned dict uses the project norm schema: `mean`, `std`,
    `count`, and optional `by_robot`/`per_source` entries.
    """
    method = str(norm_method).strip().lower()
    if method in {"mean", "std", "meanstd", "mean_std"}:
        method = "mean_std"
    elif method in {"q01q99", "q01_q99", "quantile", "percentile"}:
        method = "q01_q99"

    q_low, q_high = float(quantile[0]), float(quantile[1])
    if method == "q01_q99" and not (0.0 <= q_low < q_high <= 1.0):
        raise ValueError(f"Invalid quantile range: {quantile} (expected 0<=low<high<=1)")

    state_by_key: dict[str, dict] = {}
    buffers_by_key: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    counts_by_key: dict[str, int] = {}
    source_state_by_key: dict[str, dict] = {}
    source_buffers_by_key: dict[
        str,
        list[tuple[torch.Tensor, torch.Tensor]],
    ] = {}
    source_counts_by_key: dict[str, int] = {}

    def _get_state(key: str) -> dict:
        st = state_by_key.get(key)
        if st is None:
            st = {
                "sum": None,
                "sumsq": None,
                "count_per_dim": None,
                "count": 0,
            }
            state_by_key[key] = st
        return st

    def _get_source_state(key: str) -> dict:
        st = source_state_by_key.get(key)
        if st is None:
            st = {
                "sum": None,
                "sumsq": None,
                "count_per_dim": None,
                "count": 0,
            }
            source_state_by_key[key] = st
        return st

    def _update_state(st: dict, x: torch.Tensor, dim_mask: torch.Tensor) -> None:
        batch_count = int(x.shape[0])
        if batch_count <= 0:
            return
        mask_f = dim_mask.to(device=x.device, dtype=x.dtype)
        batch_sum = (x * mask_f).sum(dim=0)
        batch_sumsq = (x.square() * mask_f).sum(dim=0)
        batch_count_per_dim = mask_f.sum(dim=0)
        if st["sum"] is None:
            st["sum"] = batch_sum
            st["sumsq"] = batch_sumsq
            st["count_per_dim"] = batch_count_per_dim
        else:
            st["sum"] = st["sum"] + batch_sum
            st["sumsq"] = st["sumsq"] + batch_sumsq
            st["count_per_dim"] = st["count_per_dim"] + batch_count_per_dim
        st["count"] = int(st["count"]) + batch_count

    def _append_buffer(
        key: str,
        x: torch.Tensor,
        dim_mask: torch.Tensor,
        max_rows: int,
    ) -> None:
        if max_rows <= 0:
            return
        count = int(counts_by_key.get(key, 0))
        if count >= max_rows:
            return
        if count + int(x.shape[0]) > max_rows:
            keep_rows = max_rows - count
            x = x[:keep_rows]
            dim_mask = dim_mask[:keep_rows]
        if x.numel() == 0:
            return
        buffers_by_key.setdefault(key, []).append((x, dim_mask))
        counts_by_key[key] = count + int(x.shape[0])

    def _append_source_buffer(
        key: str,
        x: torch.Tensor,
        dim_mask: torch.Tensor,
        max_rows: int,
    ) -> None:
        if max_rows <= 0:
            return
        count = int(source_counts_by_key.get(key, 0))
        if count >= max_rows:
            return
        if count + int(x.shape[0]) > max_rows:
            keep_rows = max_rows - count
            x = x[:keep_rows]
            dim_mask = dim_mask[:keep_rows]
        if x.numel() == 0:
            return
        source_buffers_by_key.setdefault(key, []).append((x, dim_mask))
        source_counts_by_key[key] = count + int(x.shape[0])

    total = len(dataset)
    num_items = total if max_items is None else min(total, int(max_items))
    _ = math.ceil(num_items / max(int(chunk_size), 1))

    rng = random.Random(42)
    if num_items < total:
        indices = rng.sample(range(total), k=num_items)
    else:
        indices = list(range(total))
        rng.shuffle(indices)

    max_action_rows = min(100000 * 30, num_items)
    pbar = tqdm(total=max_action_rows, desc="Compute action norm (rows)", unit="row")

    for index in indices:
        if (
            (group_by_robot or group_by_source)
            and hasattr(dataset, "get_action_only_with_meta")
        ):
            out = dataset.get_action_only_with_meta(index)
        else:
            out = dataset.get_action_only(index) if hasattr(dataset, "get_action_only") else None

        is_pad = None
        action_dim_mask = None
        action_component_mask = None
        robot_name = None
        source_name = None
        if isinstance(out, dict):
            action = out.get("action", None)
            is_pad = out.get("is_pad", None)
            action_dim_mask = out.get("action_dim_mask", None)
            action_component_mask = out.get("action_component_mask")
            robot_name = out.get("robot_name", None) or out.get("repo_id", None)
            source_name = (
                out.get("source_manifest", None)
                or out.get("source_yaml", None)
                or out.get("source_id", None)
            )
            if action is None:
                action = out.get("actions", None)
        elif isinstance(out, (tuple, list)) and len(out) >= 1:
            action = out[0]
            if len(out) >= 2:
                is_pad = out[1]
        else:
            action = out

        if action is None:
            continue
        if not torch.is_tensor(action):
            action = torch.tensor(action)
        action = action.detach().float()

        if action.dim() == 1:
            action = action.unsqueeze(0)
        elif action.dim() > 2:
            action = action.reshape(-1, action.shape[-1])

        if action_dim_mask is None:
            dim_mask = torch.ones_like(action, dtype=torch.bool)
        else:
            dim_mask = torch.as_tensor(
                action_dim_mask,
                dtype=torch.bool,
                device=action.device,
            )
            if dim_mask.ndim == 1:
                if int(dim_mask.numel()) != int(action.shape[-1]):
                    raise ValueError(
                        "action_dim_mask width does not match action width: "
                        f"mask={int(dim_mask.numel())} action={int(action.shape[-1])}"
                    )
                dim_mask = dim_mask.unsqueeze(0).expand(int(action.shape[0]), -1)
            else:
                dim_mask = dim_mask.reshape(-1, int(dim_mask.shape[-1]))
                if tuple(dim_mask.shape) != tuple(action.shape):
                    raise ValueError(
                        "action_dim_mask shape does not match action shape: "
                        f"mask={tuple(dim_mask.shape)} action={tuple(action.shape)}"
                    )

        if action_component_mask is not None:
            component = torch.as_tensor(action_component_mask, dtype=torch.bool, device=action.device)
            if component.shape != action.shape:
                raise ValueError("action_component_mask must match action shape for norm statistics")
            dim_mask = dim_mask & component

        if is_pad is not None:
            if not torch.is_tensor(is_pad):
                is_pad = torch.tensor(is_pad)
            is_pad = is_pad.to(action.device)
            if is_pad.dim() > 1:
                is_pad = is_pad.reshape(-1)
            keep = ~is_pad.bool()
            if keep.numel() == action.shape[0]:
                action = action[keep]
                dim_mask = dim_mask[keep]

        if action.numel() == 0:
            continue

        x = action.to(torch.float64)
        if x.dim() != 2:
            x = x.reshape(-1, x.shape[-1])
        dim_mask = dim_mask.reshape(int(x.shape[0]), int(x.shape[-1]))

        if group_by_robot:
            if robot_name is None and hasattr(dataset, "get_robot_name_for_index"):
                try:
                    robot_name = dataset.get_robot_name_for_index(index)
                except Exception:
                    robot_name = None
            if robot_name is None and hasattr(dataset, "get_repo_id_for_index"):
                try:
                    robot_name = dataset.get_repo_id_for_index(index)
                except Exception:
                    robot_name = None
            robot_key = str(robot_name) if robot_name is not None else "global"
        else:
            robot_key = "global"
        source_key = (
            _normalized_manifest_key(str(source_name))
            if source_name is not None
            else None
        )
        if group_by_source and not source_key:
            raise ValueError(
                "DATA_PLAN_NORM_SOURCE_IDENTITY_MISSING: "
                f"action-only metadata is missing source identity at index={index}"
            )

        if method == "mean_std":
            if group_by_robot and robot_key != "global":
                _update_state(_get_state(robot_key), x, dim_mask)
            if group_by_source and source_key is not None:
                _update_state(_get_source_state(source_key), x, dim_mask)
            _update_state(_get_state("global"), x, dim_mask)
            count = int(_get_state("global")["count"])
        else:
            _append_buffer(robot_key, x, dim_mask, max_action_rows)
            if group_by_robot and robot_key != "global":
                _append_buffer("global", x, dim_mask, max_action_rows)
            if group_by_source and source_key is not None:
                _append_source_buffer(source_key, x, dim_mask, max_action_rows)
            count = int(counts_by_key.get("global", counts_by_key.get(robot_key, 0)))

        pbar.update(int(x.shape[0]))
        pbar.set_postfix(count=count)
        if count >= max_action_rows:
            break

    def _finalize_mean_std(st: dict) -> dict:
        if st["sum"] is None or st["count_per_dim"] is None:
            return {"mean": [], "std": [], "count": int(st["count"]), "count_per_dim": []}
        counts = st["count_per_dim"].to(torch.float64)
        valid = counts > 0
        mean = torch.zeros_like(st["sum"], dtype=torch.float64)
        mean[valid] = st["sum"][valid] / counts[valid]
        std = torch.ones_like(mean)
        sample_valid = counts >= 2
        variance = torch.zeros_like(mean)
        variance[sample_valid] = (
            st["sumsq"][sample_valid]
            - st["sum"][sample_valid].square() / counts[sample_valid]
        ) / (counts[sample_valid] - 1.0)
        std[sample_valid] = torch.sqrt(
            torch.clamp(variance[sample_valid], min=1e-12)
        )
        return {
            "mean": mean.to(torch.float32).tolist(),
            "std": std.to(torch.float32).tolist(),
            "count": int(st["count"]),
            "count_per_dim": counts.to(torch.int64).tolist(),
        }

    def _finalize_quantile(
        buf: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> dict:
        if not buf:
            return {"mean": [], "std": [], "count": 0, "count_per_dim": []}
        data = torch.cat([entry[0] for entry in buf], dim=0)
        masks = torch.cat([entry[1] for entry in buf], dim=0).to(torch.bool)
        if data.numel() == 0 or int(data.shape[0]) < 1:
            return {"mean": [], "std": [], "count": 0, "count_per_dim": []}
        action_dim = int(data.shape[-1])
        q_lo_v = torch.zeros((action_dim,), dtype=data.dtype, device=data.device)
        q_hi_v = torch.zeros((action_dim,), dtype=data.dtype, device=data.device)
        count_per_dim = masks.sum(dim=0)
        quantile_levels = torch.tensor(
            [q_low, q_high],
            device=data.device,
            dtype=data.dtype,
        )
        for dim in range(action_dim):
            values = data[:, dim][masks[:, dim]]
            if int(values.numel()) <= 0:
                continue
            quantiles = torch.quantile(values, quantile_levels)
            q_lo_v[dim] = quantiles[0]
            q_hi_v[dim] = quantiles[1]
        center = (q_lo_v + q_hi_v) / 2.0
        scale = (q_hi_v - q_lo_v) / 2.0
        scale[count_per_dim <= 0] = 1.0
        scale[count_per_dim > 0] = torch.clamp(
            scale[count_per_dim > 0],
            min=1e-12,
        )
        return {
            "mean": center.to(torch.float32).tolist(),
            "std": scale.to(torch.float32).tolist(),
            "count": int(data.shape[0]),
            "count_per_dim": count_per_dim.to(torch.int64).tolist(),
            "q_low": q_lo_v.to(torch.float32).tolist(),
            "q_high": q_hi_v.to(torch.float32).tolist(),
        }

    if method == "mean_std":
        global_state = state_by_key.get("global") or {
            "sum": None,
            "sumsq": None,
            "count_per_dim": None,
            "count": 0,
        }
        out = _finalize_mean_std(global_state)
    else:
        out = _finalize_quantile(buffers_by_key.get("global", []))
        out["meta"] = {"method": "q01_q99", "q_low": q_low, "q_high": q_high}

    if group_by_robot:
        by_robot = {}
        if method == "mean_std":
            for key, state in state_by_key.items():
                if key != "global":
                    by_robot[str(key)] = _finalize_mean_std(state)
        else:
            for key, buf in buffers_by_key.items():
                if key != "global":
                    by_robot[str(key)] = _finalize_quantile(buf)
        if by_robot:
            out["by_robot"] = by_robot
    if group_by_source:
        per_source = {}
        if method == "mean_std":
            for key, state in source_state_by_key.items():
                per_source[str(key)] = _finalize_mean_std(state)
        else:
            for key, buf in source_buffers_by_key.items():
                per_source[str(key)] = _finalize_quantile(buf)
        if per_source:
            out["per_source"] = per_source
    return out


def save_norm(norm_dict: dict, path: str | Path) -> None:
    """Atomically save an action normalization JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with open(tmp, "x", encoding="utf-8") as file_obj:
            json.dump(norm_dict, file_obj, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_norm(path: str | Path) -> dict:
    """Load an action normalization JSON file."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as file_obj:
        record = json.load(file_obj)
    action_statistics(record)
    return record


@dataclass(frozen=True)
class ActionNormResolution:
    """Describe the action norm selected for one training run."""

    requested_path: str | None
    resolved_path: str | None
    status: str
    reason: str | None = None
    generation_digest: str | None = None
    semantic_validation: str = "passed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _generated_norm_identity(
    *,
    args: VideoActionDataConfig,
    train_pool_identity: Mapping[str, Any],
) -> dict[str, Any]:
    payload = {
        "schema": "humaniom.generated_action_norm.v1",
        "train_pool_digest": str(train_pool_identity["digest"]),
        "action_interface_digest": _action_interface_identity(args)["digest"],
        "norm_policy_digest": _norm_policy_identity(args)["digest"],
    }
    return {
        "digest": canonical_payload_digest(payload),
        "canonical_payload": payload,
    }


def maybe_build_or_load_global_norm(
    *,
    args: VideoActionDataConfig,
    train_dataset,
    eval_dataset=None,
) -> ActionNormResolution:
    """Load or build action norm stats and apply them to train/eval datasets.

    Dataset outputs, norm file format, rank behavior, and missing-norm handling
    follow the canonical Wan data contract.
    """
    norm_path_raw = args.norm_path
    ignore_missing_norm = bool(args.ignore_missing_norm)
    auto_compute = bool(args.norm_auto_compute)
    skip_action_semantics_validation = bool(
        args.norm_skip_action_semantics_validation
    )
    requested_path = (
        str(norm_path_raw)
        if norm_path_raw is not None and str(norm_path_raw)
        else None
    )
    rank = _dist_rank()
    norm_by_robot = bool(args.norm_by_robot)
    train_pool_identity = _resolved_train_pool_identity(args, train_dataset)

    def _iter_norm_targets(ds, seen: set[int] | None = None):
        if ds is None:
            return
        if seen is None:
            seen = set()
        ds_id = id(ds)
        if ds_id in seen:
            return
        seen.add(ds_id)
        yield ds
        if isinstance(ds, Subset):
            yield from _iter_norm_targets(ds.dataset, seen)
        elif isinstance(ds, ConcatDataset):
            for child in ds.datasets:
                yield from _iter_norm_targets(child, seen)
        sources = getattr(ds, "sources", None) or []
        for source in sources:
            child = getattr(source, "dataset", None)
            if child is not None:
                yield from _iter_norm_targets(child, seen)

    def _apply_one(ds, norm_dict: dict) -> None:
        if hasattr(ds, "update_stats_global") and hasattr(ds, "set_normalization"):
            ds.update_stats_global(norm_dict)
            ds.set_normalization()

        lerobot_ds = getattr(ds, "lerobot_dataset", None)
        if lerobot_ds is not None and hasattr(lerobot_ds, "update_stats_global") and hasattr(lerobot_ds, "set_normalization"):
            lerobot_ds.update_stats_global(norm_dict)
            lerobot_ds.set_normalization()

    def _apply(ds, norm_dict: dict) -> None:
        for target in _iter_norm_targets(ds):
            _apply_one(target, norm_dict)

    def _load_and_validate(path: Path) -> dict:
        norm_dict = load_norm(path)
        _validate_norm_artifact_for_runtime(
            norm_dict, args=args, train_pool_identity=train_pool_identity,
        )
        return norm_dict

    def _apply_validated(norm_dict: dict) -> None:
        runtime_norm = dict(norm_dict)
        runtime_norm.pop("count", None)
        runtime_norm = _norm_for_runtime_lookup(
            runtime_norm,
            by_robot=norm_by_robot,
            identity_robot_names=tuple(args.norm_identity_robot_names),
        )
        if rank == 0 and args.norm_identity_robot_names:
            default_lookup = "by_robot" if norm_by_robot else "global"
            print(
                "[action_norm] "
                f"default_lookup={default_lookup} "
                "identity_robot_overrides="
                f"{','.join(sorted(args.norm_identity_robot_names))}",
                flush=True,
            )
        _apply(train_dataset, runtime_norm)
        _apply(eval_dataset, runtime_norm)

    def _wait_for_norm_file(path: Path) -> dict:
        timeout_s = int(
            get_project_env("NORM_FILE_WAIT_TIMEOUT_S", "7200") or 7200
        )
        poll_s = float(
            get_project_env("NORM_FILE_WAIT_POLL_S", "1.0") or 1.0
        )
        start = time.monotonic()
        last_err: Exception | None = None
        while True:
            if path.exists():
                try:
                    return load_norm(path)
                except Exception as exc:
                    last_err = exc
            if time.monotonic() - start > timeout_s:
                raise RuntimeError(
                    f"Timed out waiting for norm file: {path} (timeout={timeout_s}s). "
                    f"Last error while reading: {last_err}"
                )
            time.sleep(poll_s)

    def _compute_to(path: Path) -> dict:
        if rank == 0:
            action_stats = compute_action_norm_online(
                train_dataset,
                max_items=args.norm_max_items,
                chunk_size=int(args.chunk_size),
                group_by_robot=norm_by_robot,
                group_by_source=(train_pool_identity is not None),
                norm_method=args.norm_method,
                quantile=(
                    float(args.norm_quantile_low),
                    float(args.norm_quantile_high),
                ),
            )
            action_stats = bind_dataset_plan_norm_artifact(
                action_stats,
                args=args,
                train_pool_identity=train_pool_identity,
            )
            action_stats = action_norm_runtime_artifact(action_stats)
            save_norm(action_stats, path)
            return load_norm(path)
        return _wait_for_norm_file(path)

    configured_path = Path(requested_path) if requested_path else None
    if configured_path is not None and configured_path.exists():
        norm_dict = _load_and_validate(configured_path)
        args.norm_path = str(configured_path)
        _apply_validated(norm_dict)
        if rank == 0 and skip_action_semantics_validation:
            print(
                "[action_norm][warning] action-semantics validation is "
                "disabled by experiment configuration; numeric and "
                "interface validation remain enabled",
                flush=True,
            )
        return ActionNormResolution(
            requested_path=requested_path,
            resolved_path=str(configured_path),
            status="configured",
            reason=None,
            semantic_validation="skipped" if skip_action_semantics_validation else "passed",
        )
    elif configured_path is not None and not auto_compute:
        if ignore_missing_norm:
            print(
                f"[action_norm] norm file not found: {configured_path}; "
                "skip normalization.",
                flush=True,
            )
            return ActionNormResolution(
                requested_path=requested_path,
                resolved_path=None,
                status="skipped",
                reason="configured_missing",
            )
        raise FileNotFoundError(
            "ACTION_NORM_CONFIGURED_PATH_MISSING: "
            f"{configured_path}; set data.norm.auto_compute=true to "
            "generate a new run-local artifact"
        )

    if configured_path is None and not auto_compute:
        if ignore_missing_norm:
            print(
                "[action_norm] norm_path is empty; skip normalization.",
                flush=True,
            )
            return ActionNormResolution(
                requested_path=None,
                resolved_path=None,
                status="skipped",
                reason="path_unset",
            )
        raise ValueError(
            "norm_path must be set or norm_auto_compute must be enabled."
        )

    if train_pool_identity is None:
        raise ValueError(
            "ACTION_NORM_AUTO_COMPUTE_REQUIRES_DATASET_PLAN: "
            "automatic content-addressed norm generation requires an exact "
            "DatasetPlan train-pool identity"
        )
    generated_dir_raw = args.norm_generated_dir
    if not generated_dir_raw:
        raise ValueError(
            "ACTION_NORM_AUTO_COMPUTE_OUTPUT_MISSING: "
            "norm_generated_dir must be set when norm_auto_compute=true"
        )
    generation_identity = _generated_norm_identity(
        args=args,
        train_pool_identity=train_pool_identity,
    )
    generation_digest = str(generation_identity["digest"])
    digest_suffix = generation_digest.removeprefix("blake2s:")
    generated_dir = Path(str(generated_dir_raw))
    generated_dir.mkdir(parents=True, exist_ok=True)
    base_path = generated_dir / f"action_norm-{digest_suffix}.json"

    generated_path: Path | None = None
    norm_dict: dict | None = None
    for candidate_index in range(1000):
        candidate = (
            base_path
            if candidate_index == 0
            else generated_dir
            / f"action_norm-{digest_suffix}-retry-{candidate_index:03d}.json"
        )
        if not candidate.exists():
            generated_path = candidate
            break
        try:
            norm_dict = _load_and_validate(candidate)
        except (
            AttributeError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as exc:
            if rank == 0:
                print(
                    "[action_norm] generated artifact is incompatible; "
                    f"preserving it and selecting a new path: {candidate}: {exc}",
                    flush=True,
                )
            continue
        generated_path = candidate
        break
    if generated_path is None:
        raise RuntimeError(
            "ACTION_NORM_AUTO_COMPUTE_PATH_EXHAUSTED: "
            f"could not allocate a generated norm path under {generated_dir}"
        )

    if norm_dict is None:
        norm_dict = _compute_to(generated_path)
        _validate_norm_artifact_for_runtime(
            norm_dict,
            args=args,
            train_pool_identity=train_pool_identity,
        )
        status = "generated"
    else:
        status = "generated_cached"

    args.norm_path = str(generated_path)
    _apply_validated(norm_dict)
    reason = (
        "configured_missing"
        if configured_path is not None
        else "path_unset"
    )
    if rank == 0:
        print(
            f"[action_norm] {status}: {generated_path} "
            f"(reason={reason}, digest={generation_digest})",
            flush=True,
        )
    return ActionNormResolution(
        requested_path=requested_path,
        resolved_path=str(generated_path),
        status=status,
        reason=reason,
        generation_digest=generation_digest,
    )
