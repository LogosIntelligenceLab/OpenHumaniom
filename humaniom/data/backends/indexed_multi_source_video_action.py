"""Indexed multi-source execution backend for video-action training."""

from __future__ import annotations

import bisect
import copy
import ctypes
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import time
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from humaniom.data.storage.errors import MissingEpisodeAssetError, scoped_episode_asset_read
from humaniom.data.vision.errors import VideoDecodeSampleError
import torch.nn.functional as F
import yaml
from torch.utils.data import ConcatDataset, Dataset, Subset, get_worker_info

from humaniom.data.backends.dataset_tree_utils import close_dataset_tree
from humaniom.data.collator import VideoActionDataCollator
from humaniom.data.config.runtime import (
    VideoActionDataConfig,
    apply_source_runtime_profile,
    source_runtime_override,
)
from humaniom.data.sampling import (
    BucketSource,
    MixedShapeBucket,
    SampleRoute,
    ShapeBucket,
)
from humaniom.data.sources.lerobot.plugins.decode_pressure import is_decode_timeout_exception, is_decord_pressure_exception
from humaniom.utils.env import get_project_env

if TYPE_CHECKING:
    from humaniom.data.backends.indexed_lerobot import IndexedMultiLeRobotDataset

try:
    import fcntl
except Exception:  # pragma: no cover
    fcntl = None


_CATALOG_VERSION = 5


def _parse_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _rank_context() -> str:
    return str(os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or "0")


def _stat_signature(path: str | os.PathLike[str], *, content: bytes | None = None) -> dict[str, Any]:
    path = os.path.abspath(os.path.expanduser(str(path)))
    resolved = Path(path).resolve()
    try:
        logical_path = resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        logical_path = resolved.as_posix()
    try:
        digest = hashlib.blake2s()
        size = 0
        if content is None:
            with resolved.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
        else:
            digest.update(content)
            size = len(content)
        return {"path": logical_path, "size": size, "content_digest": digest.hexdigest()}
    except OSError:
        return {"path": logical_path, "missing": True}


def _resolve_dependency_for_signature(dependency: str, *, base_dir: str, kind: str) -> str:
    resolved = os.path.expanduser(str(dependency))
    if os.path.isabs(resolved):
        return os.path.abspath(resolved)

    if kind == "split":
        # Runtime split_json/split_jsons paths are collected relative to the
        # launch cwd, not relative to the leaf yaml file.
        return os.path.abspath(resolved)

    base_candidate = os.path.abspath(os.path.join(base_dir, resolved))
    if kind == "data_path":
        cwd_candidate = os.path.abspath(resolved)
        if os.path.exists(base_candidate):
            return base_candidate
        if os.path.exists(cwd_candidate):
            return cwd_candidate
        return base_candidate

    return base_candidate


@lru_cache(maxsize=128)
def _yaml_dependency_edges(raw_bytes: bytes) -> tuple[tuple[str, str], ...]:
    """Parse the same YAML bytes that identify the current catalog entry."""
    raw = yaml.load(raw_bytes.decode('utf-8'), Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader)) or {}
    if not isinstance(raw, dict):
        return ()
    dependencies: list[tuple[str, str]] = []
    include = raw.get('include')
    if isinstance(include, str):
        dependencies.append((include, 'include'))
    elif isinstance(include, list):
        dependencies.extend((str(value), 'include') for value in include if value)
    dependencies.extend((str(value), 'data_path') for value in list(raw.get('data_paths') or []) if value)
    split_json = raw.get('split_json')
    if split_json:
        dependencies.append((str(split_json), 'split'))
    dependencies.extend((str(value), 'split') for value in list(raw.get('split_jsons') or []) if value)
    return tuple(dependencies)


def _config_dependency_signatures(paths: list[str]) -> list[dict[str, Any]]:
    stack = [os.path.abspath(os.path.expanduser(str(path))) for path in paths]
    seen: set[str] = set()
    signatures: list[dict[str, Any]] = []
    while stack:
        path = stack.pop()
        if path in seen:
            continue
        seen.add(path)
        if not path.endswith((".yaml", ".yml")):
            signatures.append(_stat_signature(path))
            continue
        try:
            content = Path(path).read_bytes()
        except OSError:
            signatures.append(_stat_signature(path))
            continue
        signatures.append(_stat_signature(path, content=content))
        try:
            dependencies = _yaml_dependency_edges(content)
        except yaml.YAMLError:
            continue
        base_dir = os.path.dirname(path)
        for dependency, kind in dependencies:
            stack.append(_resolve_dependency_for_signature(dependency, base_dir=base_dir, kind=kind))
    return sorted(signatures, key=lambda item: str(item.get("path", "")))


@dataclass(frozen=True)
class DataRoute:
    source_idx: int
    route_id: str
    kind: str
    leaf_path: str
    label: str
    source_yaml: str
    config_ordinal: int
    name: str
    repo_id: str | None
    tag: str | None
    length: int
    video_only: bool
    modality: str
    view_count: int
    view_bucket: int
    target_height: int
    target_width: int
    bucket_key: str
    training_mode: str
    resource_key: str = ""
    dataset_mlp_name: str | None = None
    truncate_video_keys: tuple[str, ...] = ()
    source_id: str = ""
    split_mode: str = "train_only"
    split_path: str | None = None
    split_content_digest: str | None = None
    native_record_contract_digest: str = ""
    plugin: str | None = None
    image_preprocessing: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DataRoute":
        data = dict(payload)
        data["truncate_video_keys"] = tuple(data.get("truncate_video_keys") or ())
        return cls(**data)


@dataclass(frozen=True)
class _CatalogScanTask:
    group_args: VideoActionDataConfig
    candidate: dict[str, Any]
    leaf_path: str
    label: str


@dataclass(frozen=True)
class _CatalogRouteDescriptor:
    semantic_key: tuple[Any, ...]
    kind: str
    leaf_path: str
    label: str
    source_yaml: str
    config_ordinal: int
    identifier: str
    tag: str | None
    dataset_mlp_name: str | None
    view_count: int
    target_height: int
    target_width: int
    training_mode: str
    truncate_video_keys: tuple[str, ...]
    source_id: str
    split_mode: str
    split_path: str | None
    split_content_digest: str | None
    config: Any


def _route_key(kind: str, source_yaml: str, config_ordinal: int) -> str:
    return f"{kind}:{os.path.abspath(str(source_yaml))}:{int(config_ordinal)}"


def _catalog_candidate_key(candidate: dict[str, Any]) -> str:
    return _route_key(
        str(candidate["kind"]),
        str(candidate["source_yaml"]),
        int(candidate["config_ordinal"]),
    )


def _load_partial_catalog(path: Path | None) -> dict[str, list[DataRoute]]:
    if path is None or not path.is_file():
        return {}
    cached: dict[str, list[DataRoute]] = {}
    invalid_lines = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                if int(payload.get("version", -1)) != _CATALOG_VERSION:
                    continue
                candidate_key = str(payload["candidate_key"])
                cached[candidate_key] = [DataRoute.from_dict(item) for item in payload.get("routes", [])]
            except Exception:
                invalid_lines += 1
    print(
        "[indexed_multi_source][catalog] "
        f"action=partial_cache_hit path={path} candidates={len(cached)} invalid_lines={invalid_lines}",
        flush=True,
    )
    return cached


def _append_partial_catalog(
    handle: Any,
    *,
    candidate: dict[str, Any],
    routes: list[DataRoute],
) -> None:
    payload = {
        "version": _CATALOG_VERSION,
        "candidate_key": _catalog_candidate_key(candidate),
        "routes": [asdict(route) for route in routes],
    }
    handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")
    handle.flush()


def _validate_view_count(
    *,
    view_count: int,
    name: str,
) -> None:
    allowed = {1, 2, 3, 4}
    if int(view_count) not in allowed:
        raise ValueError(
            f"Indexed multi-source route has unsupported view count: route={name!r} views={view_count} "
            f"allowed={sorted(allowed)}"
        )


def _view_count_from_config(config: Any) -> int:
    return len(getattr(config, "select_video_keys", None) or [])


def _target_size(
    owner: Any,
    source_yaml: str,
    args: VideoActionDataConfig,
    *,
    source_id: str = "",
) -> tuple[int, int]:
    source_sizes = args.source_sizes or {}
    source_size = source_sizes.get(str(source_id)) if source_id else None
    if source_size is not None:
        height = int(getattr(source_size, "height", 0) or 0)
        width = int(getattr(source_size, "width", 0) or 0)
        if height > 0 and width > 0:
            return height, width
    candidates = [owner, getattr(owner, "base_dataset", None)]
    for candidate in candidates:
        resolver = getattr(candidate, "_resolve_video_size_for_source", None)
        if not callable(resolver):
            continue
        try:
            size = resolver(source_yaml)
            if size is not None and int(size[0]) > 0 and int(size[1]) > 0:
                return int(size[0]), int(size[1])
        except Exception:
            pass
    return int(args.video_height or 224), int(args.video_width or 224)


def _catalog_semantic_key(
    kind: str,
    identifier: str,
    tag: str | None,
    video_keys: tuple[str, ...],
) -> tuple[Any, ...]:
    return (
        str(kind),
        str(identifier),
        str(tag or ""),
        tuple(str(key) for key in video_keys),
    )


def _dataset_plan_route_provenance(
    args: VideoActionDataConfig,
    leaf_path: str,
) -> tuple[str, str, str | None, str | None]:
    plan = args.dataset_plan
    if plan is None:
        return "", "train_only", None, None
    resolved_leaf = Path(leaf_path).resolve()
    matches = [
        binding
        for binding in plan.enabled_sources
        if Path(binding.manifest_path).resolve() == resolved_leaf
    ]
    if len(matches) != 1:
        raise ValueError(
            "DATA_PLAN_INDEXED_SOURCE_BINDING_AMBIGUOUS: "
            f"leaf={leaf_path!r} matches={len(matches)}"
        )
    binding = matches[0]
    return (
        str(binding.id),
        str(binding.split.mode),
        str(binding.split.path) if binding.split.path else None,
        (
            str(binding.split.content_digest)
            if binding.split.content_digest
            else None
        ),
    )


def _current_catalog_route_descriptors(
    args: VideoActionDataConfig,
) -> list[_CatalogRouteDescriptor]:
    from humaniom.data.backends.wan_base import WanDatasetBase
    from humaniom.data.backends.multi_source_video import _clone_args_for_leaf, _collect_leaf_data_sources

    descriptors: list[_CatalogRouteDescriptor] = []
    seen: set[tuple[Any, ...]] = set()
    for leaf in _collect_leaf_data_sources(args):
        group_args = _clone_args_for_leaf(args, leaf)
        (
            source_id,
            split_mode,
            split_path,
            split_content_digest,
        ) = _dataset_plan_route_provenance(args, leaf.path)
        leaf_cfg = WanDatasetBase._load_data_configs(group_args)
        WanDatasetBase._apply_lerobot_overrides(leaf_cfg)
        WanDatasetBase._apply_lerobot_policies(leaf_cfg, split=None)
        if not leaf_cfg.has_action:
            raise ValueError(f"Indexed sources require LeRobot action data: {leaf.path}")
        kind = "lerobot"
        for config in leaf_cfg.lerobot_datasets:
            training_mode = "video_action"
            source_yaml = os.path.abspath(str(getattr(config, "_source_yaml", None) or leaf.path))
            config_ordinal = int(getattr(config, "_indexed_config_ordinal", -1))
            if config_ordinal < 0:
                raise ValueError(
                    f"Missing indexed multi-source config ordinal during catalog migration: leaf={leaf.label} kind={kind}"
                )
            identifier = str(getattr(config, "repo_id", None))
            if not identifier or identifier == "None":
                raise ValueError(f"Missing route identifier during catalog migration: leaf={leaf.label} kind={kind}")
            selected_video_keys = tuple(
                str(key) for key in list(getattr(config, "select_video_keys", None) or [])
            )
            view_count = _view_count_from_config(config)
            _validate_view_count(
                view_count=view_count,
                name=identifier,
            )
            tag = str(getattr(config, "tag", "") or "") or None
            semantic_key = _catalog_semantic_key(
                kind,
                identifier,
                tag,
                selected_video_keys,
            )
            target_height, target_width = _target_size(
                None,
                source_yaml,
                args,
                source_id=source_id,
            )
            if semantic_key in seen:
                raise ValueError(
                    "Current YAML still contains duplicate route semantics: "
                    f"kind={kind} leaf={leaf.path} identifier={identifier}"
                )
            seen.add(semantic_key)
            descriptors.append(
                _CatalogRouteDescriptor(
                    semantic_key=semantic_key,
                    kind=kind,
                    leaf_path=os.path.abspath(leaf.path),
                    label=leaf.label,
                    source_yaml=source_yaml,
                    config_ordinal=config_ordinal,
                    identifier=identifier,
                    tag=tag,
                    dataset_mlp_name=str(getattr(config, "dataset_mlp_name", "") or "") or None,
                    view_count=int(view_count),
                    target_height=int(target_height),
                    target_width=int(target_width),
                    training_mode=training_mode,
                    truncate_video_keys=selected_video_keys,
                    source_id=source_id,
                    split_mode=split_mode,
                    split_path=split_path,
                    split_content_digest=split_content_digest,
                    config=config,
                )
            )
    return descriptors


def _catalog_fingerprint_payload_compatible(
    old_payload: dict[str, Any],
    current_fingerprint: dict[str, Any],
) -> None:
    old_fingerprint = old_payload.get("fingerprint") or {}
    for key in ("args", "splits", "leaves"):
        if old_fingerprint.get(key) != current_fingerprint.get(key):
            raise ValueError(f"Catalog fallback fingerprint differs in {key}")
    if "size_map" in old_fingerprint or "size_map" in current_fingerprint:
        if old_fingerprint.get("size_map") != current_fingerprint.get("size_map"):
            raise ValueError(
                "Catalog fallback fingerprint differs in size_map"
            )


def _migrate_fallback_catalog_routes(
    args: VideoActionDataConfig,
    old_payload: dict[str, Any],
    current_fingerprint: dict[str, Any],
) -> list[DataRoute]:
    if int(old_payload.get("version", -1)) not in {
        3,
        4,
        _CATALOG_VERSION,
    }:
        raise ValueError("Catalog fallback version is incompatible")
    old_args = (old_payload.get("fingerprint") or {}).get("args") or {}
    current_args = current_fingerprint.get("args") or {}
    stride_key = "clip_anchor_stride_by_source"
    if old_args.get(stride_key) or current_args.get(stride_key):
        if any(old_args.get(key) != current_args.get(key) for key in ("clip_anchor_stride", stride_key)):
            raise ValueError("Catalog fallback uses a different training clip anchor stride")
    if args.dataset_plan is None:
        _catalog_fingerprint_payload_compatible(
            old_payload,
            current_fingerprint,
        )
    elif (
        "size_map" in (old_payload.get("fingerprint") or {})
        and "size_map" in current_fingerprint
        and (old_payload.get("fingerprint") or {}).get("size_map")
        != current_fingerprint.get("size_map")
    ):
        raise ValueError(
            "Catalog fallback fingerprint differs in size_map"
        )
    old_routes = [DataRoute.from_dict(item) for item in old_payload.get("routes", [])]
    descriptors = _current_catalog_route_descriptors(args)

    old_by_semantic: dict[tuple[Any, ...], list[DataRoute]] = {}
    for route in old_routes:
        identifier = str(route.repo_id or route.name.rsplit("|", 1)[-1])
        key = _catalog_semantic_key(
            route.kind,
            identifier,
            route.tag,
            route.truncate_video_keys,
        )
        old_by_semantic.setdefault(key, []).append(route)

    current_keys = {descriptor.semantic_key for descriptor in descriptors}
    old_keys = set(old_by_semantic)
    extra = sorted(old_keys - current_keys)
    if extra and args.dataset_plan is None:
        raise ValueError(
            "Catalog fallback contains routes absent from current YAML: "
            f"extra={extra[:5]}"
        )
    omitted_current_candidates = len(current_keys - old_keys)

    migrated: list[DataRoute] = []
    duplicate_routes = 0
    for descriptor in descriptors:
        if descriptor.semantic_key not in old_by_semantic:
            continue
        candidates = old_by_semantic[descriptor.semantic_key]
        compatible = [
            route
            for route in candidates
            if _fallback_route_inventory_compatible(route, descriptor)
        ]
        if not compatible:
            raise ValueError(
                "Catalog fallback route inventory contract/modality/view changed: "
                f"key={descriptor.semantic_key} old={[(r.video_only, r.view_count) for r in candidates]} "
                f"current={(False, descriptor.view_count)}"
            )
        compatible.sort(
            key=lambda route: (
                route.dataset_mlp_name == descriptor.dataset_mlp_name,
                route.dataset_mlp_name is not None,
                int(route.config_ordinal),
            ),
            reverse=True,
        )
        selected = compatible[0]
        duplicate_routes += max(len(candidates) - 1, 0)
        route_id = _route_key(descriptor.kind, descriptor.source_yaml, descriptor.config_ordinal)
        modality = "video_action"
        route_data = asdict(selected)
        route_data.update(
            {
                "source_idx": len(migrated),
                "route_id": route_id,
                "kind": descriptor.kind,
                "leaf_path": descriptor.leaf_path,
                "label": descriptor.label,
                "source_yaml": descriptor.source_yaml,
                "config_ordinal": descriptor.config_ordinal,
                "name": f"{descriptor.label}|{descriptor.identifier}",
                "repo_id": descriptor.identifier,
                "tag": descriptor.tag,
                "plugin": getattr(descriptor.config, "plugin", None),
                "image_preprocessing": (getattr(descriptor.config, "meta", None) or {}).get("image_preprocessing"),
                "video_only": False,
                "modality": modality,
                "view_count": descriptor.view_count,
                "target_height": descriptor.target_height,
                "target_width": descriptor.target_width,
                "view_bucket": descriptor.view_count,
                "bucket_key": (
                    f"{descriptor.training_mode}|"
                    f"{descriptor.view_count}view"
                ),
                "training_mode": descriptor.training_mode,
                "resource_key": route_id,
                "dataset_mlp_name": descriptor.dataset_mlp_name,
                "truncate_video_keys": descriptor.truncate_video_keys or selected.truncate_video_keys,
                "source_id": descriptor.source_id,
                "split_mode": descriptor.split_mode,
                "split_path": descriptor.split_path,
                "split_content_digest": descriptor.split_content_digest,
            }
        )
        migrated.append(DataRoute(**route_data))

    print(
        "[indexed_multi_source][catalog] "
        f"action=fingerprint_fallback_migrated old_routes={len(old_routes)} "
        f"routes={len(migrated)} filtered_extra={len(extra)} deduped={duplicate_routes} "
        f"omitted_zero_route_candidates={omitted_current_candidates}",
        flush=True,
    )
    return migrated


def _fallback_route_inventory_compatible(
    route: DataRoute,
    descriptor: _CatalogRouteDescriptor,
) -> bool:
    """Return whether an old route can supply the current sample inventory."""

    if str(route.split_mode) != str(descriptor.split_mode):
        return False
    if (
        str(descriptor.split_mode) == "file"
        and (
            str(route.split_content_digest or "")
            != str(descriptor.split_content_digest or "")
        )
    ):
        return False
    if int(route.view_count) != int(descriptor.view_count):
        return False
    return not route.video_only


def _unwrap_anchor_stride(dataset: Any) -> tuple[Any, int]:
    current = dataset
    stride = 1
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        inner = getattr(current, "dataset", None)
        current_stride = getattr(current, "stride", None)
        if inner is None or current_stride is None:
            break
        stride *= max(int(current_stride), 1)
        current = inner
    return current, int(stride)


def _iter_roots(dataset: Any):
    if dataset is None:
        return
    if isinstance(dataset, Subset):
        yield from _iter_roots(dataset.dataset)
        return
    if isinstance(dataset, ConcatDataset):
        for child in dataset.datasets:
            yield from _iter_roots(child)
        return
    yield dataset


def _append_lerobot_routes(
    out: list[DataRoute],
    *,
    owner: Any,
    leaf_path: str,
    label: str,
    args: VideoActionDataConfig,
) -> None:
    lerobot = getattr(owner, "lerobot_dataset", None)
    if lerobot is None:
        return
    multi, stride = _unwrap_anchor_stride(lerobot)
    children = list(getattr(multi, "_datasets", None) or [])
    configs = list(getattr(multi, "_loaded_data_configs", None) or [])
    if not children or len(children) != len(configs):
        return
    (
        source_id,
        split_mode,
        split_path,
        split_content_digest,
    ) = _dataset_plan_route_provenance(args, leaf_path)

    for child, config in zip(children, configs, strict=True):
        base_length = int(len(child))
        length = int(math.ceil(base_length / max(stride, 1)))
        if length <= 0:
            continue
        source_yaml = os.path.abspath(str(getattr(config, "_source_yaml", None) or leaf_path))
        ordinal = int(getattr(config, "_indexed_config_ordinal", -1))
        if ordinal < 0:
            raise ValueError(f"Missing indexed multi-source config ordinal for repo_id={getattr(config, 'repo_id', None)!r}")
        view_count = _view_count_from_config(config)
        training_mode = "video_action"
        _validate_view_count(
            view_count=view_count,
            name=str(getattr(config, "repo_id", "unknown")),
        )
        view_bucket = view_count
        target_height, target_width = _target_size(
            owner,
            source_yaml,
            args,
            source_id=source_id,
        )
        modality = "video_action"
        route_id = _route_key("lerobot", source_yaml, ordinal)
        out.append(
            DataRoute(
                source_idx=-1,
                route_id=route_id,
                kind="lerobot",
                leaf_path=os.path.abspath(leaf_path),
                label=label,
                source_yaml=source_yaml,
                config_ordinal=ordinal,
                name=f"{label}|{getattr(config, 'repo_id', route_id)}",
                repo_id=str(getattr(config, "repo_id", "") or "") or None,
                tag=str(getattr(config, "tag", "") or "") or None,
                plugin=getattr(config, "plugin", None),
                image_preprocessing=(getattr(config, "meta", None) or {}).get("image_preprocessing"),
                length=length,
                video_only=False,
                modality=modality,
                view_count=int(view_count),
                view_bucket=int(view_bucket),
                target_height=int(target_height),
                target_width=int(target_width),
                bucket_key=f"{training_mode}|{view_bucket}view",
                training_mode=training_mode,
                resource_key=route_id,
                dataset_mlp_name=str(getattr(config, "dataset_mlp_name", "") or "") or None,
                truncate_video_keys=tuple(str(key) for key in list(getattr(config, "select_video_keys", None) or [])),
                source_id=source_id,
                split_mode=split_mode,
                split_path=split_path,
                split_content_digest=split_content_digest,
            )
        )


def _extract_routes_from_dataset(
    dataset: Dataset,
    *,
    leaf_path: str,
    label: str,
    args: VideoActionDataConfig,
) -> list[DataRoute]:
    routes: list[DataRoute] = []
    seen_roots: set[int] = set()
    for root in _iter_roots(dataset):
        if id(root) in seen_roots:
            continue
        seen_roots.add(id(root))
        _append_lerobot_routes(
            routes,
            owner=root,
            leaf_path=leaf_path,
            label=label,
            args=args,
        )
    return routes


def _scan_catalog_candidate(task: _CatalogScanTask) -> list[DataRoute]:
    from humaniom.data.backends.wan_video_action import make_supervised_data_module as make_action_data_module

    candidate = dict(task.candidate)
    route_args = copy.deepcopy(task.group_args)
    route_args._route_index_filter = candidate
    train_dataset = None
    module = None
    try:
        module = make_action_data_module(args=route_args, include_eval=False, build_norm=False)
        train_dataset = module["train_dataset"]

        candidate_routes = _extract_routes_from_dataset(
            train_dataset,
            leaf_path=task.leaf_path,
            label=task.label,
            args=route_args,
        )
        if len(candidate_routes) > 1:
            raise RuntimeError(
                "Indexed multi-source route filter opened more than one route: "
                f"candidate={candidate} routes={[route.route_id for route in candidate_routes]}"
            )
        return candidate_routes
    finally:
        if train_dataset is not None:
            close_dataset_tree(train_dataset)
        del train_dataset, module, route_args
        gc.collect()


def _can_skip_missing_split(task: _CatalogScanTask, exc: BaseException) -> bool:
    from humaniom.data.backends.wan_base import MissingLeRobotSplitRepoError

    return (isinstance(exc, MissingLeRobotSplitRepoError)
            and getattr(task.group_args, "_dataset_plan_missing_repo_policy", "error") == "skip")


def _empty_catalog_candidate_for_missing_split(
    task: _CatalogScanTask,
    exc: BaseException,
) -> list[DataRoute]:
    print(
        "[indexed_multi_source][catalog][warn] "
        f"action=skip_missing_split leaf={task.label} candidate={task.candidate} "
        f"error={type(exc).__name__}: {exc}",
        flush=True,
    )
    return []


def _scan_catalog_candidate_or_empty(task: _CatalogScanTask) -> list[DataRoute]:
    try:
        return _scan_catalog_candidate(task)
    except Exception as exc:
        if _can_skip_missing_split(task, exc):
            return _empty_catalog_candidate_for_missing_split(task, exc)
        raise


def _build_catalog_routes(
    args: VideoActionDataConfig,
    *,
    partial_path: Path | None = None,
) -> list[DataRoute]:
    from humaniom.data.backends.wan_base import WanDatasetBase
    from humaniom.data.backends.multi_source_video import _clone_args_for_leaf, _collect_leaf_data_sources

    leaf_sources = _collect_leaf_data_sources(args)
    routes: list[DataRoute] = []
    total_leaves = len(leaf_sources)
    partial_results = _load_partial_catalog(partial_path)
    partial_handle = None
    if partial_path is not None:
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        partial_handle = partial_path.open("a", encoding="utf-8", buffering=1)
    catalog_workers = max(1, int(args.route_catalog_workers or 8))
    executor: ProcessPoolExecutor | None = None
    if catalog_workers > 1:
        try:
            executor = ProcessPoolExecutor(
                max_workers=catalog_workers,
                mp_context=mp.get_context("spawn"),
            )
            print(
                "[indexed_multi_source][catalog] "
                f"action=parallel_start workers={catalog_workers} max_inflight={catalog_workers * 2}",
                flush=True,
            )
        except Exception as exc:
            print(
                "[indexed_multi_source][catalog][warn] "
                f"action=parallel_start_failed workers={catalog_workers} "
                f"error={type(exc).__name__}: {exc}; fallback=serial",
                flush=True,
            )

    try:
        for leaf_index, leaf in enumerate(leaf_sources):
            group_args = _clone_args_for_leaf(args, leaf)
            leaf_cfg = WanDatasetBase._load_data_configs(group_args)
            if not leaf_cfg.has_action:
                raise ValueError(f"Indexed sources require LeRobot action data: {leaf.path}")
            candidates: list[dict[str, Any]] = []
            for config in leaf_cfg.lerobot_datasets:
                candidates.append(
                    {
                        "kind": "lerobot",
                        "source_yaml": os.path.abspath(
                            str(getattr(config, "_source_yaml", None) or leaf.path)
                        ),
                        "config_ordinal": int(getattr(config, "_indexed_config_ordinal", -1)),
                    }
                )

            for candidate in candidates:
                if int(candidate["config_ordinal"]) < 0:
                    raise ValueError(f"Missing indexed multi-source config ordinal: leaf={leaf.label} candidate={candidate}")

            candidate_results: list[list[DataRoute] | None] = [None] * len(candidates)
            completed_count = 0
            next_progress_log = 25

            def record_result(
                candidate_index: int,
                result: list[DataRoute],
                *,
                persist_partial: bool = True,
            ) -> None:
                nonlocal completed_count, next_progress_log
                candidate_results[candidate_index] = result
                if persist_partial and partial_handle is not None:
                    _append_partial_catalog(
                        partial_handle,
                        candidate=candidates[candidate_index],
                        routes=result,
                    )
                completed_count += 1
                if completed_count >= next_progress_log or completed_count == len(candidates):
                    leaf_routes_so_far = sum(len(value) for value in candidate_results if value is not None)
                    print(
                        "[indexed_multi_source][catalog] "
                        f"action=scan_route leaf_progress={leaf_index + 1}/{total_leaves} "
                        f"route_progress={completed_count}/{len(candidates)} "
                        f"leaf={leaf.label} leaf_routes={leaf_routes_so_far} "
                        f"total_routes={len(routes) + leaf_routes_so_far}",
                        flush=True,
                    )
                    while next_progress_log <= completed_count:
                        next_progress_log += 25

            parallel_indices: list[int] = []
            for candidate_index, candidate in enumerate(candidates):
                cached_result = partial_results.get(_catalog_candidate_key(candidate))
                if cached_result is not None:
                    record_result(candidate_index, cached_result, persist_partial=False)
                    continue
                task = _CatalogScanTask(
                    group_args=group_args,
                    candidate=candidate,
                    leaf_path=leaf.path,
                    label=leaf.label,
                )
                if executor is not None and candidate["kind"] == "lerobot":
                    parallel_indices.append(candidate_index)
                else:
                    record_result(candidate_index, _scan_catalog_candidate_or_empty(task))

            parallel_failed = False
            next_parallel_index = 0
            pending: dict[Future[list[DataRoute]], tuple[int, _CatalogScanTask]] = {}
            max_inflight = max(catalog_workers * 2, 1)

            def submit_parallel_tasks() -> None:
                nonlocal next_parallel_index
                if executor is None or parallel_failed:
                    return
                while len(pending) < max_inflight and next_parallel_index < len(parallel_indices):
                    candidate_index = parallel_indices[next_parallel_index]
                    next_parallel_index += 1
                    task = _CatalogScanTask(
                        group_args=group_args,
                        candidate=candidates[candidate_index],
                        leaf_path=leaf.path,
                        label=leaf.label,
                    )
                    pending[executor.submit(_scan_catalog_candidate, task)] = (candidate_index, task)

            submit_parallel_tasks()
            while pending:
                done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                for future in done:
                    candidate_index, task = pending.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        if _can_skip_missing_split(task, exc):
                            result = _empty_catalog_candidate_for_missing_split(task, exc)
                        else:
                            print(
                                "[indexed_multi_source][catalog][warn] "
                                f"action=parallel_route_retry leaf={leaf.label} "
                                f"candidate={task.candidate} error={type(exc).__name__}: {exc} "
                                "fallback=serial",
                                flush=True,
                            )
                            result = _scan_catalog_candidate_or_empty(task)
                            parallel_failed = True
                    record_result(candidate_index, result)
                submit_parallel_tasks()

            if parallel_failed:
                for candidate_index in parallel_indices[next_parallel_index:]:
                    task = _CatalogScanTask(
                        group_args=group_args,
                        candidate=candidates[candidate_index],
                        leaf_path=leaf.path,
                        label=leaf.label,
                    )
                    record_result(candidate_index, _scan_catalog_candidate_or_empty(task))
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=True)
                    executor = None
                    print(
                        "[indexed_multi_source][catalog][warn] action=parallel_disabled fallback=serial",
                        flush=True,
                    )

            if any(result is None for result in candidate_results):
                missing = [index for index, result in enumerate(candidate_results) if result is None]
                raise RuntimeError(f"Indexed multi-source catalog scan missed candidates: leaf={leaf.label} indices={missing}")

            leaf_route_count = 0
            for result in candidate_results:
                assert result is not None
                routes.extend(result)
                leaf_route_count += len(result)

            print(
                "[indexed_multi_source][catalog] "
                f"action=scan_leaf progress={leaf_index + 1}/{total_leaves} "
                f"leaf={leaf.label} routes={leaf_route_count} total_routes={len(routes)}",
                flush=True,
            )
            del leaf_cfg
            gc.collect()
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        if partial_handle is not None:
            partial_handle.close()

    deduped: list[DataRoute] = []
    seen: set[str] = set()
    for route in routes:
        if route.route_id in seen:
            raise ValueError(f"Duplicate indexed multi-source route id: {route.route_id}")
        seen.add(route.route_id)
        deduped.append(DataRoute(**{**asdict(route), "source_idx": len(deduped)}))
    if not deduped:
        raise ValueError("Indexed multi-source catalog contains no training routes")
    return deduped


def _catalog_fingerprint(
    args: VideoActionDataConfig,
) -> tuple[str, dict[str, Any]]:
    from humaniom.data.backends.wan_base import (
        WanDatasetBase,
        _video_size_map_dependency_paths,
    )
    from humaniom.data.backends.multi_source_video import _collect_leaf_data_sources

    leaves = _collect_leaf_data_sources(args)
    plan = args.dataset_plan
    split_paths = (
        [
            str(binding.split.path)
            for binding in plan.enabled_sources
            if binding.split.mode == "file" and binding.split.path
        ]
        if plan is not None
        else WanDatasetBase._collect_split_json_paths(args)
    )
    size_map_paths = (
        _video_size_map_dependency_paths(
            str(args.dataset_video_size_map_path)
        )
        if args.dataset_video_size_map_path
        else ()
    )
    payload = {
        "version": _CATALOG_VERSION,
        "native_record_contract_version": "v9",  # Preserve published catalog cache keys.
        "dataset_plan_digest": plan.digest() if plan is not None else None,
        "leaves": _config_dependency_signatures([leaf.path for leaf in leaves]),
        "splits": [_stat_signature(path) for path in split_paths],
        "args": {
            "seed": args.seed,
            "clip_anchor_stride": args.clip_anchor_stride,
            "enable_video_only_datasets": False,  # Preserve existing action catalog keys.
            "lazy_data": args.lazy_data,
            "video_backend": args.video_backend,
            "target_action_fps": args.target_action_fps,
            "action_layout": args.action_layout,
            "max_action_dim": args.max_action_dim,
            # Preserve the verified catalog fingerprint for video-action inputs.
            "split_mm": False,
            "source_sizes": {
                str(source_id): {
                    "height": int(size.height),
                    "width": int(size.width),
                }
                for source_id, size in sorted(
                    (args.source_sizes or {}).items()
                )
            },
        },
    }
    source_strides = args.clip_anchor_stride_by_source
    if source_strides:
        payload["args"]["clip_anchor_stride_by_source"] = source_strides
    source_profiles = {
        source_id: profile.to_dict()
        for source_id in args.source_runtime_profiles
        if (profile := source_runtime_override(args, source_id)) is not None
    }
    if source_profiles:
        payload["args"]["source_runtime_overrides"] = source_profiles
    if len(size_map_paths) > 1:
        payload["size_map"] = [
            _stat_signature(path) for path in size_map_paths
        ]
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.blake2s(encoded).hexdigest()[:24], payload


def _catalog_cache_dir(args: VideoActionDataConfig) -> Path:
    configured = str(args.route_catalog_cache_dir or "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path.cwd() / "work_dirs" / "cache" / "true_flat_catalog").resolve()


def _load_catalog(path: Path) -> list[DataRoute]:
    payload = _load_catalog_payload(path)
    return [DataRoute.from_dict(item) for item in payload.get("routes", [])]


def _load_catalog_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("version", -1)) not in {
        3,
        4,
        _CATALOG_VERSION,
    }:
        raise ValueError(f"Unsupported indexed multi-source catalog version in {path}")
    return payload


def _write_catalog(path: Path, routes: list[DataRoute], fingerprint_payload: dict[str, Any]) -> None:
    payload = {
        "version": _CATALOG_VERSION,
        "created_at": time.time(),
        "fingerprint": fingerprint_payload,
        "routes": [asdict(route) for route in routes],
    }
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=True, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _cleanup_catalog_builder_process() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def build_or_load_route_catalog(
    args: VideoActionDataConfig,
) -> tuple[list[DataRoute], Path]:
    cache_dir = _catalog_cache_dir(args)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fingerprint, fingerprint_payload = _catalog_fingerprint(args)
    catalog_path = cache_dir / f"catalog_{fingerprint}.json"
    partial_path = cache_dir / f"catalog_{fingerprint}.partial.jsonl"
    lock_path = cache_dir / f"catalog_{fingerprint}.lock"
    rebuild = _parse_bool(args.route_catalog_rebuild)
    fallback_value = str(args.route_catalog_fallback_path or "").strip()
    fallback_path = Path(fallback_value).expanduser().resolve() if fallback_value else None

    with lock_path.open("a+", encoding="utf-8") as lock_file:
        if fcntl is not None:
            print(
                f"[indexed_multi_source][catalog] action=wait_lock rank={_rank_context()} path={lock_path}",
                flush=True,
            )
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if rebuild:
            try:
                partial_path.unlink()
            except FileNotFoundError:
                pass
        if catalog_path.exists() and not rebuild:
            routes = _load_catalog(catalog_path)
            try:
                partial_path.unlink()
            except FileNotFoundError:
                pass
            print(
                f"[indexed_multi_source][catalog] action=cache_hit rank={_rank_context()} "
                f"path={catalog_path} routes={len(routes)}",
                flush=True,
            )
            return routes, catalog_path

        if fallback_path is not None and fallback_path != catalog_path and fallback_path.is_file() and not rebuild:
            try:
                old_payload = _load_catalog_payload(fallback_path)
                routes = _migrate_fallback_catalog_routes(args, old_payload, fingerprint_payload)
                _write_catalog(catalog_path, routes, fingerprint_payload)
                try:
                    partial_path.unlink()
                except FileNotFoundError:
                    pass
                print(
                    "[indexed_multi_source][catalog] "
                    f"action=fingerprint_fallback source={fallback_path} target={catalog_path} "
                    f"routes={len(routes)} samples={sum(route.length for route in routes)}",
                    flush=True,
                )
                return routes, catalog_path
            except Exception as exc:
                print(
                    "[indexed_multi_source][catalog][warn] "
                    f"action=fingerprint_fallback_rejected source={fallback_path} "
                    f"error={type(exc).__name__}: {exc}; fallback=build",
                    flush=True,
                )

        print(
            f"[indexed_multi_source][catalog] action=build rank={_rank_context()} path={catalog_path}",
            flush=True,
        )
        routes = _build_catalog_routes(args, partial_path=partial_path)
        _write_catalog(catalog_path, routes, fingerprint_payload)
        try:
            partial_path.unlink()
        except FileNotFoundError:
            pass
        _cleanup_catalog_builder_process()
        print(
            f"[indexed_multi_source][catalog] action=build_complete rank={_rank_context()} "
            f"path={catalog_path} routes={len(routes)} samples={sum(route.length for route in routes)}",
            flush=True,
        )
        return routes, catalog_path


class _DatasetPlanEvalSubset(Subset):
    """A bounded DatasetPlan view that preserves source and shape routing."""

    def __init__(
        self,
        dataset: Dataset,
        indices: list[int],
        *,
        source_coverage_key: str,
        source_coverage_group_counts: dict[str, int],
    ) -> None:
        super().__init__(dataset, [int(index) for index in indices])
        self.sampling_plan = dataset.sampling_plan
        self.dataset_plan_digest = getattr(dataset, "dataset_plan_digest", None)
        self.is_source_coverage_eval_subset = True
        self.source_coverage_count = int(len(self))
        self.source_coverage_key = str(source_coverage_key)
        self.source_coverage_group_counts = dict(source_coverage_group_counts)

        routes = tuple(getattr(dataset, "sources", ()) or ())
        route_starts: list[int] = []
        running = 0
        for route in routes:
            route_starts.append(running)
            running += int(route.length)

        selected_by_source: dict[int, list[int]] = {}
        for global_index in self.indices:
            source_index = bisect.bisect_right(route_starts, int(global_index)) - 1
            if source_index < 0 or source_index >= len(routes):
                raise IndexError(
                    f"DatasetPlan eval index is outside source routes: {global_index}"
                )
            local_index = int(global_index) - int(route_starts[source_index])
            selected_by_source.setdefault(source_index, []).append(local_index)

        selected_pairs = {
            (source_index, local_index)
            for source_index, local_indices in selected_by_source.items()
            for local_index in local_indices
        }
        covered_pairs: set[tuple[int, int]] = set()
        subset_buckets: list[ShapeBucket] = []
        for bucket in tuple(getattr(dataset, "shape_buckets", ()) or ()):
            source_index = int(bucket.source_index)
            local_indices = [
                local_index
                for local_index in selected_by_source.get(source_index, ())
                if local_index in bucket.indices
            ]
            if not local_indices:
                continue
            covered_pairs.update(
                (source_index, local_index) for local_index in local_indices
            )
            subset_buckets.append(
                replace(bucket, indices=tuple(sorted(local_indices)))
            )
        missing_pairs = sorted(selected_pairs - covered_pairs)
        if missing_pairs:
            raise ValueError(
                "DatasetPlan eval subset contains samples outside shape buckets: "
                f"count={len(missing_pairs)} examples={missing_pairs[:5]}"
            )

        selected_source_indices = set(selected_by_source)
        self.sources = tuple(
            route
            for source_index, route in enumerate(routes)
            if source_index in selected_source_indices
        )
        self.source_stats = self.sources
        self.shape_buckets = tuple(subset_buckets)
        self._selected_sample_routes = selected_pairs

    def __getitem__(self, index):
        if isinstance(index, SampleRoute):
            pair = (int(index.source_index), int(index.local_index))
            if pair not in self._selected_sample_routes:
                raise IndexError(
                    "DatasetPlan sampler emitted a route outside the eval subset: "
                    f"source_index={pair[0]} local_index={pair[1]}"
                )
            return self.dataset[index]
        return super().__getitem__(index)

    def __getitems__(self, indices):
        return [self[index] for index in indices]


def _balanced_group_quotas(group_lengths: list[int], total: int) -> list[int]:
    quotas = [0] * len(group_lengths)
    remaining = min(max(int(total), 0), sum(group_lengths))
    active = [index for index, length in enumerate(group_lengths) if length > 0]
    while remaining > 0 and active:
        next_active: list[int] = []
        for group_index in active:
            if remaining <= 0:
                break
            if quotas[group_index] >= group_lengths[group_index]:
                continue
            quotas[group_index] += 1
            remaining -= 1
            if quotas[group_index] < group_lengths[group_index]:
                next_active.append(group_index)
        active = next_active
    return quotas


def _eval_subset_with_route_coverage(
    dataset: Dataset,
    count: int,
    seed: int,
    *,
    one_per_route: bool = False,
    coverage_key: str = "route_id",
    source_groups: dict[str, list[str]] | None = None,
) -> Subset | None:
    source_to_group: dict[str, str] = {}
    for group_name, source_ids in (source_groups or {}).items():
        if not isinstance(group_name, str) or not group_name.strip() or not isinstance(source_ids, (list, tuple)) or not source_ids:
            raise ValueError("eval_source_groups requires nonempty group names and source ID lists")
        for source_id in source_ids:
            if not isinstance(source_id, str) or not source_id.strip() or source_id in source_to_group:
                raise ValueError(f"Invalid or repeated eval source group member: {source_id!r}")
            source_to_group[source_id] = group_name
    if source_to_group and not one_per_route:
        raise ValueError("eval_source_groups requires eval_one_sample_per_source=true")
    if source_to_group:
        coverage_key = "dataset_group"
    routes = [route for route in getattr(dataset, "sources", []) if int(getattr(route, "length", 0) or 0) > 0]
    route_starts: list[int] = []
    previous = 0
    for route in routes:
        route_starts.append(int(previous))
        previous += int(route.length)

    coverage_group_keys: list[str] = []
    if bool(one_per_route):
        if coverage_key in {"source_yaml", "semantic_source", "dataset_group"}:
            def source_key(route):
                return str(route.source_yaml or route.leaf_path or route.label or route.route_id)

            # A manifest can contain several independently evaluated tasks.
            tags_by_source: dict[str, set[str]] = {}
            if coverage_key == "semantic_source":
                for route in routes:
                    tags_by_source.setdefault(source_key(route), set()).add(str(getattr(route, "tag", "") or ""))
            group_to_routes: dict[str, list[int]] = {}
            for route_idx, route in enumerate(routes):
                group_name = source_to_group.get(str(getattr(route, "source_id", "")))
                if group_name is not None:
                    key = f"dataset_group::{group_name}"
                else:
                    key = source_key(route)
                    if len(tags_by_source.get(key, ())) > 1:
                        key = f"{key}::{getattr(route, 'tag', '') or ''}"
                group_to_routes.setdefault(key, []).append(route_idx)
            coverage_group_keys = list(group_to_routes)
            coverage_groups = list(group_to_routes.values())
        else:
            coverage_group_keys = [str(route.route_id) for route in routes]
            coverage_groups = [[route_idx] for route_idx in range(len(routes))]
        requested = max(int(count), 0)
        keep = min(
            requested if requested > 0 else len(coverage_groups),
            int(len(dataset)),
        )
    else:
        keep = min(max(int(count), 0), int(len(dataset)))
    if keep <= 0:
        return None
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    group_rng = random.Random(int(seed))
    selected: set[int] = set()
    selected_group_counts: dict[str, int] = {}
    if bool(one_per_route):
        group_lengths = [
            sum(int(routes[route_idx].length) for route_idx in group)
            for group in coverage_groups
        ]
        quotas = _balanced_group_quotas(group_lengths, keep)
        for group_key, group, quota in zip(
            coverage_group_keys,
            coverage_groups,
            quotas,
            strict=True,
        ):
            if quota <= 0:
                continue
            group_lengths = [int(routes[route_idx].length) for route_idx in group]
            group_length = int(sum(group_lengths))
            if group_length <= 0:
                continue
            for local_in_group in sorted(
                group_rng.sample(range(group_length), quota)
            ):
                cursor = 0
                selected_route_idx = int(group[-1])
                selected_local = 0
                for route_idx, route_length in zip(
                    group,
                    group_lengths,
                    strict=True,
                ):
                    if local_in_group < cursor + route_length:
                        selected_route_idx = int(route_idx)
                        selected_local = int(local_in_group - cursor)
                        break
                    cursor += int(route_length)
                selected.add(int(route_starts[selected_route_idx] + selected_local))
                selected_group_counts[group_key] = (
                    int(selected_group_counts.get(group_key, 0)) + 1
                )
    else:
        for route_idx, route in enumerate(routes):
            route_length = int(route.length)
            if route_length <= 0:
                continue
            if len(selected) >= keep:
                break
            local = int(torch.randint(0, route_length, (1,), generator=generator).item())
            selected.add(int(route_starts[route_idx] + local))
    if len(selected) < keep:
        total = int(len(dataset))
        attempts = max(keep * 16, 128)
        for _ in range(attempts):
            selected.add(int(torch.randint(0, total, (1,), generator=generator).item()))
            if len(selected) >= keep:
                break
        cursor = int(seed) % max(total, 1)
        while len(selected) < keep:
            selected.add(cursor)
            cursor = (cursor + 1) % total
    selected_indices = sorted(selected)[:keep]
    if (
        bool(one_per_route)
        and getattr(dataset, "sampling_plan", None) is not None
        and getattr(dataset, "shape_buckets", None)
    ):
        subset = _DatasetPlanEvalSubset(
            dataset,
            selected_indices,
            source_coverage_key=coverage_key,
            source_coverage_group_counts=selected_group_counts,
        )
    else:
        subset = Subset(dataset, selected_indices)
    if bool(one_per_route):
        subset.is_source_coverage_eval_subset = True
        subset.source_coverage_count = int(len(subset))
        subset.source_coverage_key = str(coverage_key)
        subset.source_coverage_group_counts = dict(selected_group_counts)
    return subset


@dataclass(frozen=True)
class ShapeBucketSpec:
    bucket_id: int
    name: str
    modality: str
    view_count: int
    training_mode: str
    source_indices: tuple[int, ...]
    cumulative_sizes: tuple[int, ...]
    length: int

    def locate(self, flat_index: int) -> tuple[int, int]:
        if self.length <= 0:
            raise IndexError(f"Cannot locate a sample in empty bucket {self.name}")
        flat_index = int(flat_index) % int(self.length)
        position = bisect.bisect_right(self.cumulative_sizes, flat_index)
        previous = 0 if position == 0 else int(self.cumulative_sizes[position - 1])
        return int(self.source_indices[position]), int(flat_index - previous)


_BUCKET_LAYOUT = (
    ("video_action", 1, "video_action", "VA_1VIEW"),
    ("video_action", 2, "video_action", "VA_2VIEW"),
    ("video_action", 3, "video_action", "VA_3VIEW"),
    ("video_action", 4, "video_action", "VA_4VIEW"),
)


def build_shape_bucket_specs(sources) -> list[ShapeBucketSpec]:
    grouped: dict[tuple[str, int, str], list[int]] = {key[:3]: [] for key in _BUCKET_LAYOUT}
    for source_index, source in enumerate(sources):
        if getattr(source, "video_only", False):
            raise ValueError("Indexed sources require LeRobot action data")
        modality = "video_action"
        training_mode = str(getattr(source, "training_mode", modality) or modality)
        view_count = int(getattr(source, "view_bucket", 0) or getattr(source, "view_count", 0) or 0)
        key = (modality, view_count, training_mode)
        if key not in grouped:
            raise ValueError(
                "Indexed multi-source dataset requires 1-4 action views or 1-2 video views; "
                f"source={getattr(source, 'name', source_index)!r} modality={modality} "
                f"training_mode={training_mode} views={view_count}"
            )
        if int(getattr(source, "length", 0) or 0) > 0:
            grouped[key].append(int(source_index))

    buckets: list[ShapeBucketSpec] = []
    for bucket_id, (modality, view_count, training_mode, name) in enumerate(_BUCKET_LAYOUT):
        source_indices = tuple(grouped[(modality, view_count, training_mode)])
        cumulative: list[int] = []
        total = 0
        for source_index in source_indices:
            total += int(getattr(sources[source_index], "length", 0) or 0)
            cumulative.append(total)
        buckets.append(
            ShapeBucketSpec(
                bucket_id=int(bucket_id),
                name=name,
                modality=modality,
                view_count=int(view_count),
                training_mode=training_mode,
                source_indices=source_indices,
                cumulative_sizes=tuple(cumulative),
                length=int(total),
            )
        )
    return buckets


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(int(a))


def _coprime_step(length: int, generator: torch.Generator) -> int:
    length = max(int(length), 1)
    if length <= 2:
        return 1
    for _ in range(64):
        step = int(torch.randint(1, length, (1,), generator=generator).item())
        if _gcd(step, length) == 1:
            return step
    return 1


def _cover_batch_count(length: int, *, global_batch_size: int) -> int:
    length = max(int(length), 0)
    global_batch_size = max(int(global_batch_size), 1)
    if length <= 0:
        return 0
    return int(math.ceil(float(length) / float(global_batch_size)))


def _solve_cover_weighted_total(cover_batches: list[int], prob: np.ndarray) -> int:
    cover = [max(int(value), 0) for value in cover_batches]
    total_cover = int(sum(cover))
    if total_cover <= 0:
        return 0
    weights = np.asarray(prob, dtype=np.float64)
    if weights.size != len(cover) or float(weights.sum()) <= 0.0:
        return total_cover
    weights = weights / float(weights.sum())

    budget = float(total_cover)
    for _ in range(256):
        required = 0.0
        for idx, min_batches in enumerate(cover):
            required += max(float(min_batches), float(weights[idx]) * budget)
        if required <= budget + 1e-6:
            break
        budget = float(required)
    return max(total_cover, int(math.ceil(budget)))


def _allocate_cover_weighted_counts(cover_batches: list[int], prob: np.ndarray, total: int) -> list[int]:
    cover = [max(int(value), 0) for value in cover_batches]
    total = max(int(total), 0)
    if total <= 0 or not cover:
        return [0 for _ in cover]
    weights = np.asarray(prob, dtype=np.float64)
    if weights.size != len(cover) or float(weights.sum()) <= 0.0:
        counts = cover[:]
        if counts:
            counts[0] += max(total - sum(counts), 0)
        return counts
    weights = weights / float(weights.sum())

    exact = weights * float(total)
    counts = [max(int(cover[idx]), int(math.floor(float(exact[idx])))) for idx in range(len(cover))]
    assigned = int(sum(counts))
    if assigned > total:
        deficit = int(assigned - total)
        order = sorted(
            range(len(counts)),
            key=lambda idx: (counts[idx] - cover[idx], float(counts[idx]) - float(exact[idx])),
            reverse=True,
        )
        for idx in order:
            if deficit <= 0:
                break
            removable = max(int(counts[idx] - cover[idx]), 0)
            if removable <= 0:
                continue
            take = min(removable, deficit)
            counts[idx] -= int(take)
            deficit -= int(take)
        assigned = int(sum(counts))

    remaining = int(total - assigned)
    if remaining > 0:
        order = sorted(
            range(len(counts)),
            key=lambda idx: float(exact[idx]) - math.floor(float(exact[idx])),
            reverse=True,
        )
        if not order:
            return counts
        cursor = 0
        while remaining > 0:
            counts[order[cursor % len(order)]] += 1
            cursor += 1
            remaining -= 1
    return counts


class ShapeBucketBatchSampler:
    """Mode-aware bucket sampler with source-level weighting and VA coverage."""

    def __init__(
        self,
        dataset: Any,
        *,
        batch_size: int,
        world_size: int,
        rank: int,
        seed: int,
        alpha: float = 0.6,
        min_prob: float = 0.0,
        drop_last: bool = True,
    ) -> None:
        if not bool(getattr(dataset, "is_indexed_multi_source_dataset", False)):
            raise TypeError("ShapeBucketBatchSampler requires a indexed multi-source dataset protocol")
        if not hasattr(dataset, "sources") or not hasattr(dataset, "shape_bucket_specs"):
            raise TypeError("ShapeBucketBatchSampler requires sources and shape_bucket_specs attributes")
        self.dataset = dataset
        self.batch_size = max(int(batch_size), 1)
        self.world_size = max(int(world_size), 1)
        self.rank = int(rank)
        self.seed = int(seed)
        self.alpha = float(alpha)
        self.min_prob = max(float(min_prob), 0.0)
        self.drop_last = bool(drop_last)
        self.global_batch_size = int(self.batch_size * self.world_size)
        args = getattr(dataset, "args", None)
        mixed_source_batch = args.indexed_multi_source_mixed_source_batch
        self.mixed_source_batch = _parse_bool(mixed_source_batch)
        self.epoch = 0
        self._start_batch_offset = 0
        self._buckets = list(dataset.shape_bucket_specs)
        self._cached_epoch: int | None = None
        self._cached_plan: np.ndarray | None = None
        self._cached_bucket_source_plans: list[np.ndarray] | None = None
        self._cached_source_orders: list[tuple[int, int]] | None = None
        self._source_probs = [self._compute_bucket_source_prob(bucket) for bucket in self._buckets]
        self._source_cover_batches = [self._compute_bucket_source_cover_batches(bucket) for bucket in self._buckets]
        self._bucket_effective_weights = [
            float(sum(max(int(getattr(dataset.sources[source_idx], "length", 0) or 0), 1) ** float(self.alpha)
                      for source_idx in bucket.source_indices))
            for bucket in self._buckets
        ]
        self._bucket_source_target_counts = self._compute_bucket_source_target_counts()
        self._target_counts = [int(sum(values)) for values in self._bucket_source_target_counts]
        self._rank_batches = int(sum(self._target_counts))
        if self._rank_batches <= 0:
            raise ValueError("Indexed multi-source sampler has no non-empty training bucket")

    def _compute_bucket_source_cover_batches(self, bucket: ShapeBucketSpec) -> list[int]:
        return [
            _cover_batch_count(
                int(getattr(self.dataset.sources[source_idx], "length", 0) or 0),
                global_batch_size=self.global_batch_size,
            )
            for source_idx in bucket.source_indices
        ]

    def _compute_bucket_source_prob(self, bucket: ShapeBucketSpec) -> np.ndarray:
        if not bucket.source_indices:
            return np.zeros((0,), dtype=np.float64)
        lengths = np.asarray(
            [max(int(getattr(self.dataset.sources[source_idx], "length", 0) or 0), 1) for source_idx in bucket.source_indices],
            dtype=np.float64,
        )
        weights = np.power(lengths, float(self.alpha)).astype(np.float64, copy=False)
        total = float(weights.sum())
        if total <= 0.0:
            prob = np.full((len(bucket.source_indices),), 1.0 / float(len(bucket.source_indices)), dtype=np.float64)
        else:
            prob = weights / total
        if self.min_prob > 0.0 and self.min_prob * len(prob) < 1.0 and float(prob.sum()) > 0.0:
            prob = prob * (1.0 - self.min_prob * len(prob)) + self.min_prob
            prob = prob / float(prob.sum())
        return prob.astype(np.float64, copy=False)

    def _compute_bucket_source_target_counts(self) -> list[list[int]]:
        va_ids = [idx for idx, bucket in enumerate(self._buckets) if bucket.modality == "video_action" and bucket.length]
        source_counts = [[0 for _ in bucket.source_indices] for bucket in self._buckets]

        for idx in va_ids:
            total = _solve_cover_weighted_total(self._source_cover_batches[idx], self._source_probs[idx])
            source_counts[idx] = _allocate_cover_weighted_counts(
                self._source_cover_batches[idx],
                self._source_probs[idx],
                total,
            )
        return source_counts

    def set_epoch(self, epoch: int) -> None:
        epoch = int(epoch)
        if epoch != self.epoch:
            self._cached_epoch = None
            self._cached_plan = None
            self._cached_bucket_source_plans = None
            self._cached_source_orders = None
        self.epoch = epoch

    def set_start_batch_offset(self, offset: int) -> None:
        self._start_batch_offset = max(int(offset), 0)

    def __len__(self) -> int:
        return int(self._rank_batches)

    @property
    def bucket_stats(self) -> list[tuple[str, int, float]]:
        total = max(sum(self._target_counts), 1)
        return [
            (bucket.name, int(bucket.length), float(self._target_counts[idx]) / float(total))
            for idx, bucket in enumerate(self._buckets)
            if bucket.length > 0
        ]

    def _epoch_plan(self) -> tuple[np.ndarray, list[np.ndarray], list[tuple[int, int]]]:
        if (
            self._cached_epoch == self.epoch
            and self._cached_plan is not None
            and self._cached_bucket_source_plans is not None
            and self._cached_source_orders is not None
        ):
            return self._cached_plan, self._cached_bucket_source_plans, self._cached_source_orders

        plan = np.concatenate(
            [np.full((count,), idx, dtype=np.uint8) for idx, count in enumerate(self._target_counts) if count > 0]
        )
        rng = np.random.default_rng(self.seed + self.epoch)
        rng.shuffle(plan)

        source_plans: list[np.ndarray] = []
        for bucket_idx, bucket in enumerate(self._buckets):
            count = int(self._target_counts[bucket_idx])
            if count <= 0 or len(bucket.source_indices) == 0:
                source_plans.append(np.zeros((0,), dtype=np.int64))
                continue
            source_counts = self._bucket_source_target_counts[bucket_idx]
            source_plan = np.concatenate(
                [
                    np.full((source_count,), source_pos, dtype=np.int64)
                    for source_pos, source_count in enumerate(source_counts)
                    if source_count > 0
                ]
            )
            if int(source_plan.size) != count:
                padded = np.resize(source_plan, count) if source_plan.size else np.zeros((count,), dtype=np.int64)
                source_plan = padded.astype(np.int64, copy=False)
            rng.shuffle(source_plan)
            source_plans.append(source_plan)

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed + self.epoch + 0x5F3759DF)
        source_orders: list[tuple[int, int]] = []
        for source in self.dataset.sources:
            length = max(int(getattr(source, "length", 0) or 0), 1)
            start = int(torch.randint(0, length, (1,), generator=generator).item()) if length > 1 else 0
            source_orders.append((start, _coprime_step(length, generator)))
        self._cached_epoch = self.epoch
        self._cached_plan = plan
        self._cached_bucket_source_plans = source_plans
        self._cached_source_orders = source_orders
        return plan, source_plans, source_orders

    @staticmethod
    def _permute(position: int, *, start: int, step: int, length: int) -> int:
        return int((int(start) + int(position) * int(step)) % max(int(length), 1))

    def _source_local_index(
        self,
        source_index: int,
        position: int,
        source_orders: list[tuple[int, int]],
    ) -> int:
        source = self.dataset.sources[int(source_index)]
        source_length = max(int(getattr(source, "length", 0) or 0), 1)
        start, step = source_orders[int(source_index)]
        return self._permute(position, start=start, step=step, length=source_length)

    def _mixed_global_source_indices(
        self,
        *,
        bucket_id: int,
        bucket: ShapeBucketSpec,
        batch_index: int,
    ) -> np.ndarray:
        source_indices = np.asarray(bucket.source_indices, dtype=np.int64)
        if int(source_indices.size) <= 0:
            return np.zeros((0,), dtype=np.int64)
        if int(source_indices.size) == 1:
            return np.full((self.global_batch_size,), int(source_indices[0]), dtype=np.int64)
        seed = (
            int(self.seed)
            + int(self.epoch) * 1_000_003
            + int(batch_index) * 9_176
            + 0x9E3779B9
        ) % (2**32)
        rng = np.random.default_rng(seed)
        positions = rng.choice(
            int(source_indices.size),
            size=int(self.global_batch_size),
            replace=True,
            p=self._source_probs[int(bucket_id)],
        )
        return source_indices[positions]

    def _mixed_source_offsets_until(self, plan: np.ndarray, start_offset: int) -> list[int]:
        source_offsets = [0 for _ in self.dataset.sources]
        for batch_index in range(int(start_offset)):
            bucket_id = int(plan[batch_index])
            bucket = self._buckets[bucket_id]
            global_source_indices = self._mixed_global_source_indices(
                bucket_id=bucket_id,
                bucket=bucket,
                batch_index=batch_index,
            )
            if int(global_source_indices.size) <= 0:
                continue
            counts = np.bincount(global_source_indices, minlength=len(self.dataset.sources))
            for source_index, count in enumerate(counts.tolist()):
                if count:
                    source_offsets[int(source_index)] += int(count)
        return source_offsets

    def __iter__(self):
        plan, source_plans, source_orders = self._epoch_plan()
        start_offset = min(max(int(self._start_batch_offset), 0), int(plan.size))
        ordinals = np.bincount(plan[:start_offset], minlength=len(self._buckets)).astype(np.int64, copy=False)
        source_sample_offsets: list[int] | None = None
        source_batch_offsets: list[int] | None = None
        if self.mixed_source_batch:
            source_sample_offsets = self._mixed_source_offsets_until(plan, start_offset)
        else:
            source_batch_offsets = [0 for _ in self.dataset.sources]
            for bucket_id, skipped in enumerate(ordinals.tolist()):
                skipped = int(skipped)
                if skipped <= 0:
                    continue
                bucket = self._buckets[bucket_id]
                source_plan = source_plans[bucket_id]
                if source_plan.size <= 0:
                    continue
                skipped_source_counts = np.bincount(
                    source_plan[: min(skipped, int(source_plan.size))],
                    minlength=len(bucket.source_indices),
                )
                for source_pos, count in enumerate(skipped_source_counts.tolist()):
                    if count:
                        source_batch_offsets[int(bucket.source_indices[source_pos])] += int(count)

        for batch_index in range(start_offset, int(plan.size)):
            bucket_id = int(plan[batch_index])
            bucket = self._buckets[bucket_id]
            bucket_ordinal = int(ordinals[bucket_id])
            ordinals[bucket_id] += 1
            source_plan = source_plans[bucket_id]
            if bucket_ordinal >= int(source_plan.size):
                continue
            source_pos = int(source_plan[bucket_ordinal])
            reference_source_index = int(bucket.source_indices[source_pos])
            reference_source = self.dataset.sources[reference_source_index]
            target_height = int(getattr(reference_source, "target_height", 0) or 0)
            target_width = int(getattr(reference_source, "target_width", 0) or 0)
            if target_height <= 0 or target_width <= 0:
                raise ValueError(
                    f"Invalid target size for reference source={getattr(reference_source, 'name', reference_source_index)!r}: "
                    f"{target_height}x{target_width}"
                )

            local_begin = int(self.rank * self.batch_size)
            batch = []
            if self.mixed_source_batch:
                if source_sample_offsets is None:
                    raise RuntimeError("mixed source offsets were not initialized")
                global_source_indices = self._mixed_global_source_indices(
                    bucket_id=bucket_id,
                    bucket=bucket,
                    batch_index=batch_index,
                )
                counts = np.bincount(global_source_indices, minlength=len(self.dataset.sources))
                prefix_counts = np.bincount(
                    global_source_indices[:local_begin],
                    minlength=len(self.dataset.sources),
                ).tolist()
                for local_offset in range(local_begin, local_begin + self.batch_size):
                    source_index = int(global_source_indices[local_offset])
                    source_local_index = self._source_local_index(
                        source_index,
                        int(source_sample_offsets[source_index]) + int(prefix_counts[source_index]),
                        source_orders,
                    )
                    prefix_counts[source_index] += 1
                    batch.append(
                        (
                            int(source_index),
                            int(source_local_index),
                            int(target_height),
                            int(target_width),
                            int(bucket_id),
                            int(reference_source_index),
                        )
                    )
                for source_index, count in enumerate(counts.tolist()):
                    if count:
                        source_sample_offsets[int(source_index)] += int(count)
            else:
                if source_batch_offsets is None:
                    raise RuntimeError("source batch offsets were not initialized")
                source_index = int(reference_source_index)
                source_batch_offset = int(source_batch_offsets[source_index])
                source_batch_offsets[source_index] = source_batch_offset + 1
                global_begin = int(source_batch_offset * self.global_batch_size)
                for local_offset in range(local_begin, local_begin + self.batch_size):
                    source_local_index = self._source_local_index(
                        source_index,
                        global_begin + local_offset,
                        source_orders,
                    )
                    batch.append(
                        (
                            int(source_index),
                            int(source_local_index),
                            int(target_height),
                            int(target_width),
                            int(bucket_id),
                            int(reference_source_index),
                        )
                    )
            yield batch


class ShapeAwareVideoActionCollator:
    """Resize heterogeneous source outputs to the reference source size before stack."""

    _VIDEO_KEYS = (
        "current_video",
        "sparse_history_video",
        "future_video",
    )
    _DEBUG_META_KEYS = (
        "_flat_source_index",
        "_flat_local_index",
        "_flat_route_id",
        "_flat_source_yaml",
        "_flat_repo_id",
        "_flat_view_count",
        "_flat_view_bucket",
        "_flat_training_mode",
        "_flat_video_keys",
        "_flat_target_height",
        "_flat_target_width",
        "_indexed_multi_source_bucket_id",
        "_flat_reference_source_index",
        "source_yaml",
        "repo_id",
        "dataset_mlp_name",
        "episode_index",
        "frame_index",
        "base_index",
        "task_index",
        "video_keys",
    )

    def __init__(self, base_collator) -> None:
        self.base_collator = base_collator

    def with_base_collator(self, base_collator):
        """Return the same routing/resize wrapper around a new leaf collator."""

        return type(self)(base_collator)

    def _video_output_dtype(self, value: torch.Tensor) -> torch.dtype:
        resolver = getattr(self.base_collator, "_collate_video_dtype", None)
        if callable(resolver) and value.is_floating_point():
            target_dtype = resolver()
            if target_dtype is not None:
                return target_dtype
        return value.dtype

    def _resize_video(self, value: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        if not torch.is_tensor(value) or value.ndim != 4:
            raise TypeError(f"Expected a 4D video tensor, got {type(value).__name__} shape={getattr(value, 'shape', None)}")
        target_height, target_width = int(target_size[0]), int(target_size[1])
        output_dtype = self._video_output_dtype(value)
        if tuple(value.shape[-2:]) == (target_height, target_width):
            return value.to(dtype=output_dtype) if value.dtype != output_dtype else value
        if int(value.shape[1]) == 0:
            return value.new_empty(
                (int(value.shape[0]), 0, target_height, target_width),
                dtype=output_dtype,
            )
        resized = F.interpolate(
            value.to(dtype=torch.float32),
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False,
        )
        return resized.to(dtype=output_dtype)

    @staticmethod
    def _rank_worker() -> tuple[str, str]:
        rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or "unknown"
        try:
            worker_info = torch.utils.data.get_worker_info()
            worker = str(worker_info.id) if worker_info is not None else "main"
        except Exception:
            worker = "unknown"
        return str(rank), worker

    @staticmethod
    def _tensor_shape(value) -> str:
        if torch.is_tensor(value):
            return "x".join(str(int(dim)) for dim in value.shape)
        return type(value).__name__

    def _debug_rows(self, examples: list[dict]) -> list[dict]:
        rows: list[dict] = []
        for sample_idx, example in enumerate(examples):
            row = {"sample": int(sample_idx)}
            for key in self._DEBUG_META_KEYS:
                value = example.get(key, None)
                if value is not None:
                    try:
                        if hasattr(value, "item"):
                            value = value.item()
                    except Exception:
                        pass
                    row[key] = value
            for key in self._VIDEO_KEYS:
                if key in example:
                    row[f"{key}_shape"] = self._tensor_shape(example.get(key))
            rows.append(row)
        return rows

    @staticmethod
    def _format_debug_row(row: dict) -> str:
        ordered = [
            "sample",
            "_indexed_multi_source_bucket_id",
            "_flat_source_index",
            "_flat_local_index",
            "_flat_view_bucket",
            "_flat_training_mode",
            "_flat_view_count",
            "_flat_video_keys",
            "_flat_target_height",
            "_flat_target_width",
            "_flat_reference_source_index",
            "repo_id",
            "_flat_repo_id",
            "source_yaml",
            "_flat_source_yaml",
            "dataset_mlp_name",
            "episode_index",
            "frame_index",
            "base_index",
            "task_index",
            "video_keys",
            "_flat_route_id",
            "current_video_shape",
            "sparse_history_video_shape",
            "future_video_shape",
        ]
        parts = []
        for key in ordered:
            if key not in row:
                continue
            value = row[key]
            if isinstance(value, str):
                value = value.replace("\n", "\\n")
            parts.append(f"{key}={value}")
        return " ".join(parts)

    def _log_shape_error(
        self,
        *,
        stage: str,
        rows: list[dict],
        target_sizes,
        bucket_ids,
        exc: BaseException,
    ) -> None:
        rank, worker = self._rank_worker()
        print(
            "[indexed_multi_source_collate][shape_error] "
            f"stage={stage} rank={rank} worker={worker} batch_size={len(rows)} "
            f"target_sizes={sorted(target_sizes)} bucket_ids={sorted(bucket_ids)} "
            f"error={type(exc).__name__}: {exc}",
            flush=True,
        )
        for row in rows:
            print(f"[indexed_multi_source_collate][sample] {self._format_debug_row(row)}", flush=True)

    def __call__(self, examples: list[dict]) -> dict:
        if not examples:
            return self.base_collator(examples)
        # Collation strips the private routing fields and may resize video
        # tensors.  Keep those mutations local to this invocation: eval sample
        # generation first collates an example to inspect its visual signature
        # and then collates the same example again for generation.  Mutating the
        # caller-owned mapping made the second pass lose its target size and
        # fail with ``invalid target size: (0, 0)``.
        examples = [dict(example) for example in examples]
        debug_rows = self._debug_rows(examples)
        target_sizes = {
            (int(example.get("_flat_target_height", 0)), int(example.get("_flat_target_width", 0)))
            for example in examples
        }
        bucket_ids = {int(example.get("_indexed_multi_source_bucket_id", -1)) for example in examples}
        if len(target_sizes) != 1 or len(bucket_ids) != 1:
            exc = ValueError(
                f"Indexed multi-source batch invariant violated: target_sizes={sorted(target_sizes)} bucket_ids={sorted(bucket_ids)}"
            )
            self._log_shape_error(stage="bucket_invariant", rows=debug_rows, target_sizes=target_sizes, bucket_ids=bucket_ids, exc=exc)
            raise exc
        target_size = next(iter(target_sizes))
        if min(target_size) <= 0:
            exc = ValueError(f"Indexed multi-source batch has invalid target size: {target_size}")
            self._log_shape_error(stage="target_size", rows=debug_rows, target_sizes=target_sizes, bucket_ids=bucket_ids, exc=exc)
            raise exc

        for example in examples:
            example.pop("_flat_target_height", None)
            example.pop("_flat_target_width", None)
            example.pop("_indexed_multi_source_bucket_id", None)
            example.pop("_flat_reference_source_index", None)
            example.pop("_flat_source_index", None)
            example.pop("_flat_local_index", None)
            example.pop("_flat_route_id", None)
            example.pop("_flat_source_yaml", None)
            example.pop("_flat_repo_id", None)
            example.pop("_flat_view_count", None)
            example.pop("_flat_view_bucket", None)
            example.pop("_flat_training_mode", None)
            example.pop("_flat_video_keys", None)
            for key in self._VIDEO_KEYS:
                value = example.get(key)
                if value is not None:
                    example[key] = self._resize_video(value, target_size)
        try:
            return self.base_collator(examples)
        except Exception as exc:
            self._log_shape_error(
                stage="base_collator",
                rows=debug_rows,
                target_sizes=target_sizes,
                bucket_ids=bucket_ids,
                exc=exc,
            )
            raise


@dataclass(frozen=True)
class _IndexedRouteBinding:
    dataset: Dataset
    global_offset: int
    base_length: int
    stride: int

    def base_index(self, local_index: int) -> int:
        return min(int(local_index) * self.stride, self.base_length - 1)


class _EpisodeQuarantine:
    """Keep verified omissions across DataLoader worker restarts on this rank."""

    def __init__(self, route_count: int):
        context = mp.get_context("spawn")
        self._affected = context.RawArray("b", route_count)
        self._entries = context.Array("q", 1 + 2 * 1024)

    def affects(self, source_index: int) -> bool:
        return bool(self._affected[source_index])

    @staticmethod
    def _contains(entries, source_index: int, episode_index: int) -> bool:
        return any(
            entries[i] == source_index and entries[i + 1] == episode_index
            for i in range(1, 1 + 2 * entries[0], 2)
        )

    def contains(self, source_index: int, episode_index: int) -> bool:
        with self._entries.get_lock():
            return self._contains(self._entries.get_obj(), source_index, episode_index)

    def add(self, source_index: int, episode_index: int) -> bool:
        with self._entries.get_lock():
            entries = self._entries.get_obj()
            if self._contains(entries, source_index, episode_index):
                return False
            pos = 1 + 2 * entries[0]
            if pos + 1 >= len(entries):
                raise RuntimeError("Episode quarantine exhausted; check the integrity of the mounted training sources")
            entries[pos], entries[pos + 1] = source_index, episode_index
            entries[0] += 1
            self._affected[source_index] = 1
            return True


def _project_env_flag(suffix: str, default: bool = False) -> bool:
    value = get_project_env(suffix)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _unique_leaf_paths(routes: list[DataRoute]) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    for route in routes:
        path = os.path.abspath(str(route.leaf_path))
        if path in seen:
            continue
        seen.add(path)
        paths.append(path)
    return paths


def _group_args(
    args: VideoActionDataConfig,
    routes: list[DataRoute],
    cache_path: str,
) -> VideoActionDataConfig:
    group_args = copy.deepcopy(args)
    leaf_paths = _unique_leaf_paths(routes)
    group_args.data_paths = leaf_paths
    if hasattr(group_args, "data_path"):
        group_args.data_path = leaf_paths[0] if len(leaf_paths) == 1 else None
    group_args.clip_anchor_stride = 1
    group_args.eval_from_train_subset = False
    group_args.train_eval_subset_size = 0
    group_args._strict_source_local_retry = True
    # Preserve the planned sample when cross-route fallback is disabled too.
    # Decoder retries belong to the same request; exhausted transient errors
    # must reach this owner instead of triggering a lower-level random sample.
    group_args._defer_transient_decode_retry_to_parent = True
    group_args._lerobot_index_path = str(cache_path)
    group_args._lerobot_index_route_ids = [route.route_id for route in routes if route.kind == "lerobot"]
    group_args.source_video_sizes_by_yaml = {
        os.path.abspath(route.source_yaml): (int(route.target_height), int(route.target_width))
        for route in routes if route.kind == 'lerobot'
    }
    group_args.dataset_plan = None
    if hasattr(group_args, "split_json"):
        group_args.split_json = None
    if hasattr(group_args, "split_jsons"):
        group_args.split_jsons = []
    if hasattr(group_args, "split_apply_tags"):
        group_args.split_apply_tags = []

    policies = list(getattr(group_args, "_lerobot_runtime_policies", None) or [])
    for route in routes:
        if route.kind != "lerobot" or not route.truncate_video_keys:
            continue
        policies.append(
            {
                "match": {
                    "source": route.source_yaml,
                    "repo_id": route.repo_id,
                    "config_ordinal": int(route.config_ordinal),
                },
                "set": {"select_video_keys": list(route.truncate_video_keys)},
            }
        )
    group_args._lerobot_runtime_policies = policies
    return group_args


def _find_indexed_multi(dataset: Dataset, *, base_offset: int = 0) -> tuple["IndexedMultiLeRobotDataset", int]:
    from humaniom.data.backends.indexed_lerobot import IndexedMultiLeRobotDataset

    lerobot = getattr(dataset, "lerobot_dataset", None)
    while hasattr(lerobot, "dataset") and hasattr(lerobot, "_map_index"):
        lerobot = lerobot.dataset
    if isinstance(lerobot, IndexedMultiLeRobotDataset):
        return lerobot, int(base_offset)

    if isinstance(dataset, ConcatDataset):
        previous = 0
        for child, cumulative in zip(dataset.datasets, dataset.cumulative_sizes, strict=True):
            try:
                return _find_indexed_multi(child, base_offset=int(base_offset) + previous)
            except LookupError:
                previous = int(cumulative)
        raise LookupError("No indexed LeRobot owner in ConcatDataset")

    if isinstance(dataset, Subset):
        raise LookupError("Indexed LeRobot global owner must not be wrapped in Subset")

    for attr_name in ("base_dataset", "dataset"):
        child = getattr(dataset, attr_name, None)
        if isinstance(child, Dataset):
            try:
                return _find_indexed_multi(child, base_offset=base_offset)
            except LookupError:
                pass
    raise LookupError(f"No IndexedMultiLeRobotDataset under {type(dataset).__name__}")


def _build_global_action_dataset(
    args: VideoActionDataConfig,
    routes: list[DataRoute],
    cache_path: str,
) -> Dataset | None:
    lerobot_routes = [route for route in routes if route.kind == "lerobot"]
    if not lerobot_routes:
        return None
    from humaniom.data.backends.wan_video_action import make_supervised_data_module

    group_args = _group_args(args, lerobot_routes, cache_path)
    module = make_supervised_data_module(args=group_args, include_eval=False, build_norm=False)
    return module["train_dataset"]


class IndexedMultiSourceVideoActionDataset(Dataset):
    is_indexed_multi_source_dataset = True

    def __init__(
        self,
        routes: list[DataRoute],
        *,
        args: VideoActionDataConfig,
        cache_path: str,
    ) -> None:
        super().__init__()
        self.sources = tuple(routes)
        self.args = copy.deepcopy(args)
        plan = args.dataset_plan
        self.dataset_plan_digest = (
            plan.digest() if plan is not None else None
        )
        self.sampling_plan = (
            plan.sampling if plan is not None else None
        )
        self.cache_path = str(cache_path)
        self._cross_route_fallback_enabled = _project_env_flag(
            "INDEXED_MULTI_SOURCE_CROSS_ROUTE_FALLBACK",
            False,
        )
        self._cross_route_fallback_max_attempts = max(
            1,
            int(get_project_env("INDEXED_MULTI_SOURCE_CROSS_ROUTE_FALLBACK_MAX_ATTEMPTS", "3") or 3),
        )
        self._cross_route_fallback_cooldown_s = max(
            0.0,
            float(get_project_env("INDEXED_MULTI_SOURCE_CROSS_ROUTE_FALLBACK_COOLDOWN_S", "60") or 60.0),
        )
        self._cross_route_fallback_cache_size = max(
            1,
            int(get_project_env("INDEXED_MULTI_SOURCE_CROSS_ROUTE_FALLBACK_CACHE_SIZE", "256") or 256),
        )
        self._cross_route_cooldowns: OrderedDict[int, float] = OrderedDict()
        self._cross_route_cursors: dict[tuple[bool, int, str], int] = {}
        self._episode_quarantine = _EpisodeQuarantine(len(self.sources))
        self.shape_bucket_specs = tuple(build_shape_bucket_specs(self.sources))
        self._cumulative_sizes: list[int] = []
        total = 0
        for route in self.sources:
            total += int(route.length)
            self._cumulative_sizes.append(total)

        action_groups = {}
        for route in routes:
            if route.kind != "lerobot" or route.video_only or route.training_mode != "video_action":
                raise ValueError(f"Expected a LeRobot action route: {route.route_id}")
            profile = source_runtime_override(args, route.source_id)
            action_groups.setdefault(profile, []).append(route)
        owners = []
        action_owners = []
        for profile, route_group in action_groups.items():
            group_args = copy.copy(args)
            if profile is not None:
                apply_source_runtime_profile(group_args, profile)
            owner = _build_global_action_dataset(group_args, route_group, self.cache_path)
            owners.append((route_group, owner))
            action_owners.append(owner)
        self._action_dataset = (
            ConcatDataset(action_owners) if len(action_owners) > 1 else next(iter(action_owners), None)
        )
        self._bindings: dict[str, _IndexedRouteBinding] = {}
        for route_group, owner in owners:
            if not route_group:
                continue
            if owner is None:
                raise RuntimeError(f"Indexed LeRobot owner is missing for {len(route_group)} LeRobot routes")
            multi, owner_offset = _find_indexed_multi(owner)
            multi.reader.route_decode_sizes = {
                multi.cache.route_index(route.route_id): (int(route.target_height), int(route.target_width))
                for route in route_group
            }
            for route in route_group:
                if route.route_id not in multi.route_offsets:
                    raise RuntimeError(f"Indexed LeRobot global owner is missing route={route.route_id}")
                base_length = int(multi.route_lengths[route.route_id])
                stride = args.training_clip_anchor_stride(route.source_id)
                expected = int(math.ceil(base_length / stride))
                if expected != int(route.length):
                    raise RuntimeError(
                        "Indexed LeRobot anchor-stride mismatch: "
                        f"route={route.route_id} base_length={base_length} stride={stride} "
                        f"catalog_length={route.length} expected={expected}"
                    )
                self._bindings[route.route_id] = _IndexedRouteBinding(
                    dataset=owner,
                    global_offset=int(owner_offset) + int(multi.route_offsets[route.route_id]),
                    base_length=base_length,
                    stride=stride,
                )

        expected_lerobot = {route.route_id for route in routes if route.kind == "lerobot"}
        missing = sorted(expected_lerobot - set(self._bindings))
        if missing:
            raise RuntimeError(
                "Indexed multi-source strict binding failed; dynamic route fallback is disabled. "
                f"missing={len(missing)} preview={missing[:20]}"
            )
        self._load_reviewed_episode_exclusions()
        self._build_fallback_groups()
        self._norm_apply_log_emitted = False

    def _load_reviewed_episode_exclusions(self) -> None:
        """Seed the existing invalid-sample path without changing the cached index."""
        path = get_project_env("INDEXED_MULTI_SOURCE_REVIEWED_EPISODE_EXCLUSIONS", "")
        if not path:
            return
        payload = Path(path).read_bytes()
        document = json.loads(payload)
        if document.get("format") != "indexed_reviewed_episode_exclusions.v1":
            raise ValueError("Unsupported reviewed episode exclusion format")
        sources = {route.route_id: (index, route) for index, route in enumerate(self.sources)}
        count = 0
        for route_id, entry in document["routes"].items():
            source_index, route = sources[route_id]
            if route.kind != "lerobot" or route.repo_id != entry["repo_id"] or route.plugin != entry["plugin"]:
                raise ValueError(f"Reviewed episode exclusions belong to another route: {route_id}")
            owner, _ = _find_indexed_multi(self._bindings[route_id].dataset)
            epoch_routes = owner.cache.episode_arrays(owner.cache.route_index(route_id))
            episodes = set(map(int, epoch_routes[0]))
            excluded = entry["episodes"]
            if any(type(episode) is not int or episode not in episodes for episode in excluded):
                raise ValueError(f"Reviewed episode exclusion is outside the bound route: {route_id}")
            count += sum(self._episode_quarantine.add(source_index, episode) for episode in excluded)
        if _rank_context() == "0":
            print(f"[indexed_multi_source][reviewed_episode_exclusions] episodes={count} path={path}", flush=True)

    def _build_fallback_groups(self) -> None:
        self._cross_route_cursors.clear()
        cross_route_groups = {}
        for source_index, route in enumerate(self.sources):
            if route.kind != "lerobot" or route.route_id not in self._bindings or route.length <= 0:
                continue
            key = self._fallback_key(source_index)
            cross_route_groups.setdefault(key, []).append(int(source_index))
        self._cross_route_groups = {
            key: tuple(source_indices)
            for key, source_indices in cross_route_groups.items()
        }

    def _fallback_key(self, source_index: int) -> tuple:
        route = self.sources[int(source_index)]
        return (bool(route.video_only), int(route.view_bucket), str(route.training_mode))

    def __len__(self) -> int:
        return int(self._cumulative_sizes[-1]) if self._cumulative_sizes else 0

    @property
    def source_stats(self):
        return list(self.sources)

    def _iter_norm_targets(self):
        seen: set[int] = set()

        def visit(obj):
            if obj is None:
                return
            obj_id = id(obj)
            if obj_id in seen:
                return
            seen.add(obj_id)
            if obj is not self and hasattr(obj, "update_stats_global") and hasattr(obj, "set_normalization"):
                yield obj
            for attr_name in (
                "lerobot_dataset",
                "base_dataset",
                "dataset",
                "_action_dataset",
            ):
                child = getattr(obj, attr_name, None)
                if child is not None:
                    yield from visit(child)
            for attr_name in ("datasets", "_datasets"):
                children = getattr(obj, attr_name, None)
                if children:
                    for child in list(children):
                        yield from visit(child)

        yield from visit(self._action_dataset)

    def update_stats_global(self, norm_dict: dict) -> None:
        targets = list(self._iter_norm_targets())
        for target in targets:
            target.update_stats_global(norm_dict)
        self._norm_targets = targets

    def set_normalization(self) -> None:
        targets = list(getattr(self, "_norm_targets", None) or self._iter_norm_targets())
        for target in targets:
            target.set_normalization()
        if not self._norm_apply_log_emitted:
            self._norm_apply_log_emitted = True
            print(
                "[indexed_multi_source_dataset] "
                f"action=apply_norm targets={len(targets)} "
                f"types={','.join(sorted({type(target).__name__ for target in targets}))}",
                flush=True,
            )

    def _locate_global(self, index: int) -> tuple[int, int]:
        import bisect

        source_index = bisect.bisect_right(self._cumulative_sizes, int(index))
        previous = 0 if source_index == 0 else int(self._cumulative_sizes[source_index - 1])
        return int(source_index), int(index) - previous

    def get_route_for_index(self, index: int) -> DataRoute:
        source_index, _ = self._locate_global(int(index))
        return self.sources[source_index]

    def get_repo_id_for_index(self, index: int) -> str | None:
        return self.get_route_for_index(index).repo_id

    def get_source_id_for_index(self, index: int) -> str:
        route = self.get_route_for_index(index)
        if route.source_id:
            return str(route.source_id)
        return str(route.source_yaml or route.leaf_path or route.label or route.route_id)

    @staticmethod
    def _rank_worker_context() -> tuple[str, str]:
        rank = str(os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or "unknown")
        try:
            worker_info = get_worker_info()
            worker = str(worker_info.id) if worker_info is not None else "main"
        except Exception:
            worker = "unknown"
        return rank, worker

    @staticmethod
    def _is_transient_decode_error(exc: BaseException) -> bool:
        return is_decode_timeout_exception(exc) or is_decord_pressure_exception(exc)

    def _mark_route_cooldown(self, source_index: int) -> None:
        if self._cross_route_fallback_cooldown_s <= 0.0:
            return
        source_index = int(source_index)
        self._cross_route_cooldowns[source_index] = (
            time.monotonic() + self._cross_route_fallback_cooldown_s
        )
        self._cross_route_cooldowns.move_to_end(source_index)
        while len(self._cross_route_cooldowns) > self._cross_route_fallback_cache_size:
            self._cross_route_cooldowns.popitem(last=False)

    def _fallback_candidates(
        self,
        *,
        source_index: int,
        local_index: int,
    ) -> tuple[list[int], bool]:
        key = self._fallback_key(source_index)
        group = self._cross_route_groups.get(key, ())
        if len(group) <= 1:
            return [], False

        now = time.monotonic()
        for candidate, deadline in list(self._cross_route_cooldowns.items()):
            if float(deadline) <= now:
                self._cross_route_cooldowns.pop(candidate, None)
        cursor = int(self._cross_route_cursors.get(key, 0))
        start = (cursor + max(int(local_index), 0)) % len(group)
        self._cross_route_cursors[key] = (cursor + 1) % len(group)
        limit = min(self._cross_route_fallback_max_attempts, len(group) - 1)

        def collect(*, include_cooldown: bool) -> list[int]:
            selected: list[int] = []
            for offset in range(len(group)):
                candidate = int(group[(start + offset) % len(group)])
                if candidate == int(source_index):
                    continue
                if not include_cooldown and candidate in self._cross_route_cooldowns:
                    continue
                selected.append(candidate)
                if len(selected) >= limit:
                    break
            return selected

        selected = collect(include_cooldown=False)
        if selected:
            return selected, False
        return collect(include_cooldown=True), True

    def _route_episode_id(self, source_index: int, local_index: int) -> int:
        route = self.sources[source_index]
        binding = self._bindings[route.route_id]
        owner, _ = _find_indexed_multi(binding.dataset)
        return owner.reader.get_episode_id(
            owner.cache.route_index(route.route_id), binding.base_index(local_index),
        )

    def _fetch_route_item(self, source_index: int, local_index: int) -> dict:
        route = self.sources[int(source_index)]
        binding = self._bindings[route.route_id]
        quarantine = self._episode_quarantine
        if quarantine.affects(source_index):
            episode_index = self._route_episode_id(source_index, local_index)
            if quarantine.contains(source_index, episode_index):
                raise MissingEpisodeAssetError(
                    f"Previously confirmed missing episode asset: route={route.route_id} episode={episode_index}",
                    episode_index=episode_index,
                )
        try:
            with scoped_episode_asset_read():
                item = binding.dataset[binding.global_offset + binding.base_index(local_index)]
        except MissingEpisodeAssetError as exc:
            episode_index = self._route_episode_id(source_index, local_index)
            if exc.episode_index is not None and exc.episode_index != episode_index:
                raise RuntimeError(
                    "Missing episode does not match the requested indexed route: "
                    f"route={route.route_id} expected={episode_index} actual={exc.episode_index}"
                ) from exc
            if quarantine.add(source_index, episode_index):
                rank, worker = self._rank_worker_context()
                print(
                    "[indexed_multi_source][episode_quarantine] "
                    f"rank={rank} worker={worker} route={route.route_id} "
                    f"episode={episode_index} local_index={local_index} error={exc}",
                    flush=True,
                )
            raise
        if not isinstance(item, dict):
            raise TypeError(f"Indexed multi-source route must return dict, got {type(item).__name__}: {route.route_id}")
        return item

    def _strict_route_sample_errors(self, source_index: int) -> bool:
        route = self.sources[int(source_index)]
        if route.kind != "lerobot":
            return False
        binding = self._bindings[route.route_id]
        try:
            multi, _ = _find_indexed_multi(binding.dataset)
        except LookupError:
            check = getattr(binding.dataset, "_strict_sample_errors_for_index", None)
            return bool(check(binding.global_offset)) if callable(check) else False
        offset = int(multi.route_offsets[route.route_id])
        leaf_index = bisect.bisect_right(multi.cumulative_sizes, offset)
        return bool(getattr(multi._datasets[leaf_index], "strict_sample_errors", False))

    def _fetch_same_source_replacement(
        self, *, source_index: int, local_index: int,
        original_error: VideoDecodeSampleError | MissingEpisodeAssetError,
        max_candidates: int = 5,
    ) -> tuple[dict, int]:
        """Find a readable, structurally compatible anchor from the same route."""
        route = self.sources[int(source_index)]
        length = int(route.length)
        attempted = {int(local_index)}
        last_error = original_error
        rank, worker = self._rank_worker_context()
        event = "episode_padding" if isinstance(original_error, MissingEpisodeAssetError) else "same_source_video_replacement"
        for attempt in range(min(max_candidates, max(length - 1, 0))):
            digest = hashlib.blake2s(f"{route.route_id}:{local_index}:{attempt}".encode()).digest()
            candidate = int.from_bytes(digest[:8], "little") % length
            while candidate in attempted:
                candidate = (candidate + 1) % length
            attempted.add(candidate)
            print(
                f"[indexed_multi_source][{event}] "
                f"action=replace rank={rank} worker={worker} route={route.route_id} "
                f"repo_id={route.repo_id} requested_local_index={local_index} "
                f"replacement_local_index={candidate} attempt={attempt + 1} "
                f"error={type(last_error).__name__}: {last_error}", flush=True,
            )
            try:
                item = self._fetch_route_item(int(source_index), candidate)
            except (VideoDecodeSampleError, MissingEpisodeAssetError) as error:
                last_error = error
                continue
            print(
                f"[indexed_multi_source][{event}] "
                f"action=success rank={rank} worker={worker} route={route.route_id} "
                f"repo_id={route.repo_id} requested_local_index={local_index} "
                f"replacement_local_index={candidate}", flush=True,
            )
            return item, candidate
        raise RuntimeError(
            f"Same-source {event} replacement exhausted without retrying the requested anchor: "
            f"route={route.route_id} requested_local_index={local_index} candidates={len(attempted) - 1}"
        ) from last_error

    def _fetch_same_bucket_fallback(
        self,
        *,
        source_index: int,
        local_index: int,
        target_height: int,
        target_width: int,
        bucket_id: int,
        original_error: BaseException,
    ) -> tuple[dict, int, int]:
        original_route = self.sources[int(source_index)]
        self._mark_route_cooldown(int(source_index))
        candidates, cooldown_override = self._fallback_candidates(
            source_index=int(source_index),
            local_index=int(local_index),
        )
        rank, worker = self._rank_worker_context()
        reason = "decode_timeout" if is_decode_timeout_exception(original_error) else "decord_pressure"
        if not candidates:
            print(
                "[indexed_multi_source][cross_route_fallback] "
                f"action=unavailable rank={rank} worker={worker} reason={reason} "
                f"bucket_id={bucket_id} modality={original_route.modality} "
                f"view_bucket={original_route.view_bucket} original_route={original_route.route_id} "
                f"original_repo={original_route.repo_id} original_local_index={int(local_index)}",
                flush=True,
            )
            raise original_error

        last_error: BaseException = original_error
        for attempt, candidate_source_index in enumerate(candidates, start=1):
            candidate_route = self.sources[int(candidate_source_index)]
            candidate_local_index = random.randrange(max(int(candidate_route.length), 1))
            try:
                item = self._fetch_route_item(candidate_source_index, candidate_local_index)
            except Exception as exc:
                last_error = exc
                if self._strict_route_sample_errors(candidate_source_index):
                    raise
                if not self._is_transient_decode_error(exc):
                    print(
                        "[indexed_multi_source][cross_route_fallback] "
                        f"action=abort_non_transient rank={rank} worker={worker} reason={reason} "
                        f"bucket_id={bucket_id} modality={original_route.modality} "
                        f"view_bucket={original_route.view_bucket} original_route={original_route.route_id} "
                        f"fallback_route={candidate_route.route_id} attempt={attempt}/{len(candidates)} "
                        f"error={type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    raise
                self._mark_route_cooldown(candidate_source_index)
                print(
                    "[indexed_multi_source][cross_route_fallback] "
                    f"action=retry rank={rank} worker={worker} reason={reason} "
                    f"bucket_id={bucket_id} modality={original_route.modality} "
                    f"view_bucket={original_route.view_bucket} original_route={original_route.route_id} "
                    f"fallback_route={candidate_route.route_id} fallback_repo={candidate_route.repo_id} "
                    f"fallback_local_index={candidate_local_index} attempt={attempt}/{len(candidates)} "
                    f"error={type(exc).__name__}: {exc}",
                    flush=True,
                )
                continue

            print(
                "[indexed_multi_source][cross_route_fallback] "
                f"action=success rank={rank} worker={worker} reason={reason} "
                f"bucket_id={bucket_id} modality={original_route.modality} "
                f"view_bucket={original_route.view_bucket} target={target_width}x{target_height} "
                f"original_route={original_route.route_id} original_repo={original_route.repo_id} "
                f"original_local_index={int(local_index)} fallback_route={candidate_route.route_id} "
                f"fallback_repo={candidate_route.repo_id} fallback_local_index={candidate_local_index} "
                f"attempt={attempt}/{len(candidates)} cooldown_override={cooldown_override}",
                flush=True,
            )
            return item, int(candidate_source_index), int(candidate_local_index)

        raise RuntimeError(
            "Indexed multi-source same-bucket cross-route fallback exhausted: "
            f"route={original_route.route_id} bucket={original_route.bucket_key} attempts={len(candidates)}"
        ) from last_error

    def __getitem__(self, index):
        target_height = 0
        target_width = 0
        bucket_id = -1
        reference_source_index = -1
        sample_valid = True
        if isinstance(index, SampleRoute):
            source_index = int(index.source_index)
            local_index = int(index.local_index)
            route = self.sources[source_index]
            target_height = int(index.target_height or route.target_height)
            target_width = int(index.target_width or route.target_width)
            bucket_id = int(
                index.bucket_index
                if int(index.bucket_index) >= 0
                else source_index
            )
            reference_source_index = int(
                index.reference_source_index
                if int(index.reference_source_index) >= 0
                else source_index
            )
            sample_valid = bool(index.sample_valid)
            if str(index.source_id) != str(route.source_id):
                raise ValueError(
                    "DATA_PLAN_SAMPLE_SOURCE_MISMATCH: "
                    f"route={route.route_id!r} expected={route.source_id!r} "
                    f"received={index.source_id!r}"
                )
        elif isinstance(index, (tuple, list)) and len(index) >= 6:
            source_index = int(index[0])
            local_index = int(index[1])
            target_height = int(index[2])
            target_width = int(index[3])
            bucket_id = int(index[4])
            reference_source_index = int(index[5])
        elif isinstance(index, (tuple, list)) and len(index) >= 2:
            source_index = int(index[0])
            local_index = int(index[1])
        else:
            source_index, local_index = self._locate_global(int(index))

        route = self.sources[source_index]
        resolved_target_height = int(target_height or route.target_height)
        resolved_target_width = int(target_width or route.target_width)
        actual_source_index = int(source_index)
        actual_local_index = int(local_index)
        try:
            item = self._fetch_route_item(actual_source_index, actual_local_index)
        except (VideoDecodeSampleError, MissingEpisodeAssetError) as exc:
            if isinstance(exc, MissingEpisodeAssetError):
                if route.kind != "lerobot":
                    raise
                # Keep the batch shape. The readable payload only supplies
                # tensors for the invalid row and contributes no supervision.
                sample_valid = False
            item, actual_local_index = self._fetch_same_source_replacement(
                source_index=actual_source_index, local_index=actual_local_index, original_error=exc,
            )
        except Exception as exc:
            if (
                not self._cross_route_fallback_enabled
                or route.kind != "lerobot"
                or not self._is_transient_decode_error(exc)
                or self._strict_route_sample_errors(source_index)
            ):
                raise
            item, actual_source_index, actual_local_index = self._fetch_same_bucket_fallback(
                source_index=actual_source_index,
                local_index=actual_local_index,
                target_height=resolved_target_height,
                target_width=resolved_target_width,
                bucket_id=int(bucket_id),
                original_error=exc,
            )
            route = self.sources[actual_source_index]
        item.setdefault("source_yaml", route.source_yaml)
        item.setdefault("repo_id", route.repo_id)
        item["source_id"] = self.get_source_id_for_index(
            (0 if actual_source_index == 0 else self._cumulative_sizes[actual_source_index - 1])
            + int(actual_local_index)
        )
        item["sample_valid"] = torch.tensor(sample_valid, dtype=torch.bool)
        item["training_mode"] = str(route.training_mode)
        item["_flat_target_height"] = resolved_target_height
        item["_flat_target_width"] = resolved_target_width
        item["_indexed_multi_source_bucket_id"] = int(bucket_id)
        item["_flat_reference_source_index"] = int(reference_source_index)
        item["_flat_source_index"] = int(actual_source_index)
        item["_flat_local_index"] = int(actual_local_index)
        item["_flat_route_id"] = str(route.route_id)
        item["_flat_source_yaml"] = str(route.source_yaml)
        item["_flat_repo_id"] = str(route.repo_id)
        item["_flat_view_count"] = int(route.view_count)
        item["_flat_view_bucket"] = int(route.view_bucket)
        item["_flat_training_mode"] = str(route.training_mode)
        item["_flat_video_keys"] = tuple(str(key) for key in route.truncate_video_keys)
        return item


def build_indexed_multi_source_data_module(
    *,
    args: VideoActionDataConfig,
    include_eval: bool = True,
):
    from humaniom.data.backends.indexed_lerobot import (
        LeRobotRouteIndex,
        build_or_load_lerobot_index,
    )
    from humaniom.data.resolved_plan import (
        build_episode_pool_identity,
        build_shape_bucket_sample_memberships,
        canonical_payload_digest,
    )
    routes, catalog_path = build_or_load_route_catalog(args)
    if any(route.kind != "lerobot" or route.video_only or route.training_mode != "video_action" for route in routes):
        raise ValueError("Unsupported cached source. Rebuild the catalog with LeRobot action data.")
    cache_path = build_or_load_lerobot_index(routes, args=args)
    train_dataset = IndexedMultiSourceVideoActionDataset(routes, args=args,
        cache_path=str(cache_path) if cache_path is not None else "")
    route_offsets: dict[str, int] = {}
    offset = 0
    train_shape_buckets: list[ShapeBucket] = []
    for source_index, route in enumerate(routes):
        route_offsets[route.route_id] = int(offset)
        indices = range(int(route.length))
        train_shape_buckets.append(
            ShapeBucket(
                id=f"compiled::{route.route_id}",
                source_id=str(
                    route.source_id
                    or train_dataset.get_source_id_for_index(int(offset))
                ),
                repo_id=str(route.repo_id or route.name),
                source_index=int(source_index),
                indices=indices,
                height=int(route.target_height),
                width=int(route.target_width),
                view_signature=(
                    f"{route.training_mode}:{route.view_count}view"
                ),
                source_weight=1.0,
                multiview_layout=str(args.multiview_layout),
                action_signature=f"{args.action_layout}:{args.max_action_dim}",
            )
        )
        offset += int(route.length)
    # The canonical DatasetPlan sampler consumes these exact resolved buckets
    # from the dataset protocol. Keep the shape bucket sampler only
    # for indexed multi-source runs that do not provide a DatasetPlan.
    train_dataset.mixed_shape_buckets = tuple(
        MixedShapeBucket(
            id=f"mixed::{bucket.name.lower()}",
            bucket_index=int(bucket.bucket_id),
            modality=str(bucket.modality),
            training_mode=str(bucket.training_mode),
            sources=tuple(
                BucketSource(
                    source_index=int(source_index),
                    source_id=str(
                        routes[source_index].source_id
                        or train_dataset.get_source_id_for_index(
                            int(route_offsets[routes[source_index].route_id])
                        )
                    ),
                    repo_id=str(
                        routes[source_index].repo_id
                        or routes[source_index].name
                    ),
                    indices=range(int(routes[source_index].length)),
                    height=int(routes[source_index].target_height),
                    width=int(routes[source_index].target_width),
                )
                for source_index in bucket.source_indices
            ),
        )
        for bucket in train_dataset.shape_bucket_specs
        if bucket.length > 0
    )

    cache = LeRobotRouteIndex(cache_path) if cache_path is not None else None
    try:
        repositories_by_source: dict[str, list[dict[str, Any]]] = {}
        for index, route in enumerate(routes):
            source_id = str(
                route.source_id
                or route.source_yaml
                or route.leaf_path
            )
            if route.kind == "lerobot":
                record = cache.load_route_record(
                    cache.route_index(route.route_id)
                )
                episode_ids = [
                    int(value)
                    for value in record.get("episode_ids", [])
                ]
                episode_lengths = [
                    int(value)
                    for value in record.get("episode_lengths", [])
                ]
            else:
                episode_ids = [0]
                episode_lengths = [int(route.length)]
            if getattr(train_dataset.sampling_plan, "strategy", None) == "hierarchical_iid":
                if route.kind != "lerobot":
                    raise ValueError("hierarchical_iid requires indexed LeRobot episodes")
                train_shape_buckets[index] = replace(
                    train_shape_buckets[index], episode_lengths=tuple(episode_lengths)
                )
            revision_payload = {
                "route_id": str(route.route_id),
                "repo_id": str(route.repo_id or route.name),
                "episode_ids": episode_ids,
                "episode_lengths": episode_lengths,
            }
            repositories_by_source.setdefault(source_id, []).append(
                {
                    "source_kind": str(route.kind),
                    "repo_id": str(route.repo_id or route.name),
                    "repo_ordinal": len(
                        repositories_by_source.get(source_id, [])
                    ),
                    "source_semantics": {
                        "manifest": str(route.leaf_path),
                        "split_mode": str(route.split_mode),
                        "split_content_digest": (
                            route.split_content_digest
                        ),
                        "training_mode": str(route.training_mode),
                        "video_only": bool(route.video_only),
                    },
                    "dataset_revision": {
                        "digest": canonical_payload_digest(
                            revision_payload
                        ),
                        "canonical_payload": revision_payload,
                    },
                    "train_episode_ids": episode_ids,
                    "eval_episode_ids": [],
                }
            )
    finally:
        if cache is not None:
            cache.close()

    train_dataset.shape_buckets = tuple(train_shape_buckets)
    episode_pool_summary = {
        "version": 1,
        "schema": "humaniom.dataset_plan_episode_pools.v1",
        "algorithm_version": "indexed_multi_source_cache_membership_v1",
        "sources": [
            {
                "source_id": source_id,
                "repositories": repositories_by_source[source_id],
            }
            for source_id in sorted(repositories_by_source)
        ],
    }
    train_sample_memberships = build_shape_bucket_sample_memberships(
        train_shape_buckets,
        split="train",
        clip_anchor_stride=int(args.clip_anchor_stride),
        clip_anchor_stride_by_source=args.clip_anchor_stride_by_source,
    )
    full_pool_identity = build_episode_pool_identity(
        episode_pool_summary,
        split="train",
        clip_anchor_stride=int(args.clip_anchor_stride),
        clip_anchor_stride_by_source=args.clip_anchor_stride_by_source,
        sample_memberships=train_sample_memberships,
    )
    train_dataset.resolved_cache_action_pool_identity = full_pool_identity
    from humaniom.data.action.normalization import (
        indexed_dataset_plan_action_pool_identity,
    )

    train_dataset.resolved_pool_identity = (
        indexed_dataset_plan_action_pool_identity(args)
    )
    train_dataset.resolved_training_pool_identity = full_pool_identity
    base_collator = VideoActionDataCollator()
    flat_collator = ShapeAwareVideoActionCollator(base_collator)
    eval_dataset = None
    if include_eval:
        one_per_source = bool(args.eval_one_sample_per_source)
        eval_count = int(args.train_eval_subset_size or 0)
        if one_per_source:
            eval_count = int(
                args.eval_subset_size
                or args.eval_source_coverage_max_samples
                or 0
            )
        eval_dataset = _eval_subset_with_route_coverage(
            train_dataset,
            eval_count,
            seed=int(args.seed or 0),
            one_per_route=one_per_source,
            coverage_key="semantic_source" if one_per_source else "route_id",
            source_groups=args.eval_source_groups,
        )
    from humaniom.data.action.normalization import maybe_build_or_load_global_norm

    maybe_build_or_load_global_norm(
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    bucket_summary = ", ".join(
        f"{bucket.name}:{bucket.length}"
        for bucket in train_dataset.shape_bucket_specs
        if bucket.length > 0
    )
    print(
        "[indexed_multi_source_dataset] enabled=True "
        f"catalog={catalog_path} cache={cache_path} routes={len(routes)} samples={len(train_dataset)} "
        f"lerobot_routes={sum(route.kind == 'lerobot' for route in routes)} "
        f"buckets={bucket_summary} "
        f"cross_route_fallback={train_dataset._cross_route_fallback_enabled} "
        f"fallback_attempts={train_dataset._cross_route_fallback_max_attempts} "
        f"fallback_cooldown_s={train_dataset._cross_route_fallback_cooldown_s:.1f} "
        f"eval_source_coverage={bool(getattr(eval_dataset, 'is_source_coverage_eval_subset', False))} "
        f"eval_coverage_key={getattr(eval_dataset, 'source_coverage_key', 'none')} "
        f"eval_samples={0 if eval_dataset is None else len(eval_dataset)}",
        flush=True,
    )
    return {
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": flat_collator,
        "train_data_collator": flat_collator,
        "route_catalog_path": str(catalog_path),
        "lerobot_index_path": str(cache_path) if cache_path is not None else None,
        "dataset_plan": args.dataset_plan,
        "sampling_plan": (
            args.dataset_plan.sampling
            if args.dataset_plan is not None
            else None
        ),
        "episode_pool_summary": episode_pool_summary,
        "train_shape_buckets": tuple(train_shape_buckets),
        "train_mixed_shape_buckets": train_dataset.mixed_shape_buckets,
        "train_sample_memberships": train_sample_memberships,
        "eval_from_train_subset": bool(args.eval_from_train_subset),
    }


__all__ = [
    "IndexedMultiSourceVideoActionDataset",
    "ShapeBucketBatchSampler",
    "ShapeAwareVideoActionCollator",
    "DataRoute",
    "build_shape_bucket_specs",
    "build_or_load_route_catalog",
    "build_indexed_multi_source_data_module",
]
