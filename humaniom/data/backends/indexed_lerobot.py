"""Persistent LeRobot route index used by the indexed multi-source backend."""

from __future__ import annotations

import bisect
import contextlib
import copy
import ctypes
import gc
from functools import partial
import importlib
import io
import json
import math
import mmap
import multiprocessing as mp
import os
import shutil
import time
import uuid
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
from torch.utils.data import Dataset

from humaniom.contracts.action import get_action_layout
from humaniom.data.action.transforms import (
    ActionTransformMetadata,
    get_action_transform_metadata,
)
from humaniom.data.sources.lerobot.multi_dataset import MultiLeRobotDataset
from humaniom.data.sources.lerobot.plugin import require_indexed_source_support, requires_strict_sample_errors
from humaniom.data.backends.dataset_tree_utils import close_dataset_tree
from humaniom.data.backends.indexed_multi_source_video_action import (
    DataRoute,
    _config_dependency_signatures,
    _route_key,
    _stat_signature,
)
from humaniom.utils.env import get_project_env

try:
    import fcntl
except Exception:  # pragma: no cover
    fcntl = None


_INDEX_VERSION = 1
_INDEX_BACKENDS = frozenset({"lazy_lerobot"})
_INDEX_BUILD_ARGS: Any | None = None
_REBUILD_STATE_FILENAME = ".rebuild_state.json"
_DIRECT_REBUILD_ATTEMPT_ID = f"direct-{uuid.uuid4().hex}"
# Existing indexes use this filename prefix.
_INDEX_STORAGE_PREFIX = "compiled_"


def _cached_strict_sample_errors(record: dict[str, Any], config: Any) -> bool:
    require_indexed_source_support(config)
    if "strict_sample_errors" in record and type(record["strict_sample_errors"]) is not bool:
        raise ValueError("Indexed LeRobot strict sample-error policy must be boolean")
    strict = bool(record.get("strict_sample_errors", False))
    if requires_strict_sample_errors(config) and not strict:
        raise ValueError("Indexed LeRobot cache is missing the source's strict sample-error policy; rebuild the index")
    return strict


def _validate_cached_source_store(record, config):
    """Reject changed source semantics before activating a cached storage recipe."""
    from humaniom.data.config.source import validate_source_metadata

    repo_id = getattr(config, 'repo_id', record.get('repo_id', 'unknown'))
    validate_source_metadata(repo_id, getattr(config, 'meta', None))
    recipe = record.get("action_transform_recipe") or {}
    validate_source_metadata(repo_id, (recipe.get("kwargs") or {}).get("source_binding"))
    if record.get("task_text_transform") is not None:
        raise ValueError(f"{repo_id}: indexed task_text_transform is retired. Rebuild the index.")
    for key in ("train_subtask", "train_subtask_mode"):
        if record.get(key) not in (None, False, "", "off"):
            raise ValueError(f"{repo_id}: indexed {key} is retired. Rebuild the index.")
    if record.get("subtask_boundary_mode") not in (None, "mask"):
        raise ValueError(f"{repo_id}: indexed subtask_boundary_mode is retired. Rebuild the index.")
    if record.get("task_text_mode") not in (None, "task", "global", "subtask"):
        raise ValueError(f"{repo_id}: indexed task_text_mode is retired. Rebuild the index.")
    if record.get('source_store') is None and record.get('source_store_contract') is None:
        return
    if record.get('source_store_contract') is None:
        if record.get('runtime_extension') is None:
            raise ValueError('Indexed source storage is missing its semantic contract; rebuild the cache')
        return
    from humaniom.data.sources.lerobot.loaders.registry import resolve_normalization_contract

    decoder = (config.meta or {}).get('rgb_decoder')
    if (record.get('source_store_contract') != _json_safe(resolve_normalization_contract(config))
            or (decoder and decoder != record.get('video_backend'))
            or config.flip_aug or config.filter_static_steps):
        raise ValueError('Indexed source storage contract changed; rebuild the cache')


def _parse_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _parse_runtime_root_aliases(value: str | None = None) -> tuple[tuple[str, str], ...]:
    raw = str(
        value
        if value is not None
        else get_project_env("INDEXED_LEROBOT_RUNTIME_ROOT_ALIASES", "")
        or ""
    ).strip()
    if not raw:
        return ()

    pairs: list[tuple[str, str]] = []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        pairs.extend((str(source), str(target)) for source, target in parsed.items())
    elif isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict) and "from" in item and "to" in item:
                pairs.append((str(item["from"]), str(item["to"])))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append((str(item[0]), str(item[1])))
    else:
        for item in raw.replace(";", ",").split(","):
            if "=" not in item:
                continue
            source, target = item.split("=", 1)
            pairs.append((source.strip(), target.strip()))

    normalized: list[tuple[str, str]] = []
    for source, target in pairs:
        if not source or not target:
            continue
        source_path = os.path.abspath(os.path.expanduser(os.path.expandvars(source)))
        target_path = os.path.abspath(os.path.expanduser(os.path.expandvars(target)))
        normalized.append((source_path.rstrip(os.sep), target_path.rstrip(os.sep)))
    normalized.sort(key=lambda pair: len(pair[0]), reverse=True)
    return tuple(normalized)


def _rewrite_runtime_root(
    value: str | Path,
    aliases: tuple[tuple[str, str], ...],
) -> tuple[Path, tuple[str, str] | None]:
    path = os.path.abspath(os.path.expanduser(os.path.expandvars(str(value))))
    for source, target in aliases:
        if path != source and not path.startswith(source + os.sep):
            continue
        suffix = path[len(source):]
        return Path(target + suffix), (source, target)
    return Path(path), None


def _rank_context() -> str:
    return str(os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or "0")


def _rebuild_attempt_id() -> str:
    attempt_id = str(
        get_project_env("RUN_ATTEMPT_ID", "")
        or os.environ.get("TORCHELASTIC_RUN_ID", "")
    ).strip()
    if attempt_id:
        return attempt_id
    world_size = int(os.environ.get("WORLD_SIZE", "1") or 1)
    if world_size > 1:
        raise RuntimeError(
            "indexed_lerobot_rebuild=true with WORLD_SIZE>1 requires a shared "
            "HUMANIOM_RUN_ATTEMPT_ID or TORCHELASTIC_RUN_ID"
        )
    return _DIRECT_REBUILD_ATTEMPT_ID


def _atomic_write_rebuild_state(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _read_rebuild_state(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return {"__path__": str(value)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return {
            "__ndarray__": value.tolist(),
            "dtype": str(value.dtype),
        }
    if is_dataclass(value):
        return {
            "__dataclass__": f"{type(value).__module__}:{type(value).__qualname__}",
            "value": _json_safe(asdict(value)),
        }
    if isinstance(value, tuple):
        return {"__tuple__": [_json_safe(item) for item in value]}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            return {'__mapping__': [[_json_safe(key), _json_safe(item)] for key, item in value.items()]}
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, partial):
        return {'__partial__': {'function': _json_safe(value.func),
            'args': _json_safe(value.args), 'kwargs': _json_safe(value.keywords)}}
    if callable(value):
        recipe = getattr(value, "_humaniom_compiled_factory_recipe", None)
        if recipe is not None:
            return {"__action_transform_recipe__": _json_safe(recipe)}
        module = getattr(value, "__module__", None)
        qualname = getattr(value, "__qualname__", None)
        if module and qualname and "<locals>" not in qualname:
            return {"__callable__": f"{module}:{qualname}"}
    raise TypeError(f"Value is not supported by indexed LeRobot cache: {type(value).__name__}: {value!r}")


def _json_restore(value: Any) -> Any:
    if isinstance(value, list):
        return [_json_restore(item) for item in value]
    if not isinstance(value, dict):
        return value
    if '__mapping__' in value:
        return {_json_restore(key): _json_restore(item) for key, item in value['__mapping__']}
    if '__partial__' in value:
        spec = value['__partial__']
        return partial(_json_restore(spec['function']), *_json_restore(spec['args']),
                       **_json_restore(spec['kwargs']))
    if "__path__" in value:
        return Path(str(value["__path__"]))
    if "__ndarray__" in value:
        return np.asarray(value["__ndarray__"], dtype=np.dtype(str(value.get("dtype", "float32"))))
    if "__tuple__" in value:
        return tuple(_json_restore(item) for item in value["__tuple__"])
    if "__dataclass__" in value:
        module_name, qualname = str(value["__dataclass__"]).split(":", 1)
        obj: Any = importlib.import_module(module_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        restored = _json_restore(value["value"])
        return obj(**restored)
    if "__action_transform_registry__" in value:
        raise ValueError("Unsupported legacy action transform registry entry")
    if "__action_transform_recipe__" in value:
        return _build_action_transform(_json_restore(value["__action_transform_recipe__"]))
    if "__callable__" in value:
        module_name, qualname = str(value["__callable__"]).split(":", 1)
        obj: Any = importlib.import_module(module_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        return obj
    return {key: _json_restore(item) for key, item in value.items()}


def _build_action_transform(recipe: dict[str, Any] | None):
    if not recipe:
        return None
    module = importlib.import_module(str(recipe["module"]))
    factory = getattr(module, str(recipe["factory"]))
    args = [_json_restore(item) for item in list(recipe.get("args") or [])]
    kwargs = {str(key): _json_restore(item) for key, item in dict(recipe.get("kwargs") or {}).items()}
    return factory(*args, **kwargs)


def _unwrap_dataset(dataset: Dataset) -> Dataset:
    current = dataset
    seen: set[int] = set()
    while hasattr(current, "dataset") and id(current) not in seen:
        seen.add(id(current))
        current = current.dataset
    return current


def _extract_action_recipe(transform: Any, *, route: DataRoute) -> dict[str, Any] | None:
    if transform is None:
        return None
    recipe = getattr(transform, "_humaniom_compiled_factory_recipe", None)
    if recipe is None:
        raise RuntimeError(
            "Indexed LeRobot cannot serialize action transform without a factory recipe: "
            f"route={route.route_id} repo_id={route.repo_id} transform={transform!r}"
        )
    return _json_safe(recipe)


def _extract_lazy_record(route: DataRoute, child: Dataset, leaf: Dataset) -> dict[str, Any]:
    from humaniom.data.sources.lerobot.lazy.dataset import LazyLeRobotDataset

    if not isinstance(leaf, LazyLeRobotDataset):
        raise TypeError(type(leaf).__name__)
    if not getattr(leaf, "supports_indexed_lerobot", True):
        raise ValueError(
            f"Indexed LeRobot cannot preserve {type(leaf).__name__} camera selection; "
            "use the non-indexed backend."
        )
    if int(len(child)) != int(len(leaf)):
        raise RuntimeError(
            "Indexed LeRobot does not permit unresolved RangeSubset/WeightedResample wrappers: "
            f"route={route.route_id} child_length={len(child)} leaf_length={len(leaf)}"
        )
    if bool(getattr(leaf, "filter_static_steps", False)) or bool(
        getattr(leaf, "_episode_keep_steps_by_id", None)
    ):
        raise RuntimeError(
            "Indexed LeRobot does not yet serialize LazyLeRobotDataset keep-step mappings: "
            f"route={route.route_id}. Disable static-step filtering or use the non-indexed backend."
        )

    episode_ids = [int(value) for value in list(getattr(leaf, "_episode_ids", None) or [])]
    episode_lengths = [int(value) for value in list(getattr(leaf, "_episode_lengths", None) or [])]
    cumulative_lengths = [int(value) for value in list(getattr(leaf, "_cumulative_lengths", None) or [])]
    if not (len(episode_ids) == len(episode_lengths) == len(cumulative_lengths)):
        raise RuntimeError(f"Invalid episode index arrays for route={route.route_id}")

    tasks_by_episode = dict(getattr(leaf, "_ep_to_task", None) or {})
    task_indices = dict(getattr(leaf, "_ep_to_task_index", None) or {})
    multi_texts = dict(getattr(leaf, "_ep_to_multi_texts", None) or {})
    action_transform = getattr(leaf, "action_transform", None)
    record = {
        "version": _INDEX_VERSION,
        "backend": "lazy_lerobot",
        "route_id": route.route_id,
        "repo_id": str(getattr(leaf, "repo_id", route.repo_id) or route.repo_id or ""),
        "source_yaml": str(getattr(leaf, "_source_yaml", route.source_yaml) or route.source_yaml),
        "tag": getattr(leaf, "_source_tag", route.tag),
        "base_length": int(len(child)),
        "base_num_frames": int(getattr(leaf, "_base_num_frames", 0)),
        "root": str(getattr(leaf, "root")),
        "split": getattr(leaf, "split", None),
        "weight": getattr(leaf, "weight", None),
        "strict_sample_errors": bool(getattr(leaf, "strict_sample_errors", False)),
        "chunk_size": int(getattr(leaf, "chunk_size", 1)),
        "action_chunk_extra": int(getattr(leaf, "action_chunk_extra", 0) or 0),
        "flip_aug": False,
        "multi_text_training": bool(getattr(leaf, "multi_text_training", False)),
        "fps": float(getattr(leaf, "_fps")),
        "chunks_size": int(getattr(leaf, "_chunks_size", 1000)),
        "data_path_tpl": str(getattr(leaf, "_data_path_tpl")),
        "video_path_tpl": str(getattr(leaf, "_video_path_tpl")),
        "features": _json_safe(dict(getattr(leaf, "_features", None) or {})),
        "tasks": _json_safe(dict(getattr(leaf, "_tasks", None) or {})),
        "all_video_feature_keys": list(getattr(leaf, "_all_video_feature_keys", None) or []),
        "select_video_keys": list(getattr(leaf, "select_video_keys", None) or []),
        "select_state_keys": list(getattr(leaf, "select_state_keys", None) or []),
        "select_action_keys": list(getattr(leaf, "select_action_keys", None) or []),
        "parquet_columns": list(getattr(leaf, "_parquet_columns", None) or []),
        "decord_height": getattr(leaf, "_decord_height", None),
        "decord_width": getattr(leaf, "_decord_width", None),
        "episode_ids": episode_ids,
        "episode_lengths": episode_lengths,
        "cumulative_lengths": cumulative_lengths,
        "episode_rows": [
            {"episode_index": ep_idx, "length": length}
            for ep_idx, length in zip(episode_ids, episode_lengths, strict=True)
        ],
        "episode_tasks": [str(tasks_by_episode.get(ep_idx, "")) for ep_idx in episode_ids],
        "episode_task_indices": [int(task_indices.get(ep_idx, 0)) for ep_idx in episode_ids],
        "episode_multi_texts": [_json_safe(list(multi_texts.get(ep_idx, []) or [])) for ep_idx in episode_ids],
        "action_transform_recipe": _extract_action_recipe(action_transform, route=route),
        "hand_joint_action": _json_safe(getattr(leaf, '_hand_joint_action', None)),
        "action_transform_meta": asdict(
            get_action_transform_metadata(action_transform)
        ),
    }
    hand_joint_action = getattr(leaf, "_hand_joint_action", None)
    if hand_joint_action is not None:
        record["hand_joint_action"] = _json_safe(hand_joint_action)
    source_store = getattr(leaf, 'source_store', None)
    if source_store is not None:
        from humaniom.data.sources.lerobot.store import LeRobotStore

        if not isinstance(source_store, LeRobotStore):
            raise TypeError('Indexed source storage requires the existing LeRobotStore contract')
        _extract_source_store_options(record, source_store, leaf, route)
    record['video_backend'] = getattr(leaf, '_video_backend', None)
    export_state = getattr(leaf, "export_indexed_state", None)
    if callable(export_state):
        record["runtime_extension"] = _json_safe(export_state())
    if hasattr(leaf, "segment_boundary_report"):
        record["segment_boundary_report"] = _json_safe(leaf.segment_boundary_report)
    return record


def _extract_source_store_options(record, source_store, leaf, route):
    record['source_store'] = dict(
        source_fps=source_store.fps if source_store._source_fps_override else None,
        require_receipt=bool(source_store.receipt))
    if source_store.video_frame_index_key is not None:
        record['source_store']['video_frame_index_key'] = source_store.video_frame_index_key
    if source_store.metadata_files:
        record['source_store']['metadata_files'] = list(source_store.metadata_files)
    if source_store.video_metadata_path is not None:
        record['source_store']['video_metadata_path'] = source_store.video_metadata_path
    record['source_store_contract'] = _json_safe(getattr(leaf, '_source_store_contract', None))
    if record['source_store_contract'] is not None:
        record['state_transform_recipe'] = _extract_action_recipe(getattr(leaf, 'state_transform', None), route=route)


def _close_route_state(state):
    children = [state.get(name) for name in ('source_store', 'action_transform', 'state_transform')]
    children.append((state.get('runtime_extension') or {}).get('source_store'))
    close_dataset_tree(SimpleNamespace(datasets=[child for child in children if child is not None]))


def _load_compiler_child_direct(route: DataRoute, args: Any) -> tuple[Dataset, Dataset]:
    from humaniom.data.backends.wan_base import (
        WanDatasetBase,
        _apply_lerobot_split_to_configs,
        _load_and_merge_lerobot_splits,
        _load_decode_target_size_lookup,
    )
    from humaniom.data.sources.lerobot.multi_dataset import MultiLeRobotDataset
    from humaniom.data.sources.lerobot.load_single import _load_single_lerobot_dataset
    from humaniom.data.vision.transforms import build_vla_image_transforms
    from humaniom.data.config.runtime import apply_source_runtime_profile, source_runtime_override

    route_args = copy.deepcopy(args)
    profile = source_runtime_override(args, route.source_id)
    if profile is not None:
        apply_source_runtime_profile(route_args, profile)
        route_args.video_height = int(route.target_height)
        route_args.video_width = int(route.target_width)
    route_args.dataset_plan = None
    if hasattr(route_args, "data_paths"):
        route_args.data_paths = [route.leaf_path]
    if hasattr(route_args, "data_path"):
        route_args.data_path = route.leaf_path
    route_args._route_index_filter = {
        "kind": "lerobot",
        "source_yaml": route.source_yaml,
        "config_ordinal": int(route.config_ordinal),
    }
    route_args.split_json = None
    route_args.split_jsons = (
        [str(route.split_path)]
        if route.split_mode == "file" and route.split_path
        else []
    )
    route_args.split_apply_tags = []
    route_args.eval_lerobot_tags = []
    if route.truncate_video_keys:
        policies = list(getattr(route_args, "_lerobot_runtime_policies", None) or [])
        policies.append(
            {
                "match": {"source": route.source_yaml, "repo_id": route.repo_id},
                "set": {"select_video_keys": list(route.truncate_video_keys)},
            }
        )
        route_args._lerobot_runtime_policies = policies
    if route.video_only:
        raise ValueError(f"Indexed sources require action data: {route.route_id}")

    data_configs = WanDatasetBase._load_data_configs(route_args)
    if len(data_configs.lerobot_datasets) != 1:
        raise RuntimeError(
            f"Indexed LeRobot direct loader expected one config for route={route.route_id}, "
            f"got={len(data_configs.lerobot_datasets)}"
        )
    split_json_paths = WanDatasetBase._collect_split_json_paths(route_args, data_configs)
    split = "train" if split_json_paths else None
    if split_json_paths:
        split_apply_tags = list(getattr(route_args, "split_apply_tags", None) or [])
        split_apply_tags.extend(list(getattr(data_configs, "split_apply_tags", None) or []))
        split_apply_tags = list(dict.fromkeys(str(tag) for tag in split_apply_tags if tag))
        split_info = _load_and_merge_lerobot_splits(split_json_paths)
        _apply_lerobot_split_to_configs(
            data_configs=data_configs,
            split_info=split_info,
            split=split,
            apply_tags=split_apply_tags,
        )
    data_configs.lerobot_datasets = [
        config
        for config in data_configs.lerobot_datasets
        if not (
            config.selection.episodes is not None
            and len(config.selection.episodes) == 0
        )
    ]
    if len(data_configs.lerobot_datasets) != 1:
        raise RuntimeError(f"Indexed LeRobot route has no train episodes after split: route={route.route_id}")
    WanDatasetBase._apply_lerobot_overrides(data_configs)
    WanDatasetBase._apply_lerobot_policies(data_configs, split=split)
    if len(data_configs.lerobot_datasets) != 1:
        raise RuntimeError(f"Indexed LeRobot policies removed route={route.route_id}")

    image_transforms = build_vla_image_transforms(getattr(route_args, "vla_transform", None))
    default_decode_size = None
    if hasattr(route_args, "video_height") and hasattr(route_args, "video_width"):
        default_decode_size = (int(route_args.video_height), int(route_args.video_width))
    target_image_size = _load_decode_target_size_lookup(
        getattr(route_args, "dataset_video_size_map_path", None),
        default_size=default_decode_size,
    )
    action_layout_name = str(getattr(route_args, "action_layout", None) or "extended_hand_162")
    action_layout = get_action_layout(action_layout_name)
    action_dim = int(getattr(route_args, "max_action_dim", None) or action_layout.dim)
    child = _load_single_lerobot_dataset(
        0,
        data_configs=data_configs.lerobot_datasets,
        image_transforms=image_transforms,
        download_videos=True,
        video_backend=getattr(route_args, "video_backend", None),
        chunk_size=int(getattr(route_args, "chunk_size", 1) or 1),
        split=split,
        lazy=True,
        target_image_size=target_image_size,
        add_joint_in_action=bool(getattr(route_args, "add_joint_in_action", True)),
        target_action_fps=getattr(route_args, "target_action_fps", None),
        action_dim=action_dim,
        action_layout=action_layout_name,
    )
    if child is None:
        raise RuntimeError(f"Indexed LeRobot direct loader returned no dataset for route={route.route_id}")
    holder = MultiLeRobotDataset.__new__(MultiLeRobotDataset)
    holder._datasets = [child]
    holder._loaded_data_configs = list(data_configs.lerobot_datasets)
    holder.apply_subset_after_load(split=split)
    child = holder._datasets[0]
    return child, _unwrap_dataset(child)


def _build_route_record(route: DataRoute, args: Any) -> dict[str, Any]:
    child = None
    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured_stdout), contextlib.redirect_stderr(captured_stderr):
            child, leaf = _load_compiler_child_direct(route, args)
        from humaniom.data.sources.lerobot.lazy.dataset import LazyLeRobotDataset

        if isinstance(leaf, LazyLeRobotDataset):
            return _extract_lazy_record(route, child, leaf)
        raise TypeError(
            f"Unsupported indexed LeRobot backend: route={route.route_id} leaf={type(leaf).__name__}"
        )
    except Exception as exc:
        tail = (captured_stdout.getvalue() + "\n" + captured_stderr.getvalue())[-4000:]
        raise RuntimeError(
            f"Indexed LeRobot route export failed: route={route.route_id} repo_id={route.repo_id}; "
            f"captured_tail={tail!r}"
        ) from exc
    finally:
        if child is not None:
            close_dataset_tree(child)


@dataclass(frozen=True)
class _CompileTask:
    route: dict[str, Any]
    part_path: str


def _init_index_worker(args: Any) -> None:
    global _INDEX_BUILD_ARGS
    _INDEX_BUILD_ARGS = args


def _build_route_task(task: _CompileTask) -> dict[str, Any]:
    if _INDEX_BUILD_ARGS is None:
        raise RuntimeError("Indexed LeRobot worker was not initialized")
    route = DataRoute.from_dict(task.route)
    try:
        record = _build_route_record(route, _INDEX_BUILD_ARGS)
        part_path = Path(task.part_path)
        part_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = part_path.with_name(f".{part_path.name}.{os.getpid()}.tmp")
        tmp_path.write_text(json.dumps(record, ensure_ascii=True, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, part_path)
        return {
            "route_id": route.route_id,
            "backend": record["backend"],
            "episodes": len(record.get("episode_ids") or []),
            "frames": int(record.get("base_num_frames", 0)),
        }
    finally:
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _part_is_valid(path: Path, route: DataRoute) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        int(payload.get("version", -1)) == _INDEX_VERSION
        and str(payload.get("route_id", "")) == route.route_id
        and int(payload.get("base_length", -1)) > 0
        and str(payload.get("backend", "")) in _INDEX_BACKENDS
        and (not requires_strict_sample_errors(route) or payload.get("strict_sample_errors") is True)
    )


def _route_image_inputs(route: DataRoute) -> dict[str, Any]:
    """Bind cached source decoding to the resolved canvas and preprocessing policy."""
    return {"target_hw": [int(route.target_height), int(route.target_width)],
            "image_preprocessing": route.image_preprocessing}


def _lerobot_index_fingerprint(routes: list[DataRoute], args: Any) -> str:
    import hashlib
    from humaniom.data.backends.wan_base import (
        _video_size_map_dependency_paths,
    )
    from humaniom.data.config.runtime import source_runtime_override
    for route in routes:
        if route.kind == "lerobot":
            require_indexed_source_support(route)

    size_map_paths = (
        _video_size_map_dependency_paths(
            str(args.dataset_video_size_map_path)
        )
        if args.dataset_video_size_map_path
        else ()
    )
    size_map_signature: Any = None
    if len(size_map_paths) == 1:
        size_map_signature = _stat_signature(size_map_paths[0])
    elif size_map_paths:
        size_map_signature = [
            _stat_signature(path) for path in size_map_paths
        ]
    payload = {
        "version": _INDEX_VERSION,
        "routes": [
            {
                "route_id": route.route_id,
                "repo_id": route.repo_id,
                "tag": route.tag,
                "length": int(route.length),
                "source_yaml": route.source_yaml,
                "config_ordinal": int(route.config_ordinal),
                "truncate_video_keys": list(route.truncate_video_keys),
                "source_id": route.source_id,
                "split_mode": route.split_mode,
                "split_content_digest": route.split_content_digest,
                "image_inputs": _route_image_inputs(route),
            }
            for route in routes
            if route.kind == "lerobot"
        ],
        "args": {
            "chunk_size": args.chunk_size,
            "clip_anchor_stride": args.clip_anchor_stride,
            "target_action_fps": args.target_action_fps,
            "action_layout": args.action_layout,
            "max_action_dim": args.max_action_dim,
            "add_joint_in_action": args.add_joint_in_action,
            "lazy_data": args.lazy_data,
            "vla_transform": args.vla_transform,
            "dataset_video_size_map_path": args.dataset_video_size_map_path,
        },
        "dependencies": _config_dependency_signatures(
            sorted({str(route.leaf_path) for route in routes if route.kind == "lerobot"})
        ),
        "size_map": size_map_signature,
        "path_aliases": str(get_project_env("DATA_PATH_ALIASES", "") or ""),
    }
    source_strides = args.clip_anchor_stride_by_source
    if source_strides:
        payload["args"]["clip_anchor_stride_by_source"] = source_strides
    source_profiles = {
        source_id: profile.to_dict()
        for source_id in {route.source_id for route in routes}
        if (profile := source_runtime_override(args, source_id)) is not None
    }
    if source_profiles:
        payload["args"]["source_runtime_overrides"] = source_profiles
    if any(requires_strict_sample_errors(route) for route in routes if route.kind == "lerobot"):
        payload["strict_sample_error_policy_version"] = 1
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.blake2s(encoded).hexdigest()[:24]


def _cache_base_dir(args: Any) -> Path:
    configured = str(args.lerobot_index_cache_dir or "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path.cwd() / "work_dirs" / "cache" / "indexed_lerobot").resolve()


def _consolidate_cache(
    cache_path: Path,
    routes: list[DataRoute],
    fingerprint: str,
    *,
    rebuild_attempt_id: str | None = None,
) -> None:
    lerobot_routes = [route for route in routes if route.kind == "lerobot"]
    parts_dir = cache_path / "parts"
    records_tmp = cache_path / f".route_records.{os.getpid()}.bin.tmp"
    offsets_tmp = cache_path / f".route_record_offsets.{os.getpid()}.npy.tmp"
    route_episode_offsets_tmp = cache_path / f".route_episode_offsets.{os.getpid()}.npy.tmp"
    episode_ids_tmp = cache_path / f".episode_ids.{os.getpid()}.npy.tmp"
    episode_lengths_tmp = cache_path / f".episode_lengths.{os.getpid()}.npy.tmp"
    cumulative_lengths_tmp = cache_path / f".cumulative_lengths.{os.getpid()}.npy.tmp"
    episode_task_indices_tmp = cache_path / f".episode_task_indices.{os.getpid()}.npy.tmp"

    episode_counts: list[int] = []
    for route_index, route in enumerate(lerobot_routes):
        part_path = parts_dir / f"route_{route_index:06d}.json"
        if not _part_is_valid(part_path, route):
            raise RuntimeError(f"Missing or invalid indexed LeRobot part: route={route.route_id} path={part_path}")
        payload = json.loads(part_path.read_text(encoding="utf-8"))
        episode_counts.append(len(payload.get("episode_ids") or []))

    total_episodes = int(sum(episode_counts))
    episode_ids = np.lib.format.open_memmap(episode_ids_tmp, mode="w+", dtype=np.int64, shape=(total_episodes,))
    episode_lengths = np.lib.format.open_memmap(episode_lengths_tmp, mode="w+", dtype=np.int64, shape=(total_episodes,))
    cumulative_lengths = np.lib.format.open_memmap(cumulative_lengths_tmp, mode="w+", dtype=np.int64, shape=(total_episodes,))
    episode_task_indices = np.lib.format.open_memmap(episode_task_indices_tmp, mode="w+", dtype=np.int32, shape=(total_episodes,))
    route_episode_offsets = np.lib.format.open_memmap(
        route_episode_offsets_tmp,
        mode="w+",
        dtype=np.int64,
        shape=(len(lerobot_routes) + 1,),
    )
    route_record_offsets = np.lib.format.open_memmap(
        offsets_tmp,
        mode="w+",
        dtype=np.int64,
        shape=(len(lerobot_routes) + 1,),
    )

    route_summaries: list[dict[str, Any]] = []
    episode_cursor = 0
    byte_cursor = 0
    route_episode_offsets[0] = 0
    route_record_offsets[0] = 0
    with records_tmp.open("wb") as records_file:
        for route_index, route in enumerate(lerobot_routes):
            part_path = parts_dir / f"route_{route_index:06d}.json"
            payload = json.loads(part_path.read_text(encoding="utf-8"))
            ids = np.asarray(payload.pop("episode_ids", []), dtype=np.int64)
            lengths = np.asarray(payload.pop("episode_lengths", []), dtype=np.int64)
            cumulative = np.asarray(payload.pop("cumulative_lengths", []), dtype=np.int64)
            task_indices = np.asarray(payload.pop("episode_task_indices", []), dtype=np.int32)
            count = int(ids.shape[0])
            if not (count == int(lengths.shape[0]) == int(cumulative.shape[0]) == int(task_indices.shape[0])):
                raise RuntimeError(f"Indexed LeRobot episode array mismatch: route={route.route_id}")
            end = episode_cursor + count
            episode_ids[episode_cursor:end] = ids
            episode_lengths[episode_cursor:end] = lengths
            cumulative_lengths[episode_cursor:end] = cumulative
            episode_task_indices[episode_cursor:end] = task_indices
            episode_cursor = end
            route_episode_offsets[route_index + 1] = episode_cursor

            encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
            records_file.write(encoded)
            byte_cursor += len(encoded)
            route_record_offsets[route_index + 1] = byte_cursor
            route_summaries.append(
                {
                    "route_id": route.route_id,
                    "repo_id": route.repo_id,
                    "source_yaml": route.source_yaml,
                    "config_ordinal": int(route.config_ordinal),
                    "backend": payload["backend"],
                    "base_length": int(payload["base_length"]),
                    "base_num_frames": int(payload["base_num_frames"]),
                    "fps": float(payload["fps"]),
                    "select_video_keys": list(payload.get("select_video_keys") or []),
                    "select_state_keys": list(payload.get("select_state_keys") or []),
                    "select_action_keys": list(payload.get("select_action_keys") or []),
                    "action_transform_meta": dict(payload.get("action_transform_meta") or {}),
                    "strict_sample_errors": bool(payload.get("strict_sample_errors", False)),
                    "segment_boundary_report": payload.get("segment_boundary_report"),
                    "image_geometry": (payload.get("runtime_extension") or {}).get("image_geometry"),
                    "image_inputs": _route_image_inputs(route),
                    "episode_count": count,
                }
            )

    for array in (
        episode_ids,
        episode_lengths,
        cumulative_lengths,
        episode_task_indices,
        route_episode_offsets,
        route_record_offsets,
    ):
        array.flush()
    del episode_ids, episode_lengths, cumulative_lengths, episode_task_indices, route_episode_offsets, route_record_offsets

    final_pairs = (
        (records_tmp, cache_path / "route_records.bin"),
        (offsets_tmp, cache_path / "route_record_offsets.npy"),
        (route_episode_offsets_tmp, cache_path / "route_episode_offsets.npy"),
        (episode_ids_tmp, cache_path / "episode_ids.npy"),
        (episode_lengths_tmp, cache_path / "episode_lengths.npy"),
        (cumulative_lengths_tmp, cache_path / "cumulative_lengths.npy"),
        (episode_task_indices_tmp, cache_path / "episode_task_indices.npy"),
    )
    for source, target in final_pairs:
        os.replace(source, target)

    manifest = {
        "version": _INDEX_VERSION,
        "fingerprint": fingerprint,
        "created_at": time.time(),
        "route_count": len(lerobot_routes),
        "episode_count": total_episodes,
        "sample_count": int(sum(int(route.length) for route in lerobot_routes)),
        "routes": route_summaries,
    }
    if rebuild_attempt_id is not None:
        manifest["rebuild_attempt_id"] = rebuild_attempt_id
    manifest_tmp = cache_path / f".manifest.{os.getpid()}.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=True, sort_keys=True), encoding="utf-8")
    os.replace(manifest_tmp, cache_path / "manifest.json")


def _indexed_route_semantic_key(
    *,
    repo_id: str | None,
    config_ordinal: int,
    video_keys: list[str] | tuple[str, ...],
) -> tuple[Any, ...]:
    return (
        str(repo_id or ""),
        int(config_ordinal),
        tuple(str(key) for key in video_keys),
    )


def _semantic_cache_route_indices(
    cache: "LeRobotRouteIndex",
    routes: list[DataRoute],
    *,
    clip_anchor_stride: int,
    clip_anchor_stride_by_source: Mapping[str, int] | None = None,
) -> list[int]:
    cached_by_key: dict[tuple[Any, ...], list[int]] = {}
    for route_index, summary in enumerate(cache.routes):
        key = _indexed_route_semantic_key(
            repo_id=summary.get("repo_id"),
            config_ordinal=int(summary.get("config_ordinal", -1)),
            video_keys=list(summary.get("select_video_keys") or []),
        )
        cached_by_key.setdefault(key, []).append(route_index)

    selected: list[int] = []
    for route in routes:
        key = _indexed_route_semantic_key(
            repo_id=route.repo_id,
            config_ordinal=route.config_ordinal,
            video_keys=route.truncate_video_keys,
        )
        candidates = cached_by_key.get(key, [])
        if len(candidates) != 1:
            raise ValueError(
                "Indexed LeRobot semantic route is missing or ambiguous: "
                f"key={key!r} matches={len(candidates)}"
            )
        route_index = int(candidates[0])
        summary = cache.route_summary(route_index)
        _cached_strict_sample_errors(summary, route)
        if summary.get("image_inputs") != _route_image_inputs(route):
            raise ValueError(f"Indexed LeRobot image input contract changed: route={route.route_id}")
        base_length = int(summary.get("base_length", -1))
        stride = (clip_anchor_stride_by_source or {}).get(route.source_id, clip_anchor_stride)
        expected_length = int(math.ceil(base_length / max(1, int(stride))))
        if expected_length != int(route.length):
            raise ValueError(
                "Indexed LeRobot semantic route length changed: "
                f"route={route.route_id} cached_base={base_length} "
                f"stride={stride} cached_length={expected_length} "
                f"current_length={route.length}"
            )
        if str(summary.get("backend", "")) not in _INDEX_BACKENDS:
            raise ValueError(
                "Indexed LeRobot semantic route backend is unsupported: "
                f"route={route.route_id} backend={summary.get('backend')!r}"
            )
        selected.append(route_index)
    return selected


def _materialize_semantic_subset_cache(
    source_cache_path: Path,
    target_cache_path: Path,
    routes: list[DataRoute],
    source_route_indices: list[int],
    fingerprint: str,
) -> None:
    if len(routes) != len(source_route_indices):
        raise ValueError("Indexed LeRobot semantic subset route count mismatch")

    source_cache = LeRobotRouteIndex(source_cache_path)
    temporary_paths: list[Path] = []
    try:
        episode_counts = [
            int(source_cache.route_summary(index).get("episode_count", -1))
            for index in source_route_indices
        ]
        if any(count < 0 for count in episode_counts):
            raise ValueError(
                "Indexed LeRobot semantic source cache is missing episode counts"
            )
        total_episodes = int(sum(episode_counts))
        suffix = f".{os.getpid()}.semantic.tmp"
        records_tmp = target_cache_path / f"route_records{suffix}"
        offsets_tmp = target_cache_path / f"route_record_offsets{suffix}.npy"
        route_episode_offsets_tmp = target_cache_path / f"route_episode_offsets{suffix}.npy"
        episode_ids_tmp = target_cache_path / f"episode_ids{suffix}.npy"
        episode_lengths_tmp = target_cache_path / f"episode_lengths{suffix}.npy"
        cumulative_lengths_tmp = target_cache_path / f"cumulative_lengths{suffix}.npy"
        episode_task_indices_tmp = target_cache_path / f"episode_task_indices{suffix}.npy"
        temporary_paths.extend(
            (
                records_tmp,
                offsets_tmp,
                route_episode_offsets_tmp,
                episode_ids_tmp,
                episode_lengths_tmp,
                cumulative_lengths_tmp,
                episode_task_indices_tmp,
            )
        )

        episode_ids = np.lib.format.open_memmap(
            episode_ids_tmp, mode="w+", dtype=np.int64, shape=(total_episodes,)
        )
        episode_lengths = np.lib.format.open_memmap(
            episode_lengths_tmp, mode="w+", dtype=np.int64, shape=(total_episodes,)
        )
        cumulative_lengths = np.lib.format.open_memmap(
            cumulative_lengths_tmp, mode="w+", dtype=np.int64, shape=(total_episodes,)
        )
        episode_task_indices = np.lib.format.open_memmap(
            episode_task_indices_tmp, mode="w+", dtype=np.int32, shape=(total_episodes,)
        )
        route_episode_offsets = np.lib.format.open_memmap(
            route_episode_offsets_tmp,
            mode="w+",
            dtype=np.int64,
            shape=(len(routes) + 1,),
        )
        route_record_offsets = np.lib.format.open_memmap(
            offsets_tmp,
            mode="w+",
            dtype=np.int64,
            shape=(len(routes) + 1,),
        )

        route_summaries: list[dict[str, Any]] = []
        episode_cursor = 0
        byte_cursor = 0
        route_episode_offsets[0] = 0
        route_record_offsets[0] = 0
        with records_tmp.open("wb") as records_file:
            for route_index, (route, source_route_index) in enumerate(
                zip(routes, source_route_indices)
            ):
                payload = source_cache.load_route_record(source_route_index)
                cached_tag = str(payload.get("tag", "") or "")
                if cached_tag != str(route.tag or ""):
                    raise ValueError(
                        "Indexed LeRobot semantic route tag changed: "
                        f"route={route.route_id} cached={cached_tag!r} current={route.tag!r}"
                    )
                ids = np.asarray(payload.pop("episode_ids"), dtype=np.int64)
                lengths = np.asarray(payload.pop("episode_lengths"), dtype=np.int64)
                cumulative = np.asarray(payload.pop("cumulative_lengths"), dtype=np.int64)
                task_indices = np.asarray(
                    payload.pop("episode_task_indices"), dtype=np.int32
                )
                count = int(ids.shape[0])
                if count != episode_counts[route_index] or not (
                    count
                    == int(lengths.shape[0])
                    == int(cumulative.shape[0])
                    == int(task_indices.shape[0])
                ):
                    raise ValueError(
                        "Indexed LeRobot semantic route episode arrays changed: "
                        f"route={route.route_id}"
                    )
                end = episode_cursor + count
                episode_ids[episode_cursor:end] = ids
                episode_lengths[episode_cursor:end] = lengths
                cumulative_lengths[episode_cursor:end] = cumulative
                episode_task_indices[episode_cursor:end] = task_indices
                episode_cursor = end
                route_episode_offsets[route_index + 1] = episode_cursor

                payload["route_id"] = route.route_id
                payload["source_yaml"] = route.source_yaml
                payload["repo_id"] = route.repo_id
                payload["tag"] = route.tag
                encoded = json.dumps(
                    payload,
                    ensure_ascii=True,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                records_file.write(encoded)
                byte_cursor += len(encoded)
                route_record_offsets[route_index + 1] = byte_cursor
                source_summary = source_cache.route_summary(source_route_index)
                route_summaries.append(
                    {
                        **source_summary,
                        "route_id": route.route_id,
                        "repo_id": route.repo_id,
                        "source_yaml": route.source_yaml,
                        "config_ordinal": int(route.config_ordinal),
                        "episode_count": count,
                    }
                )

        for array in (
            episode_ids,
            episode_lengths,
            cumulative_lengths,
            episode_task_indices,
            route_episode_offsets,
            route_record_offsets,
        ):
            array.flush()
        del (
            episode_ids,
            episode_lengths,
            cumulative_lengths,
            episode_task_indices,
            route_episode_offsets,
            route_record_offsets,
        )

        final_pairs = (
            (records_tmp, target_cache_path / "route_records.bin"),
            (offsets_tmp, target_cache_path / "route_record_offsets.npy"),
            (
                route_episode_offsets_tmp,
                target_cache_path / "route_episode_offsets.npy",
            ),
            (episode_ids_tmp, target_cache_path / "episode_ids.npy"),
            (episode_lengths_tmp, target_cache_path / "episode_lengths.npy"),
            (cumulative_lengths_tmp, target_cache_path / "cumulative_lengths.npy"),
            (
                episode_task_indices_tmp,
                target_cache_path / "episode_task_indices.npy",
            ),
        )
        for source, target in final_pairs:
            os.replace(source, target)
            temporary_paths.remove(source)

        manifest = {
            "version": _INDEX_VERSION,
            "fingerprint": fingerprint,
            "created_at": time.time(),
            "route_count": len(routes),
            "episode_count": total_episodes,
            "sample_count": int(sum(int(route.length) for route in routes)),
            "routes": route_summaries,
            "semantic_migration": {
                "schema": "humaniom.indexed_lerobot_semantic_migration.v1",
                "source_cache": str(source_cache_path),
                "source_fingerprint": str(source_cache.manifest.get("fingerprint", "")),
                "filtered_route_count": int(len(source_cache.routes) - len(routes)),
            },
        }
        manifest_tmp = target_cache_path / f".manifest.{os.getpid()}.semantic.tmp"
        temporary_paths.append(manifest_tmp)
        manifest_tmp.write_text(
            json.dumps(manifest, ensure_ascii=True, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(manifest_tmp, target_cache_path / "manifest.json")
        temporary_paths.remove(manifest_tmp)
    finally:
        source_cache.close()
        for path in temporary_paths:
            try:
                path.unlink()
            except FileNotFoundError:
                pass


def build_or_load_lerobot_index(
    routes: list[DataRoute],
    *,
    args: Any,
) -> Path:
    from humaniom.data.config.runtime import source_runtime_override

    if not _parse_bool(args.lazy_data):
        raise ValueError("Physical indexed LeRobot LeRobot mode requires --lazy-data True")
    lerobot_routes = [route for route in routes if route.kind == "lerobot"]
    if not lerobot_routes:
        raise ValueError("Indexed LeRobot cache requires at least one LeRobot route")
    fingerprint = _lerobot_index_fingerprint(lerobot_routes, args)
    base_dir = _cache_base_dir(args)
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_path = base_dir / f"{_INDEX_STORAGE_PREFIX}{fingerprint}"
    cache_path.mkdir(parents=True, exist_ok=True)
    lock_path = base_dir / f"{_INDEX_STORAGE_PREFIX}{fingerprint}.lock"
    rebuild = _parse_bool(args.lerobot_index_rebuild)
    rebuild_attempt_id = _rebuild_attempt_id() if rebuild else None
    workers = max(1, int(args.lerobot_index_workers or 8))
    expected_route_ids = [route.route_id for route in lerobot_routes]

    def find_compatible_existing_cache() -> tuple[Path, list[int] | None] | None:
        if any(source_runtime_override(args, route.source_id) is not None for route in lerobot_routes):
            return None
        expected = [route.route_id for route in lerobot_routes]
        semantic_candidates: list[tuple[int, str, Path, list[int]]] = []
        for candidate in sorted(base_dir.glob(f"{_INDEX_STORAGE_PREFIX}*")):
            if candidate == cache_path or not candidate.is_dir():
                continue
            manifest_path = candidate / "manifest.json"
            if not manifest_path.is_file():
                continue
            cache: LeRobotRouteIndex | None = None
            try:
                cache = LeRobotRouteIndex(candidate)
                route_indices = _semantic_cache_route_indices(
                    cache,
                    lerobot_routes,
                    clip_anchor_stride=max(1, int(args.clip_anchor_stride or 1)),
                    clip_anchor_stride_by_source=args.clip_anchor_stride_by_source,
                )
                if cache.route_ids == expected:
                    print(
                        "[indexed_lerobot][cache] "
                        f"action=fingerprint_fallback rank={_rank_context()} "
                        f"source={candidate} target={cache_path} routes={len(expected)}",
                        flush=True,
                    )
                    return candidate, None
                semantic_candidates.append(
                    (
                        int(len(cache.routes) - len(lerobot_routes)),
                        str(candidate),
                        candidate,
                        route_indices,
                    )
                )
            except Exception as exc:
                print(
                    "[indexed_lerobot][cache][warn] "
                    f"action=fingerprint_fallback_rejected source={candidate} "
                    f"error={type(exc).__name__}: {exc}",
                    flush=True,
                )
            finally:
                if cache is not None:
                    cache.close()
        if not semantic_candidates:
            return None
        _, _, candidate, route_indices = min(semantic_candidates)
        return candidate, route_indices

    with lock_path.open("a+", encoding="utf-8") as lock_file:
        if fcntl is not None:
            print(
                f"[indexed_lerobot][cache] action=wait_lock rank={_rank_context()} path={lock_path}",
                flush=True,
            )
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)

        manifest_path = cache_path / "manifest.json"
        rebuild_state_path = cache_path / _REBUILD_STATE_FILENAME
        if rebuild:
            manifest_payload: dict[str, Any] | None = None
            try:
                loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded_manifest, dict):
                    manifest_payload = loaded_manifest
            except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError):
                pass
            if (
                manifest_payload is not None
                and str(manifest_payload.get("rebuild_attempt_id", ""))
                == rebuild_attempt_id
            ):
                cache = LeRobotRouteIndex(cache_path)
                if cache.route_ids != expected_route_ids:
                    cache.close()
                    raise RuntimeError(
                        f"Indexed LeRobot cache route mismatch: path={cache_path} "
                        f"cached={len(cache.route_ids)} expected={len(expected_route_ids)}"
                    )
                cache.close()
                _atomic_write_rebuild_state(
                    rebuild_state_path,
                    {
                        "schema": "humaniom.indexed_lerobot_rebuild.v1",
                        "fingerprint": fingerprint,
                        "attempt_id": rebuild_attempt_id,
                        "status": "complete",
                        "updated_at": time.time(),
                    },
                )
                print(
                    "[indexed_lerobot][cache] "
                    f"action=cache_hit_after_peer_rebuild rank={_rank_context()} "
                    f"attempt_id={rebuild_attempt_id} path={cache_path} "
                    f"routes={len(expected_route_ids)}",
                    flush=True,
                )
                return cache_path

            rebuild_state = _read_rebuild_state(rebuild_state_path)
            resume_rebuild = bool(
                rebuild_state is not None
                and rebuild_state.get("schema") == "humaniom.indexed_lerobot_rebuild.v1"
                and str(rebuild_state.get("fingerprint", "")) == fingerprint
                and str(rebuild_state.get("attempt_id", "")) == rebuild_attempt_id
            )
            if resume_rebuild:
                print(
                    "[indexed_lerobot][cache] "
                    f"action=resume_rebuild rank={_rank_context()} "
                    f"attempt_id={rebuild_attempt_id} path={cache_path}",
                    flush=True,
                )
            else:
                shutil.rmtree(cache_path / "parts", ignore_errors=True)
                for name in (
                    "manifest.json",
                    "route_records.bin",
                    "route_record_offsets.npy",
                    "route_episode_offsets.npy",
                    "episode_ids.npy",
                    "episode_lengths.npy",
                    "cumulative_lengths.npy",
                    "episode_task_indices.npy",
                ):
                    try:
                        (cache_path / name).unlink()
                    except FileNotFoundError:
                        pass
                _atomic_write_rebuild_state(
                    rebuild_state_path,
                    {
                        "schema": "humaniom.indexed_lerobot_rebuild.v1",
                        "fingerprint": fingerprint,
                        "attempt_id": rebuild_attempt_id,
                        "status": "building",
                        "updated_at": time.time(),
                    },
                )
                print(
                    "[indexed_lerobot][cache] "
                    f"action=rebuild_start rank={_rank_context()} "
                    f"attempt_id={rebuild_attempt_id} path={cache_path}",
                    flush=True,
                )
        if manifest_path.is_file() and not rebuild:
            cache = LeRobotRouteIndex(cache_path)
            if cache.route_ids != expected_route_ids:
                raise RuntimeError(
                    f"Indexed LeRobot cache route mismatch: path={cache_path} "
                    f"cached={len(cache.route_ids)} expected={len(expected_route_ids)}"
                )
            cache.close()
            print(
                f"[indexed_lerobot][cache] action=cache_hit rank={_rank_context()} "
                f"path={cache_path} routes={len(expected_route_ids)}",
                flush=True,
            )
            return cache_path

        if not rebuild:
            compatible = find_compatible_existing_cache()
            if compatible is not None:
                compatible_cache_path, semantic_route_indices = compatible
                if semantic_route_indices is None:
                    return compatible_cache_path
                _materialize_semantic_subset_cache(
                    compatible_cache_path,
                    cache_path,
                    lerobot_routes,
                    semantic_route_indices,
                    fingerprint,
                )
                print(
                    "[indexed_lerobot][cache] "
                    f"action=semantic_fallback rank={_rank_context()} "
                    f"source={compatible_cache_path} target={cache_path} "
                    f"routes={len(lerobot_routes)}",
                    flush=True,
                )
                return cache_path

        parts_dir = cache_path / "parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        pending_routes: list[tuple[int, DataRoute, Path]] = []
        completed = 0
        for route_index, route in enumerate(lerobot_routes):
            part_path = parts_dir / f"route_{route_index:06d}.json"
            if _part_is_valid(part_path, route):
                completed += 1
            else:
                pending_routes.append((route_index, route, part_path))
        print(
            "[indexed_lerobot][cache] "
            f"action=build_start rank={_rank_context()} path={cache_path} workers={workers} "
            f"routes={len(lerobot_routes)} resumed={completed} pending={len(pending_routes)}",
            flush=True,
        )

        if pending_routes:
            if workers <= 1:
                _init_index_worker(args)
                for route_index, route, part_path in pending_routes:
                    _build_route_task(_CompileTask(route=asdict(route), part_path=str(part_path)))
                    completed += 1
                    if completed % 10 == 0 or completed == len(lerobot_routes):
                        print(
                            f"[indexed_lerobot][cache] action=build_route progress={completed}/{len(lerobot_routes)} "
                            f"route={route.route_id}",
                            flush=True,
                        )
            else:
                executor = ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=mp.get_context("spawn"),
                    initializer=_init_index_worker,
                    initargs=(args,),
                )
                pending: dict[Future[dict[str, Any]], tuple[int, DataRoute, Path]] = {}
                cursor = 0
                max_inflight = max(1, workers * 2)

                def submit_more() -> None:
                    nonlocal cursor
                    while len(pending) < max_inflight and cursor < len(pending_routes):
                        route_index, route, part_path = pending_routes[cursor]
                        cursor += 1
                        future = executor.submit(
                            _build_route_task,
                            _CompileTask(route=asdict(route), part_path=str(part_path)),
                        )
                        pending[future] = (route_index, route, part_path)

                try:
                    submit_more()
                    while pending:
                        done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                        for future in done:
                            _, route, _ = pending.pop(future)
                            result = future.result()
                            completed += 1
                            if completed % 10 == 0 or completed == len(lerobot_routes):
                                print(
                                    "[indexed_lerobot][cache] "
                                    f"action=build_route progress={completed}/{len(lerobot_routes)} "
                                    f"backend={result['backend']} episodes={result['episodes']} "
                                    f"route={route.route_id}",
                                    flush=True,
                                )
                        submit_more()
                finally:
                    executor.shutdown(wait=True, cancel_futures=True)

        print(
            f"[indexed_lerobot][cache] action=consolidate routes={len(lerobot_routes)} path={cache_path}",
            flush=True,
        )
        _consolidate_cache(
            cache_path,
            lerobot_routes,
            fingerprint,
            rebuild_attempt_id=rebuild_attempt_id,
        )
        if rebuild:
            _atomic_write_rebuild_state(
                rebuild_state_path,
                {
                    "schema": "humaniom.indexed_lerobot_rebuild.v1",
                    "fingerprint": fingerprint,
                    "attempt_id": rebuild_attempt_id,
                    "status": "complete",
                    "updated_at": time.time(),
                },
            )
        print(
            f"[indexed_lerobot][cache] action=build_complete path={cache_path} routes={len(lerobot_routes)}",
            flush=True,
        )
        return cache_path


class LeRobotRouteIndex:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        manifest_path = self.path / "manifest.json"
        if not manifest_path.is_file():
            lock_path = self.path.parent / f"{self.path.name}.lock"
            if lock_path.is_file():
                try:
                    import fcntl
                    with lock_path.open("r") as lf:
                        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
            for _retry in range(30):
                if manifest_path.is_file():
                    break
                import time as _time
                _time.sleep(1.0)
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(self.manifest.get("version", -1)) != _INDEX_VERSION:
            raise ValueError(f"Unsupported indexed LeRobot cache version: {manifest_path}")
        self.routes = list(self.manifest.get("routes") or [])
        self.route_ids = [str(route["route_id"]) for route in self.routes]
        self.route_index_by_id = {route_id: index for index, route_id in enumerate(self.route_ids)}
        if len(self.route_index_by_id) != len(self.route_ids):
            raise ValueError(f"Duplicate route ids in indexed LeRobot cache: {self.path}")
        self._open_files()

    def _open_files(self) -> None:
        self.route_record_offsets = np.load(self.path / "route_record_offsets.npy", mmap_mode="r")
        self.route_episode_offsets = np.load(self.path / "route_episode_offsets.npy", mmap_mode="r")
        self.episode_ids = np.load(self.path / "episode_ids.npy", mmap_mode="r")
        self.episode_lengths = np.load(self.path / "episode_lengths.npy", mmap_mode="r")
        self.cumulative_lengths = np.load(self.path / "cumulative_lengths.npy", mmap_mode="r")
        self.episode_task_indices = np.load(self.path / "episode_task_indices.npy", mmap_mode="r")
        self._records_file = (self.path / "route_records.bin").open("rb")
        self._records_mmap = mmap.mmap(self._records_file.fileno(), 0, access=mmap.ACCESS_READ)

    def __getstate__(self):
        return {"path": str(self.path)}

    def __setstate__(self, state):
        self.path = Path(state["path"])
        self.manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        self.routes = list(self.manifest.get("routes") or [])
        self.route_ids = [str(route["route_id"]) for route in self.routes]
        self.route_index_by_id = {route_id: index for index, route_id in enumerate(self.route_ids)}
        self._open_files()

    def close(self) -> None:
        mmap_obj = getattr(self, "_records_mmap", None)
        if mmap_obj is not None:
            try:
                mmap_obj.close()
            except Exception:
                pass
        file_obj = getattr(self, "_records_file", None)
        if file_obj is not None:
            try:
                file_obj.close()
            except Exception:
                pass
        self._records_mmap = None
        self._records_file = None

    def route_index(self, route_id: str) -> int:
        try:
            return int(self.route_index_by_id[str(route_id)])
        except KeyError as exc:
            raise KeyError(f"Route is absent from indexed LeRobot cache: {route_id}") from exc

    def route_summary(self, route_index: int) -> dict[str, Any]:
        return self.routes[int(route_index)]

    def load_route_record(self, route_index: int) -> dict[str, Any]:
        route_index = int(route_index)
        start = int(self.route_record_offsets[route_index])
        end = int(self.route_record_offsets[route_index + 1])
        payload = json.loads(self._records_mmap[start:end])
        ep_start = int(self.route_episode_offsets[route_index])
        ep_end = int(self.route_episode_offsets[route_index + 1])
        payload["episode_ids"] = self.episode_ids[ep_start:ep_end]
        payload["episode_lengths"] = self.episode_lengths[ep_start:ep_end]
        payload["cumulative_lengths"] = self.cumulative_lengths[ep_start:ep_end]
        payload["episode_task_indices"] = self.episode_task_indices[ep_start:ep_end]
        return payload

    def episode_arrays(self, route_index: int):
        """Read frame routing from mmap without rebuilding any source converter."""
        start = int(self.route_episode_offsets[route_index])
        end = int(self.route_episode_offsets[route_index + 1])
        return self.episode_ids[start:end], self.cumulative_lengths[start:end]


class _ScopedParquetCache:
    def __init__(self) -> None:
        self.active_route = -1
        self.max_size = max(
            1,
            int(
                get_project_env(
                    "FLAT_DATASET_GLOBAL_PARQUET_CACHE_SIZE",
                    "32",
                )
                or 32
            ),
        )
        self._data: OrderedDict[tuple[int, int], dict[str, np.ndarray]] = OrderedDict()

    def set_route(self, route_index: int) -> None:
        self.active_route = int(route_index)

    def _key(self, episode_index: int) -> tuple[int, int]:
        return (int(self.active_route), int(episode_index))

    def get(self, episode_index: int, default=None):
        key = self._key(episode_index)
        value = self._data.get(key, default)
        if value is not default:
            self._data.move_to_end(key)
        return value

    def __setitem__(self, episode_index: int, value: dict[str, np.ndarray]) -> None:
        key = self._key(episode_index)
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)

    def move_to_end(self, episode_index: int) -> None:
        key = self._key(episode_index)
        if key in self._data:
            self._data.move_to_end(key)

    def pop(self, episode_index: int, default=None):
        return self._data.pop(self._key(episode_index), default)

    def popitem(self, last: bool = True):
        for key in list(reversed(self._data)) if last else list(self._data):
            if int(key[0]) != int(self.active_route):
                continue
            value = self._data.pop(key)
            return int(key[1]), value
        raise KeyError("Scoped parquet cache is empty for active route")

    def __len__(self) -> int:
        return sum(1 for route_index, _ in self._data if int(route_index) == int(self.active_route))

    def clear(self) -> None:
        self._data.clear()


class _IndexedHfDatasetProxy:
    __slots__ = ("reader", "route_index")

    def __init__(self, reader: "IndexedLeRobotReader", route_index: int):
        self.reader = reader
        self.route_index = int(route_index)

    def __len__(self) -> int:
        return int(self.reader.base_num_frames(self.route_index))

    def __getitem__(self, indices):
        return _IndexedHfRows(self.reader, self.route_index, indices)


class _IndexedHfRows:
    __slots__ = ("reader", "route_index", "indices")

    def __init__(self, reader: "IndexedLeRobotReader", route_index: int, indices):
        self.reader = reader
        self.route_index = int(route_index)
        self.indices = [int(indices)] if isinstance(indices, int) else [int(value) for value in indices]

    def __getitem__(self, key: str):
        values = self.reader.hf_column(self.route_index, self.indices, str(key))
        return values[0] if len(self.indices) == 1 else values


class _ActionTransformDescriptor:
    def __init__(self, metadata: dict[str, Any]) -> None:
        self._humaniom_action_transform_metadata = ActionTransformMetadata(
            resamples_to_target_fps=bool(
                metadata.get("resamples_to_target_fps", False)
            ),
            requires_state_sequence=bool(
                metadata.get("requires_state_sequence", False)
            ),
            required_state_keys=tuple(
                str(key)
                for key in metadata.get("required_state_keys", ())
            ),
            action_frame_offset=int(metadata.get("action_frame_offset", 1)),
        )


class IndexedLeRobotReader:
    def __init__(
        self,
        cache: LeRobotRouteIndex,
        *,
        image_transforms: Any,
        state_cache_size: int = 64,
        defer_transient_decode_retry_to_parent: bool = False,
    ) -> None:
        self.cache = cache
        self.image_transforms = image_transforms
        self.state_cache_size = max(1, int(state_cache_size))
        self.defer_transient_decode_retry_to_parent = bool(defer_transient_decode_retry_to_parent)
        self._runtime_root_aliases = _parse_runtime_root_aliases()
        self._runtime_root_alias_logs: set[tuple[str, str]] = set()
        self._route_states: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._parquet_cache = _ScopedParquetCache()
        self._runtime = None
        self._active_route = -1
        self._active_state: dict[str, Any] | None = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_route_states"] = OrderedDict()
        state["_parquet_cache"] = _ScopedParquetCache()
        state["_runtime"] = None
        state["_active_route"] = -1
        state["_active_state"] = None
        state["_runtime_root_alias_logs"] = set()
        return state

    def close(self) -> None:
        runtime = self._runtime
        if runtime is not None:
            try:
                runtime.release_worker_state()
            except Exception:
                pass
        self._runtime = None
        self._active_route = -1
        self._active_state = None
        for state in self._route_states.values():
            _close_route_state(state)
        self._route_states.clear()
        self._parquet_cache.clear()
        from humaniom.data.storage.parquet import clear_parquet_cache
        clear_parquet_cache()
        self.cache.close()

    def _new_runtime(self, runtime_class=None):
        from humaniom.data.sources.lerobot.lazy.dataset import LazyLeRobotDataset
        from humaniom.data.sources.lerobot.lazy.runtime import (
            _BoundedCooldown,
            _BoundedSet,
            _Profiler,
            _env_flag,
            _env_float,
            _env_int,
            _normalize_lazy_video_backend,
            _parse_video_reader_with_fallback,
        )

        runtime_class = runtime_class or LazyLeRobotDataset
        if not issubclass(runtime_class, LazyLeRobotDataset):
            raise TypeError('Indexed runtime must derive from LazyLeRobotDataset')
        runtime = runtime_class.__new__(runtime_class)
        Dataset.__init__(runtime)
        runtime._decode_failure_streak = 0
        runtime._decode_fail_sleep_s = float(
            get_project_env("LAZY_DECODE_FAIL_SLEEP_S", "0.0") or 0.0
        )
        runtime._decode_fail_sleep_max_s = float(
            get_project_env(
                "LAZY_DECODE_FAIL_SLEEP_MAX_S",
                str(max(runtime._decode_fail_sleep_s, 0.0)),
            )
            or max(runtime._decode_fail_sleep_s, 0.0)
        )
        runtime._decode_fail_backoff = _env_flag("LAZY_DECODE_FAIL_BACKOFF", True)
        runtime._decode_gc_on_fail = _env_flag("LAZY_DECODE_GC_ON_FAIL", True)
        runtime._decode_malloc_trim_on_fail = _env_flag("LAZY_DECODE_MALLOC_TRIM_ON_FAIL", True)
        runtime._decode_clear_parquet_cache_on_fail = _env_flag("LAZY_DECODE_CLEAR_PARQUET_CACHE_ON_FAIL", False)
        runtime._decode_backend = str(
            get_project_env("LAZY_DECODE_BACKEND", "thread") or "thread"
        ).strip().lower()
        if runtime._decode_backend in {"proc", "subproc"}:
            runtime._decode_backend = "process"
        if runtime._decode_backend not in {"thread", "process"}:
            raise ValueError(
                f"Unsupported HUMANIOM_LAZY_DECODE_BACKEND={runtime._decode_backend!r}; "
                "expected thread or process."
            )
        runtime._decode_ipc_timeout_s = float(
            get_project_env("LAZY_DECODE_IPC_TIMEOUT", "10.0") or 10.0
        )
        runtime._decode_process_client = None
        runtime._decode_transient_video_cooldown_s = max(
            _env_float("LAZY_DECODE_TRANSIENT_VIDEO_COOLDOWN_S", 60.0), 0.0
        )
        runtime._video_backend = _normalize_lazy_video_backend(
            get_project_env("LAZY_VIDEO_BACKEND", "decord")
        )
        runtime._video_reader_with_fallback = _parse_video_reader_with_fallback(
            get_project_env("LAZY_VIDEO_READER_WITH_FALLBACK", "auto")
        )
        runtime._prof = _Profiler(interval=500)
        runtime._cache_max_size = max(
            1,
            int(get_project_env("LAZY_PARQUET_CACHE_SIZE", "8") or 8),
        )
        runtime._all_arrays = self._parquet_cache
        runtime._indexed_lerobot_runtime = True
        runtime._defer_transient_decode_retry_to_parent = self.defer_transient_decode_retry_to_parent
        runtime._use_virtual_frame_map = True
        runtime._validate_files_on_init = False
        runtime._frame_map = []
        runtime.filter_static_steps = False
        runtime.static_filter_key = "action"
        runtime.static_filter_eps = 1e-4
        runtime._keep_steps_path = None
        runtime._episode_keep_steps_by_id = {}
        runtime._raw_ep_to_length = {}
        runtime._keep_steps_summary = None
        runtime._bad_episode_ids = _BoundedSet(_env_int("LAZY_BAD_EPISODE_CACHE_SIZE", 128))
        runtime._bad_video_paths = _BoundedSet(_env_int("LAZY_BAD_VIDEO_CACHE_SIZE", 128))
        runtime._bad_parquet_paths = _BoundedSet(_env_int("LAZY_BAD_PARQUET_CACHE_SIZE", 128))
        runtime._transient_video_cooldowns = _BoundedCooldown(
            _env_int("LAZY_DECODE_TRANSIENT_VIDEO_COOLDOWN_CACHE_SIZE", 2048)
        )
        return runtime

    def _save_active_mutable_state(self) -> None:
        if self._runtime is None or self._active_state is None:
            return
        for name in (
            "_bad_episode_ids",
            "_bad_video_paths",
            "_bad_parquet_paths",
            "_transient_video_cooldowns",
        ):
            if hasattr(self._runtime, name):
                self._active_state[name] = getattr(self._runtime, name)
            else:
                self._active_state.pop(name, None)

    def _load_route_state(self, route_index: int, runtime_class, config) -> dict[str, Any]:
        from humaniom.data.sources.lerobot.lazy.runtime import _BoundedCooldown, _BoundedSet, _env_int

        route_index = int(route_index)
        state = self._route_states.get(route_index)
        if state is not None:
            _validate_cached_source_store(state["record"], config)
            self._route_states.move_to_end(route_index)
            return state
        record = self.cache.load_route_record(route_index)
        if record.get("backend") != "lazy_lerobot":
            raise TypeError(f"Route {route_index} is not a LazyLeRobot route")
        _validate_cached_source_store(record, config)
        episode_ids = record["episode_ids"]
        episode_lengths = record["episode_lengths"]
        rows = [_json_restore(row) for row in list(record.get("episode_rows") or [])]
        tasks = [str(value) for value in list(record.get("episode_tasks") or [])]
        multi_texts = [_json_restore(value) for value in list(record.get("episode_multi_texts") or [])]
        task_indices = record["episode_task_indices"]
        ids_list = [int(value) for value in episode_ids]
        state = {
            "record": record,
            "action_transform": _build_action_transform(_json_restore(record.get("action_transform_recipe"))),
            'state_transform': _build_action_transform(_json_restore(record.get('state_transform_recipe'))),
            "episode_rows": rows,
            "ep_to_task": {ep_idx: task for ep_idx, task in zip(ids_list, tasks, strict=True)},
            "ep_to_task_index": {
                ep_idx: int(task_idx)
                for ep_idx, task_idx in zip(ids_list, task_indices, strict=True)
            },
            "ep_to_multi_texts": {
                ep_idx: list(texts)
                for ep_idx, texts in zip(ids_list, multi_texts, strict=True)
                if texts
            },
            "ep_to_length": {
                ep_idx: int(length)
                for ep_idx, length in zip(ids_list, episode_lengths, strict=True)
            },
            "_bad_episode_ids": _BoundedSet(_env_int("LAZY_BAD_EPISODE_CACHE_SIZE", 128)),
            "_bad_video_paths": _BoundedSet(_env_int("LAZY_BAD_VIDEO_CACHE_SIZE", 128)),
            "_bad_parquet_paths": _BoundedSet(_env_int("LAZY_BAD_PARQUET_CACHE_SIZE", 128)),
            "_transient_video_cooldowns": _BoundedCooldown(
                _env_int("LAZY_DECODE_TRANSIENT_VIDEO_COOLDOWN_CACHE_SIZE", 2048)
            ),
        }
        if record.get('runtime_extension') is not None:
            restore = getattr(runtime_class, 'restore_indexed_state', None)
            if not callable(restore):
                raise ValueError('Indexed source runtime extension has no registered restorer')
            state['runtime_extension'] = restore(_json_restore(record['runtime_extension']))
        self._route_states[route_index] = state
        self._route_states.move_to_end(route_index)
        while len(self._route_states) > self.state_cache_size:
            old_index, old_state = self._route_states.popitem(last=False)
            if old_index == route_index:
                raise RuntimeError("Indexed LeRobot route-state LRU attempted to evict the incoming route")
            _close_route_state(old_state)
        return state

    def _activate(self, route_index: int, *, config: Any, chunk_size: int):
        route_index = int(route_index)
        if route_index == self._active_route:
            from humaniom.data.action.hand_joints import validate_indexed_hand_joint_action
            validate_indexed_hand_joint_action(_json_restore(self._active_state['record'].get('hand_joint_action')),
                                              config,verify_source=False)
            _cached_strict_sample_errors(self._active_state["record"], config)
            _validate_cached_source_store(self._active_state['record'], config)
            validate_config = getattr(type(self._runtime), 'validate_indexed_config', None)
            if callable(validate_config):
                validate_config(_json_restore(self._active_state['record'].get('runtime_extension') or {}), config)
            self._runtime.chunk_size = int(chunk_size)
            self._runtime.config = config
            return self._runtime

        self._save_active_mutable_state()
        from humaniom.data.sources.lerobot.loaders.registry import resolve_lerobot_plugin, validate_source_root
        from humaniom.data.sources.lerobot.lazy.dataset import LazyLeRobotDataset

        factory = (resolve_lerobot_plugin(config).indexed_runtime_class
                   if getattr(config, 'plugin', None) or getattr(config, 'tag', None) else None)
        runtime_class = factory() if factory else LazyLeRobotDataset
        if self._runtime is None or type(self._runtime) is not runtime_class:
            self._runtime = self._new_runtime(runtime_class)
        state = self._load_route_state(route_index, runtime_class, config)
        record = state["record"]
        from humaniom.data.action.hand_joints import validate_indexed_hand_joint_action
        validate_indexed_hand_joint_action(_json_restore(record.get('hand_joint_action')),config)
        strict_sample_errors = _cached_strict_sample_errors(record, config)
        validate_config = getattr(runtime_class, 'validate_indexed_config', None)
        if callable(validate_config):
            validate_config(_json_restore(record.get('runtime_extension') or {}), config)
        runtime = self._runtime
        self._parquet_cache.set_route(route_index)
        runtime.repo_id = str(record["repo_id"])
        # The index record stores the fully resolved per-route repository root.
        # Config.root is often only the shared parent and would drop repo_id suffixes.
        runtime.root, matched_alias = _rewrite_runtime_root(record["root"], self._runtime_root_aliases)
        if state.get("validated_root") != runtime.root:
            validate_source_root(runtime.root)
            state["validated_root"] = runtime.root
        if record.get('source_store') is not None and 'source_store' not in state:
            from humaniom.data.sources.lerobot.store import LeRobotStore

            options = dict(record['source_store'])
            state['source_store'] = LeRobotStore(runtime.root, **options)
        runtime.source_store = state.get('source_store')
        from humaniom.data.sources.lerobot.lazy.runtime import _normalize_lazy_video_backend

        runtime._video_backend = _normalize_lazy_video_backend(
            record.get('video_backend') or get_project_env('LAZY_VIDEO_BACKEND', 'decord'))
        if matched_alias is not None and matched_alias not in self._runtime_root_alias_logs:
            self._runtime_root_alias_logs.add(matched_alias)
            print(
                "[indexed_lerobot][runtime_root_alias] "
                f"rank={_rank_context()} source={matched_alias[0]} target={matched_alias[1]}",
                flush=True,
            )
        from humaniom.data.vision.transforms import source_transforms

        runtime.image_transforms = source_transforms(self.image_transforms, getattr(config, "meta", None))
        runtime.chunk_size = int(chunk_size)
        runtime.split = record.get("split")
        runtime.weight = record.get("weight")
        runtime.strict_sample_errors = strict_sample_errors
        runtime._MAX_RETRIES = 0 if strict_sample_errors else type(runtime)._MAX_RETRIES
        runtime.segment_boundary_report = _json_restore(record.get("segment_boundary_report"))
        runtime.action_transform = state["action_transform"]
        runtime.state_transform = state['state_transform']
        runtime._source_store_contract = _json_restore(record.get('source_store_contract'))
        runtime.action_chunk_extra = int(record.get("action_chunk_extra", 0))
        if record.get("flip_aug", False):
            raise ValueError("Mirrored action indexes are unsupported")
        runtime.multi_text_training = bool(record.get("multi_text_training", False))
        runtime._fps = float(record["fps"])
        runtime._hand_joint_action = _json_restore(record.get('hand_joint_action'))
        runtime._chunks_size = int(record["chunks_size"])
        runtime._data_path_tpl = str(record["data_path_tpl"])
        runtime._video_path_tpl = str(record["video_path_tpl"])
        runtime._features = _json_restore(record.get("features") or {})
        runtime._tasks = {int(key): str(value) for key, value in _json_restore(record.get("tasks") or {}).items()}
        runtime._all_video_feature_keys = list(record.get("all_video_feature_keys") or [])
        runtime.select_video_keys = list(record.get("select_video_keys") or [])
        runtime.select_state_keys = list(record.get("select_state_keys") or [])
        runtime.select_action_keys = list(record.get("select_action_keys") or [])
        runtime.select_feature_keys = runtime.select_video_keys + runtime.select_state_keys + runtime.select_action_keys
        runtime.select_action_is_pad_keys = [f"{key}_is_pad" for key in runtime.select_action_keys]
        runtime._parquet_columns = list(record.get("parquet_columns") or [])
        runtime._episodes = state["episode_rows"]
        runtime.episodes = [int(value) for value in record["episode_ids"]]
        runtime._ep_to_multi_texts = state["ep_to_multi_texts"]
        runtime._ep_to_task = state["ep_to_task"]
        runtime._ep_to_task_index = state["ep_to_task_index"]
        runtime._ep_to_length = state["ep_to_length"]
        runtime._raw_ep_to_length = dict(state["ep_to_length"])
        runtime._episode_keep_steps_by_id = {}
        runtime._keep_steps_summary = None
        runtime._episode_ids = record["episode_ids"]
        runtime._episode_lengths = record["episode_lengths"]
        runtime._cumulative_lengths = record["cumulative_lengths"]
        runtime._base_num_frames = int(record["base_num_frames"])
        runtime._frame_map = []
        from humaniom.data.sources.lerobot.lazy.hf_proxy import _HfDatasetProxy, _LazyMeta

        runtime.meta = _LazyMeta(
            fps=runtime._fps,
            features=runtime._features,
            video_keys=runtime._all_video_feature_keys,
            episodes=runtime._episodes,
            tasks=runtime._tasks,
        )
        runtime._enable_normalization = False
        runtime.normalizer = None
        runtime.hf_dataset = _HfDatasetProxy(runtime)
        runtime._decord_height = record.get("decord_height")
        runtime._decord_width = record.get("decord_width")
        route_size = getattr(self, 'route_decode_sizes', {}).get(route_index)
        if route_size is not None and not (record.get("runtime_extension") or {}).get("image_geometry"):
            runtime._decord_height, runtime._decord_width = route_size
        runtime._all_arrays = self._parquet_cache
        runtime._source_tag = record.get("tag")
        runtime._dataset_tag = record.get("tag")
        runtime._source_yaml = record.get("source_yaml")
        runtime.config = config
        runtime.task_override = getattr(config, 'task_override', None)
        for name in getattr(runtime, '_indexed_extension_keys', ()):
            runtime.__dict__.pop(name, None)
        extension = state.get('runtime_extension', {})
        runtime.__dict__.update(extension)
        runtime._indexed_extension_keys = tuple(extension)
        for name in (
            "_bad_episode_ids",
            "_bad_video_paths",
            "_bad_parquet_paths",
            "_transient_video_cooldowns",
        ):
            if name in state:
                setattr(runtime, name, state[name])
        self._active_route = route_index
        self._active_state = state
        return runtime

    def base_num_frames(self, route_index: int) -> int:
        return int(self.cache.route_summary(route_index)["base_num_frames"])

    def hf_column(self, route_index: int, indices: list[int], key: str) -> list[Any]:
        summary = self.cache.route_summary(route_index)
        if summary["backend"] != "lazy_lerobot":
            raise TypeError("Expected a lazy LeRobot route")
        arrays = getattr(self.cache, 'episode_arrays', None)
        if callable(arrays):
            ids, cumulative = arrays(route_index)
        else:
            record = self.cache.load_route_record(route_index)
            ids, cumulative = record['episode_ids'], record['cumulative_lengths']
        fps = float(summary['fps'])
        values: list[Any] = []
        for index in indices:
            if not 0 <= int(index) < int(cumulative[-1]):
                raise IndexError(index)
            pos = int(np.searchsorted(cumulative, int(index), side="right"))
            previous = 0 if pos == 0 else int(cumulative[pos - 1])
            frame_index = int(index) - previous
            if key == "episode_index":
                values.append(int(ids[pos]))
            elif key == "frame_index":
                values.append(frame_index)
            elif key == "timestamp":
                values.append(float(frame_index) / fps)
            else:
                raise KeyError(key)
        return values

    def get_episode_id(self, route_index: int, index: int) -> int:
        return int(self.hf_column(route_index, [int(index)], "episode_index")[0])

    def get_item(self, route_index: int, index: int, *, config: Any, chunk_size: int, include_video: bool) -> dict[str, Any]:
        runtime = self._activate(route_index, config=config, chunk_size=chunk_size)
        if include_video:
            return runtime[int(index)]
        saved_video_keys = list(runtime.select_video_keys)
        saved_state_keys = list(runtime.select_state_keys)
        saved_feature_keys = list(runtime.select_feature_keys)
        saved_pad_keys = list(runtime.select_action_is_pad_keys)
        state_input_keys = list(getattr(config, "state_input_keys", None) or [])
        try:
            runtime.select_video_keys = []
            runtime.select_state_keys = list(dict.fromkeys(saved_state_keys + state_input_keys))
            runtime.select_feature_keys = list(dict.fromkeys(runtime.select_state_keys + runtime.select_action_keys))
            runtime.select_action_is_pad_keys = [f"{key}_is_pad" for key in runtime.select_action_keys]
            return runtime[int(index)]
        finally:
            runtime.select_video_keys = saved_video_keys
            runtime.select_state_keys = saved_state_keys
            runtime.select_feature_keys = saved_feature_keys
            runtime.select_action_is_pad_keys = saved_pad_keys

    def get_action_only(self, route_index: int, index: int, *, config: Any, chunk_size: int, **kwargs):
        runtime = self._activate(route_index, config=config, chunk_size=chunk_size)
        return runtime.get_action_only(int(index), **kwargs)

    def query_videos(
        self,
        route_index: int,
        query_timestamps: dict[str, list[float]],
        episode_index: int,
        *,
        config: Any,
        chunk_size: int,
    ):
        runtime = self._activate(route_index, config=config, chunk_size=chunk_size)
        return runtime._query_videos(query_timestamps, int(episode_index))


class IndexedLeRobotRouteDataset(Dataset):
    def __init__(
        self,
        *,
        reader: IndexedLeRobotReader,
        route_index: int,
        config: Any,
        image_transforms: Any,
    ) -> None:
        super().__init__()
        self.reader = reader
        self.route_index = int(route_index)
        self.config = config
        self.allow_video_upsampling = (getattr(config, "meta", None) or {}).get("video_upsampling") == "nearest"
        summary = reader.cache.route_summary(route_index)
        self.strict_sample_errors = _cached_strict_sample_errors(summary, config)
        self.segment_boundary_report = _json_restore(summary.get("segment_boundary_report"))
        self.image_geometry = _json_restore(summary.get("image_geometry"))
        self.repo_id = str(summary["repo_id"] or getattr(config, "repo_id", ""))
        self._source_yaml = str(summary["source_yaml"])
        self._source_tag = getattr(config, "tag", None)
        self.select_video_keys = list(summary.get("select_video_keys") or [])
        self.select_state_keys = list(summary.get("select_state_keys") or [])
        self.select_action_keys = list(summary.get("select_action_keys") or [])
        self.select_feature_keys = self.select_video_keys + self.select_state_keys + self.select_action_keys
        self.select_action_is_pad_keys = [f"{key}_is_pad" for key in self.select_action_keys]
        self.chunk_size = int(getattr(config, "_indexed_chunk_size", 1) or 1)
        self.image_transforms = image_transforms
        transform_meta = dict(summary.get("action_transform_meta") or {})
        self.action_transform = (
            _ActionTransformDescriptor(transform_meta)
            if int(transform_meta.get("action_frame_offset", 0)) > 0
            or bool(transform_meta.get("resamples_to_target_fps", False))
            or bool(transform_meta.get("requires_state_sequence", False))
            or bool(transform_meta.get("required_state_keys"))
            else None
        )
        self.meta = SimpleNamespace(
            fps=float(summary["fps"]),
            features={},
            video_keys=list(self.select_video_keys),
        )
        self.hf_dataset = _IndexedHfDatasetProxy(reader, route_index)
        self._enable_normalization = False

    def __len__(self) -> int:
        return int(self.reader.cache.route_summary(self.route_index)["base_length"])

    def __getitem__(self, index: int):
        return self.reader.get_item(
            self.route_index,
            int(index),
            config=self.config,
            chunk_size=self.chunk_size,
            include_video=True,
        )

    def get_item_without_video(self, index: int, *, include_actions: bool = False):
        # Indexed route records always retain action columns.  Accept the
        # canonical MultiLeRobotDataset keyword so callers do not need to use
        # an exception-driven compatibility fallback.
        del include_actions
        return self.reader.get_item(
            self.route_index,
            int(index),
            config=self.config,
            chunk_size=self.chunk_size,
            include_video=False,
        )

    def get_action_only(self, index: int, **kwargs):
        return self.reader.get_action_only(
            self.route_index,
            int(index),
            config=self.config,
            chunk_size=self.chunk_size,
            **kwargs,
        )

    def get_episode_id(self, index: int) -> int:
        return self.reader.get_episode_id(self.route_index, int(index))

    def _query_videos(self, query_timestamps: dict[str, list[float]], episode_index: int):
        return self.reader.query_videos(
            self.route_index,
            query_timestamps,
            int(episode_index),
            config=self.config,
            chunk_size=self.chunk_size,
        )


class IndexedMultiLeRobotDataset(MultiLeRobotDataset):
    is_indexed_lerobot = True

    def __init__(
        self,
        *,
        data_configs: list[Any],
        cache_path: str | Path,
        allowed_route_ids: list[str] | tuple[str, ...] | None,
        image_transforms: Any,
        chunk_size: int,
        disable_lang: bool,
        state_mode: Any = "MEAN_STD",
        action_dim: int,
        action_layout: str,
        route_state_cache_size: int = 64,
        defer_transient_decode_retry_to_parent: bool = False,
        add_joint_in_action: bool = True,
        target_action_fps: float | None = 30.0,
        video_backend: str | None = None,
        split: str | None = None,
        target_image_size: Any = None,
        **_: Any,
    ) -> None:
        Dataset.__init__(self)
        self.data_configs = data_configs
        self.chunk_size = int(chunk_size)
        self.disabled_features = set()
        self.cache = LeRobotRouteIndex(cache_path)
        self.disable_lang = bool(disable_lang)
        self.add_joint_in_action = bool(add_joint_in_action)
        self.target_action_fps = target_action_fps
        self.state_mode = state_mode or "MEAN_STD"
        self._repo_id_to_robot_name: dict[str, str] = {}
        self.stats_by_robot: dict[str, dict] = {}
        self.normalizer_by_robot: dict[str, Any] = {}
        self.qrange_global: tuple[np.ndarray, np.ndarray] | None = None
        self.qrange_by_robot: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.gripper_invert_by_robot: dict[str, bool] = {}
        self.gripper_indices_by_robot: dict[str, list[int]] = {}
        self.action_layout = get_action_layout(action_layout)
        self.action_dim = int(action_dim)
        if self.action_dim < int(self.action_layout.dim):
            raise ValueError(
                f"action_dim must be >= action_layout dim; got action_dim={self.action_dim}, "
                f"layout={self.action_layout.name}, layout_dim={int(self.action_layout.dim)}"
            )
        self._warned_action_dim_repo_ids: set[str] = set()
        self.stats_global = {
            "action": {
                "mean": np.zeros((self.action_dim,), dtype=np.float32),
                "std": np.ones((self.action_dim,), dtype=np.float32),
                "max": np.ones((self.action_dim,), dtype=np.float32),
                "min": np.zeros((self.action_dim,), dtype=np.float32),
            }
        }
        self.image_transforms = image_transforms
        self.reader = IndexedLeRobotReader(
            self.cache,
            image_transforms=image_transforms,
            state_cache_size=route_state_cache_size,
            defer_transient_decode_retry_to_parent=defer_transient_decode_retry_to_parent,
        )
        allowed = set(str(route_id) for route_id in (allowed_route_ids or self.cache.route_ids))
        self._datasets: list[Dataset] = []
        self._loaded_data_configs: list[Any] = []
        self.route_offsets: dict[str, int] = {}
        self.route_lengths: dict[str, int] = {}
        cumulative = 0
        seen: set[str] = set()
        for config in data_configs:
            source_yaml = os.path.abspath(str(getattr(config, "_source_yaml", "") or ""))
            ordinal = int(getattr(config, "_indexed_config_ordinal", -1))
            route_id = _route_key("lerobot", source_yaml, ordinal)
            if route_id not in allowed:
                continue
            require_indexed_source_support(config)
            route_index = self.cache.route_index(route_id)
            summary = self.cache.route_summary(route_index)
            compact_config = SimpleNamespace(
                **{
                    key: copy.deepcopy(value)
                    for key, value in vars(config).items()
                    if key != "episodes"
                }
            )
            compact_config.episodes = None
            setattr(compact_config, "_indexed_chunk_size", int(chunk_size))
            setattr(compact_config, "_indexed_action_fps", 30.0 if target_action_fps is None else target_action_fps)
            setattr(compact_config, "_indexed_action_layout", self.action_layout.name)
            if summary["backend"] == "lazy_lerobot":
                dataset = IndexedLeRobotRouteDataset(
                    reader=self.reader,
                    route_index=route_index,
                    config=compact_config,
                    image_transforms=image_transforms,
                )
            else:
                raise RuntimeError(f"Unsupported indexed LeRobot backend: {summary['backend']}")
            actual_length = int(len(dataset))
            expected_length = int(summary["base_length"])
            if actual_length != expected_length:
                raise RuntimeError(
                    f"Indexed LeRobot route length mismatch: route={route_id} cached={expected_length} actual={actual_length}"
                )
            self.route_offsets[route_id] = cumulative
            self.route_lengths[route_id] = actual_length
            cumulative += actual_length
            self._datasets.append(dataset)
            self._loaded_data_configs.append(compact_config)
            seen.add(route_id)

        missing = sorted(allowed - seen)
        if missing:
            preview = missing[:20]
            raise RuntimeError(
                "Indexed LeRobot strict route coverage failed; no dynamic fallback is allowed. "
                f"missing={len(missing)} preview={preview}"
            )
        self.cumulative_sizes: list[int] = []
        total = 0
        for dataset in self._datasets:
            total += int(len(dataset))
            self.cumulative_sizes.append(total)
        self.repo_ids = [str(getattr(dataset, "repo_id", "")) for dataset in self._datasets]
        self._select_video_keys = {
            str(getattr(ds, "repo_id", "")).replace("/", "."): list(getattr(ds, "select_video_keys", None) or [])
            for ds in self._datasets
        }
        self._select_state_keys = {
            str(getattr(ds, "repo_id", "")).replace("/", "."): list(getattr(ds, "select_state_keys", None) or [])
            for ds in self._datasets
        }
        self._select_action_keys = {
            str(getattr(ds, "repo_id", "")).replace("/", "."): list(
                dict.fromkeys(list(getattr(ds, "select_action_keys", None) or []) + ["action"])
            )
            for ds in self._datasets
        }
        self._init_robot_name_map()
        self.set_normalization(state_mode=self.state_mode)
        print(
            "[indexed_lerobot][runtime] "
            f"action=init routes={len(self._datasets)} samples={len(self)} "
            f"lazy_routes={sum(isinstance(ds, IndexedLeRobotRouteDataset) for ds in self._datasets)} "
            f"cache={self.cache.path}",
            flush=True,
        )

    @staticmethod
    def _unwrap_leaf_dataset(dataset):
        return _unwrap_dataset(dataset)

    def __len__(self) -> int:
        return int(self.cumulative_sizes[-1]) if self.cumulative_sizes else 0

    def _locate(self, index: int) -> tuple[int, int]:
        dataset_index = bisect.bisect_right(self.cumulative_sizes, int(index))
        previous = 0 if dataset_index == 0 else int(self.cumulative_sizes[dataset_index - 1])
        return dataset_index, int(index) - previous

    @staticmethod
    def _to_int(value: Any) -> int | None:
        try:
            if value is None:
                return None
            if hasattr(value, "item"):
                value = value.item()
            return int(value)
        except Exception:
            return None

    def _attach_metadata(self, item: dict[str, Any], dataset_index: int, local_index: int) -> dict[str, Any]:
        dataset = self._datasets[dataset_index]
        config = self._loaded_data_configs[dataset_index]
        base_index = self._to_int(item.pop("_dataset_index", None))
        if base_index is None:
            base_index = int(local_index)
        item["base_index"] = int(base_index)
        if item.get("episode_index") is None and hasattr(dataset, "get_episode_id"):
            item["episode_index"] = int(dataset.get_episode_id(base_index))
        if self.disable_lang:
            item["task"] = ""
        repo_id = self._norm_repo_id(getattr(dataset, "repo_id", None))
        item["repo_id"] = repo_id
        item["robot_name"] = self._repo_id_to_robot_name.get(repo_id) if repo_id else None
        item['robot_name'] = getattr(dataset, 'robot_name', None) or item['robot_name']
        item['_norm_source_yaml'] = getattr(config, '_source_yaml', None)
        item["dataset_mlp_name"] = getattr(config, "dataset_mlp_name", None)
        return item

    def _finalize_item(self, item: dict[str, Any], dataset_index: int, local_index: int) -> dict[str, Any]:
        dataset = self._datasets[dataset_index]
        repo_id = getattr(dataset, "repo_id", None)
        item = self._ensure_action_dim(item, repo_id=repo_id)
        item = self._attach_metadata(item, dataset_index, local_index)
        leaf = self._unwrap_leaf_dataset(dataset)
        if not getattr(leaf, "_enable_normalization", False):
            item = self.post_process(item, repo_id=repo_id)
        return item

    def __getitem__(self, index: int):
        dataset_index, local_index = self._locate(int(index))
        item = self._datasets[dataset_index][local_index]
        return self._finalize_item(item, dataset_index, local_index)

    def get_item_without_video(self, index: int, *, include_actions: bool = False):
        dataset_index, local_index = self._locate(int(index))
        dataset = self._datasets[dataset_index]
        if hasattr(dataset, "get_item_without_video"):
            try:
                item = dataset.get_item_without_video(
                    local_index,
                    include_actions=bool(include_actions),
                )
            except TypeError as exc:
                if "include_actions" not in str(exc):
                    raise
                item = dataset.get_item_without_video(local_index)
        else:
            saved_video_keys = list(getattr(dataset, "select_video_keys", None) or [])
            try:
                dataset.select_video_keys = []
                item = dataset[local_index]
            finally:
                dataset.select_video_keys = saved_video_keys
        return self._finalize_item(item, dataset_index, local_index)

    def get_action_only(self, index: int, *, chunk_size: int | None = None):
        dataset_index, local_index = self._locate(int(index))
        dataset = self._datasets[dataset_index]
        if not hasattr(dataset, "get_action_only"):
            return None
        repo_id = getattr(dataset, "repo_id", None)
        if chunk_size is None:
            action = dataset.get_action_only(local_index)
        else:
            keys = list(getattr(dataset, "select_action_keys", None) or ["action"])
            delta_indices = {key: list(range(int(chunk_size))) for key in keys}
            action = dataset.get_action_only(local_index, delta_indices=delta_indices)
        if action is None:
            return None
        if isinstance(action, dict):
            return self._ensure_action_dim(dict(action), repo_id=repo_id)
        if isinstance(action, (tuple, list)) and len(action) >= 1:
            out = {"action": action[0]}
            if len(action) >= 2:
                out["action_is_pad"] = action[1]
                out["is_pad"] = action[1]
            if len(action) >= 3:
                out["action_dim_mask"] = action[2]
            return self._ensure_action_dim(out, repo_id=repo_id)
        return self._ensure_action_dim({"action": action}, repo_id=repo_id)

    def get_dataset_mlp_name_for_index(self, index: int) -> str | None:
        dataset_index, _ = self._locate(int(index))
        return getattr(self._loaded_data_configs[dataset_index], "dataset_mlp_name", None)

    def release_worker_state(self) -> None:
        if self.reader._runtime is not None:
            try:
                self.reader._runtime.release_worker_state()
            except Exception:
                pass
        self.reader._route_states.clear()
        self.reader._parquet_cache.clear()

    def close(self) -> None:
        self.reader.close()


__all__ = [
    "LeRobotRouteIndex",
    "IndexedMultiLeRobotDataset",
    "IndexedLeRobotRouteDataset",
    "build_or_load_lerobot_index",
]
