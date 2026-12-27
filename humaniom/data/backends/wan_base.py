from __future__ import annotations

import bisect
from collections.abc import Mapping
from contextlib import contextmanager
import fnmatch
from functools import lru_cache
import hashlib
import json
import os
import random
import threading
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import Dataset
from humaniom.utils.env import get_project_env

from humaniom.contracts.action import get_action_layout
from humaniom.data.config.runtime import VideoActionDataConfig, WanVideoDataConfig
from humaniom.data.sources.lerobot.multi_dataset import MultiLeRobotDataset
from humaniom.data.sources.lerobot.loaders.registry import resolve_lerobot_plugin
from humaniom.data.config.source import (
    LeRobotSourceConfig,
    ManifestSelectionConfig,
    SourceManifest,
)
from humaniom.data.vision.transforms import build_vla_image_transforms, camera_defaults
from humaniom.data.video_action.temporal_sampling import (
    fractional_frame_offset,
)


_TORCHCODEC_DECODER_CACHE_ENV = "LEROBOT_TORCHCODEC_DECODER_CACHE_SIZE"
_PROJECT_REPO_ROOT = Path(__file__).resolve().parents[3]
_WAN_LEROBOT_LEAF_LOCKS_GUARD = threading.Lock()
_WAN_LEROBOT_LEAF_LOCKS = weakref.WeakKeyDictionary()
_WAN_LEROBOT_LEAF_LOCKS_FALLBACK: dict[int, threading.RLock] = {}


def _wan_lerobot_leaf_access_lock(leaf: Any) -> threading.RLock:
    """Return the process-local lock protecting one mutable LeRobot leaf."""

    with _WAN_LEROBOT_LEAF_LOCKS_GUARD:
        try:
            lock = _WAN_LEROBOT_LEAF_LOCKS.get(leaf)
        except TypeError:
            # Some third-party wrappers do not support weak references. Their
            # count is bounded by the loaded source set, so an id-keyed fallback
            # is preferable to silently losing thread safety.
            return _WAN_LEROBOT_LEAF_LOCKS_FALLBACK.setdefault(
                id(leaf), threading.RLock()
            )
        if lock is None:
            lock = threading.RLock()
            _WAN_LEROBOT_LEAF_LOCKS[leaf] = lock
        return lock


def _apply_torchcodec_decoder_cache_size(value: int | None) -> None:
    """Project the typed decoder-cache setting into TorchCodec's env API."""

    if value is None:
        os.environ.pop(_TORCHCODEC_DECODER_CACHE_ENV, None)
        return
    os.environ[_TORCHCODEC_DECODER_CACHE_ENV] = str(int(value))


def _profile_enabled_from_env() -> bool:
    return str(get_project_env("ENABLE_PROFILE", "False")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _resolve_config_relpath_local(path: str, *, base_dir: str | None = None) -> str:
    p = os.path.expanduser(str(path))
    if os.path.isabs(p):
        return os.path.abspath(p)
    if base_dir:
        candidate = os.path.abspath(os.path.join(base_dir, p))
        if os.path.exists(candidate):
            return candidate
    return os.path.abspath(p)


def _load_video_size_lookup_file(
    size_map_path: str,
    *,
    _seen: set[str] | None = None,
) -> dict[str, tuple[int, int]]:
    abs_path = _resolve_config_relpath_local(str(size_map_path))
    seen = set() if _seen is None else _seen
    if abs_path in seen:
        raise ValueError(f"VIDEO_SIZE_MAP_INCLUDE_CYCLE: path={abs_path}")
    seen.add(abs_path)

    with open(abs_path, "r", encoding="utf-8") as file_obj:
        raw = yaml.safe_load(file_obj) or {}
    if not isinstance(raw, dict):
        return {}

    includes = raw.pop("include", raw.pop("includes", None))
    if includes is None:
        includes = []
    elif isinstance(includes, str):
        includes = [includes]
    if not isinstance(includes, list) or not all(
        isinstance(item, str) for item in includes
    ):
        raise ValueError(f"VIDEO_SIZE_MAP_INVALID_INCLUDE: path={abs_path}")

    base_dir = os.path.dirname(abs_path)
    lookup: dict[str, tuple[int, int]] = {}
    for include in includes:
        include_path = _resolve_config_relpath_local(
            include,
            base_dir=base_dir,
        )
        lookup.update(_load_video_size_lookup_file(include_path, _seen=seen))

    mapping = raw.get("datasets", raw)
    if not isinstance(mapping, dict):
        return lookup
    for key, value in mapping.items():
        if not isinstance(value, dict):
            continue
        h = value.get("height", value.get("h", None))
        w = value.get("width", value.get("w", None))
        if h is None or w is None:
            continue
        try:
            height = int(h)
            width = int(w)
        except Exception:
            continue
        if height <= 0 or width <= 0:
            continue
        source_abs = _resolve_config_relpath_local(
            str(key),
            base_dir=base_dir,
        )
        lookup[source_abs] = (height, width)
    return lookup


def _video_size_map_dependency_paths(
    size_map_path: str,
    *,
    _seen: set[str] | None = None,
) -> tuple[str, ...]:
    abs_path = _resolve_config_relpath_local(str(size_map_path))
    seen = set() if _seen is None else _seen
    if abs_path in seen:
        raise ValueError(f"VIDEO_SIZE_MAP_INCLUDE_CYCLE: path={abs_path}")
    seen.add(abs_path)

    with open(abs_path, "r", encoding="utf-8") as file_obj:
        raw = yaml.safe_load(file_obj) or {}
    if not isinstance(raw, dict):
        return (abs_path,)
    includes = raw.get("include", raw.get("includes", None))
    if includes is None:
        includes = []
    elif isinstance(includes, str):
        includes = [includes]
    if not isinstance(includes, list) or not all(
        isinstance(item, str) for item in includes
    ):
        raise ValueError(f"VIDEO_SIZE_MAP_INVALID_INCLUDE: path={abs_path}")

    base_dir = os.path.dirname(abs_path)
    dependencies: list[str] = []
    for include in includes:
        include_path = _resolve_config_relpath_local(
            include,
            base_dir=base_dir,
        )
        dependencies.extend(_video_size_map_dependency_paths(include_path, _seen=seen))
    dependencies.append(abs_path)
    return tuple(dict.fromkeys(dependencies))


def _load_decode_target_size_lookup(
    size_map_path: str | None,
    *,
    default_size: tuple[int, int] | None = None,
) -> dict[str, tuple[int, int]] | tuple[int, int] | None:
    if not size_map_path:
        return default_size

    try:
        lookup = _load_video_size_lookup_file(str(size_map_path))
    except Exception:
        return default_size

    if default_size is not None:
        lookup["__default__"] = tuple(int(v) for v in default_size)
    return lookup or default_size


class _EmptyDataset(Dataset):
    def __len__(self):
        return 0

    def __getitem__(self, idx):
        raise IndexError("Empty dataset.")


class _AnchorStrideDataset(Dataset):
    """Use every N-th sample from the wrapped dataset."""

    def __init__(self, dataset: Dataset, stride: int):
        self.dataset = dataset
        self.stride = int(stride)
        if self.stride <= 0:
            raise ValueError(f"stride must be positive, got {self.stride}")

    def _map_index(self, idx: int) -> int:
        if idx < 0:
            raise IndexError("Negative indices are not supported.")
        mapped = int(idx) * self.stride
        if mapped >= len(self.dataset):
            raise IndexError(f"Index {idx} out of bounds.")
        return mapped

    def __len__(self):
        base_len = int(len(self.dataset))
        return (base_len + self.stride - 1) // self.stride

    def __getitem__(self, idx):
        return self.dataset[self._map_index(idx)]

    def get_item_without_video(
        self, idx: int, *, include_actions: bool = False
    ):
        mapped = self._map_index(idx)
        if hasattr(self.dataset, "get_item_without_video"):
            try:
                return self.dataset.get_item_without_video(
                    mapped,
                    include_actions=bool(include_actions),
                )
            except TypeError as exc:
                if "include_actions" not in str(exc):
                    raise
                return self.dataset.get_item_without_video(mapped)
        return self.dataset[mapped]

    def get_action_only(self, idx: int, **kwargs):
        mapped = self._map_index(idx)
        if not hasattr(self.dataset, "get_action_only"):
            raise AttributeError("Base dataset has no get_action_only")
        return self.dataset.get_action_only(mapped, **kwargs)

    def get_action_only_with_meta(self, idx: int, **kwargs):
        mapped = self._map_index(idx)
        if not hasattr(self.dataset, "get_action_only_with_meta"):
            raise AttributeError("Base dataset has no get_action_only_with_meta")
        return self.dataset.get_action_only_with_meta(mapped, **kwargs)

    def get_repo_id_for_index(self, idx: int):
        mapped = self._map_index(idx)
        if not hasattr(self.dataset, "get_repo_id_for_index"):
            raise AttributeError("Base dataset has no get_repo_id_for_index")
        return self.dataset.get_repo_id_for_index(mapped)

    def sample_index_same_source(self, idx: int) -> int:
        idx = int(idx)
        mapped = self._map_index(idx)
        if hasattr(self.dataset, "cumulative_sizes") and hasattr(
            self.dataset, "_datasets"
        ):
            dataset_idx = bisect.bisect_right(self.dataset.cumulative_sizes, mapped)
            source_start = (
                0
                if dataset_idx == 0
                else int(self.dataset.cumulative_sizes[dataset_idx - 1])
            )
            source_end = int(self.dataset.cumulative_sizes[dataset_idx])
            first = (source_start + self.stride - 1) // self.stride
            last = (source_end - 1) // self.stride
            count = last - first + 1
            if count <= 1:
                return int(first)
            local = int(torch.randint(0, count - 1, (1,)).item())
            current_local = idx - first
            if local >= current_local:
                local += 1
            return int(first + local)

        direct_sampler = getattr(self.dataset, "sample_index_same_source", None)
        if not callable(direct_sampler):
            return idx
        candidate = int(direct_sampler(mapped)) // self.stride
        if candidate < 0 or candidate >= len(self):
            return idx
        return candidate

    def get_robot_name_for_index(self, idx: int):
        mapped = self._map_index(idx)
        if not hasattr(self.dataset, "get_robot_name_for_index"):
            raise AttributeError("Base dataset has no get_robot_name_for_index")
        return self.dataset.get_robot_name_for_index(mapped)

    def __getattr__(self, name):
        return getattr(self.dataset, name)


def _load_and_merge_lerobot_splits(split_json_paths: list[str]) -> dict:
    merged: dict = {"lerobot": {}}
    for split_json_path in split_json_paths:
        with open(split_json_path, "r", encoding="utf-8") as file_obj:
            split_info = json.load(file_obj)

        if "lerobot" not in split_info:
            if not isinstance(split_info, dict):
                raise ValueError(
                    f"Invalid split_json (expected dict): {split_json_path}"
                )

            # Support clean.py outputs directly:
            # 1. flat format: {repo_id: [ep_ids]}
            # 2. with-status: {repo_id: {"ok": [...], "soft_fail": [...]}}
            clean_style_lerobot: dict[str, dict[str, list[int]]] = {}
            for repo_id, value in split_info.items():
                episode_ids: list[int] | None = None
                if isinstance(value, list):
                    episode_ids = [int(ep_id) for ep_id in value]
                elif isinstance(value, dict):
                    if "train_episode_ids" in value or "val_episode_ids" in value:
                        episode_ids = [
                            int(ep_id)
                            for ep_id in list(value.get("train_episode_ids", []) or [])
                            + list(value.get("val_episode_ids", []) or [])
                        ]
                    else:
                        merged_clean_ids: list[int] = []
                        for key in ("ok", "soft_fail"):
                            merged_clean_ids.extend(list(value.get(key, []) or []))
                        if any(
                            key in value for key in ("ok", "soft_fail", "hard_fail")
                        ):
                            episode_ids = [int(ep_id) for ep_id in merged_clean_ids]
                if episode_ids is None:
                    raise ValueError(
                        f"Invalid split_json: missing key 'lerobot' and unsupported repo payload for "
                        f"repo_id={repo_id}: {split_json_path}"
                    )
                clean_style_lerobot[str(repo_id)] = {
                    "train_episode_ids": sorted(set(episode_ids)),
                    "val_episode_ids": [],
                }
            split_info = {"lerobot": clean_style_lerobot}

        for repo_id, info in split_info["lerobot"].items():
            if repo_id in merged["lerobot"] and merged["lerobot"][repo_id] != info:
                raise ValueError(
                    f"Conflicting split definitions for repo_id={repo_id} between split json files; "
                    "please ensure repo_ids are disjoint or identical."
                )
            merged["lerobot"][repo_id] = info

        if "val_root" in split_info and split_info["val_root"]:
            merged["val_root"] = split_info["val_root"]
    return merged


class MissingLeRobotSplitRepoError(ValueError):
    """Raised when a source repo has no entry in its selected split."""


def _resolve_lerobot_split_repo_id(cfg, split_repos: Mapping[str, Any]) -> str:
    """Bind splits by explicit identity, including a source's declared alias."""
    repo_id = str(cfg.repo_id)
    split_id = (cfg.meta or {}).get("split_repo_id", repo_id)
    if isinstance(split_id, str) and split_id.strip() and split_id in split_repos:
        return split_id
    raise MissingLeRobotSplitRepoError(
        f"repo_id={repo_id} split_repo_id={split_id!r} not found in source-scoped split; "
        f"source_yaml={getattr(cfg, '_source_yaml', None)} available_prefix={list(split_repos)[:8]}"
    )


def _apply_lerobot_split_to_configs(
    data_configs: SourceManifest,
    split_info: dict,
    split: str,
    *,
    apply_tags: list[str] | None = None,
    missing_repo_policy: str = "error",
):
    if missing_repo_policy not in {"error", "skip"}:
        raise ValueError(
            "missing_repo_policy must be 'error' or 'skip', "
            f"got {missing_repo_policy!r}"
        )
    key = "train_episode_ids" if split == "train" else "val_episode_ids"
    apply_tag_set = set(apply_tags or [])
    val_root = split_info.get("val_root") if split == "eval" else None
    split_repos = split_info.get("lerobot", {}) or {}

    for cfg in data_configs.lerobot_datasets:
        if apply_tag_set and cfg.tag not in apply_tag_set:
            continue

        repo_id = cfg.repo_id
        try:
            split_repo_id = _resolve_lerobot_split_repo_id(
                cfg,
                split_repos,
            )
        except MissingLeRobotSplitRepoError:
            if missing_repo_policy != "skip":
                raise
            cfg.selection.episodes = []
            print(
                "[lerobot_split] action=skip_missing_repo "
                f"repo_id={repo_id} source_yaml="
                f"{getattr(cfg, '_source_yaml', None)}",
                flush=True,
            )
            continue

        episode_ids = split_repos[split_repo_id].get(key, None)
        if episode_ids is None:
            raise ValueError(
                f"Missing {key} for repo_id={repo_id} "
                f"split_repo_id={split_repo_id} in merged split_jsons"
            )

        selected_episode_ids = set(map(int, episode_ids))
        resolver = resolve_lerobot_plugin(cfg).resolve_local_episode_ids
        if resolver is not None:
            resolved_episode_ids = resolver(
                cfg,
                _PROJECT_REPO_ROOT,
                selected_episode_ids,
            )
            if resolved_episode_ids is not None:
                selected_episode_ids = {int(value) for value in resolved_episode_ids}
        cfg.selection.episodes = sorted(selected_episode_ids)
        if val_root:
            cfg.root = val_root


class WanDatasetBase(Dataset):
    """Shared Wan dataset assembly utilities."""

    def __init__(
        self,
        args: WanVideoDataConfig,
        split: str | None = None,
        *,
        action_layout_name: str = "extended_hand_162",
        action_dim: int = 162,
        add_joint_in_action: bool = True,
        target_action_fps: float | None = None,
    ):
        super().__init__()
        self.args = args

        data_configs = self._load_data_configs(args)
        self.data_configs = data_configs
        lerobot_index_path = str(args._lerobot_index_path or "").strip()
        split_json_paths = (
            []
            if lerobot_index_path
            else self._collect_split_json_paths(args, data_configs)
        )

        split_apply_tags: list[str] = []
        if not lerobot_index_path:
            split_apply_tags.extend(args.split_apply_tags)
            split_apply_tags.extend(data_configs.selection.split_apply_tags)
        split_apply_tags = list(
            dict.fromkeys([str(tag) for tag in split_apply_tags if tag])
        )

        if split_json_paths:
            if split is None:
                raise ValueError(
                    "split_json is set but split is None. Use split='train' or split='eval'."
                )
            split_info = _load_and_merge_lerobot_splits(split_json_paths)
            if len(data_configs.lerobot_datasets) > 0:
                _apply_lerobot_split_to_configs(
                    data_configs=data_configs,
                    split_info=split_info,
                    split=split,
                    apply_tags=split_apply_tags,
                )

        eval_lerobot_tags: list[str] = []
        eval_lerobot_tags.extend(args.eval_lerobot_tags)
        eval_lerobot_tags.extend(data_configs.selection.eval_lerobot_tags)
        eval_lerobot_tags = list(
            dict.fromkeys([str(tag) for tag in eval_lerobot_tags if tag])
        )

        if split == "eval" and eval_lerobot_tags:
            eval_tag_set = set(eval_lerobot_tags)
            data_configs.lerobot_datasets = [
                cfg for cfg in data_configs.lerobot_datasets if cfg.tag in eval_tag_set
            ]

        if split is not None and data_configs.lerobot_datasets:
            data_configs.lerobot_datasets = [
                cfg
                for cfg in data_configs.lerobot_datasets
                if not (
                    cfg.selection.episodes is not None
                    and len(cfg.selection.episodes) == 0
                )
            ]

        self._apply_lerobot_overrides(data_configs)
        self._apply_lerobot_policies(data_configs, split=split)

        img_tf = None
        if split is None or str(split).lower().strip() == "train":
            img_tf = build_vla_image_transforms(args.vla_transform)

        _apply_torchcodec_decoder_cache_size(args.torchcodec_decoder_cache_size)

        target_image_size = None
        if args.lazy_data and not (
            isinstance(args, VideoActionDataConfig) and args.reasoner_image_config is not None
        ):
            default_decode_size = (int(args.video_height), int(args.video_width))
            target_image_size = _load_decode_target_size_lookup(
                args.dataset_video_size_map_path,
                default_size=default_decode_size,
            )

        if len(data_configs.lerobot_datasets) > 0:
            action_layout_spec = get_action_layout(action_layout_name)
            resolved_action_dim = int(action_dim or action_layout_spec.dim)
            if lerobot_index_path:
                from .indexed_lerobot import IndexedMultiLeRobotDataset

                self.lerobot_dataset = IndexedMultiLeRobotDataset(
                    data_configs=data_configs.lerobot_datasets,
                    cache_path=lerobot_index_path,
                    allowed_route_ids=list(args._lerobot_index_route_ids),
                    image_transforms=img_tf,
                    video_backend=args.video_backend,
                    state_mode=args.state_mode or "MEAN_STD",
                    chunk_size=args.chunk_size,
                    split=split,
                    disable_lang=args.disable_lang,
                    lazy=True,
                    target_image_size=target_image_size,
                    add_joint_in_action=bool(add_joint_in_action),
                    target_action_fps=target_action_fps,
                    action_dim=resolved_action_dim,
                    action_layout=action_layout_name,
                    route_state_cache_size=int(
                        args.lerobot_index_route_state_cache_size or 64
                    ),
                    defer_transient_decode_retry_to_parent=bool(
                        args._defer_transient_decode_retry_to_parent
                    ),
                )
                # Episode split lists can be very large across thousands of routes. The compiled
                # cache already owns that index, so retain only the compact runtime configs.
                data_configs.lerobot_datasets = list(
                    self.lerobot_dataset._loaded_data_configs
                )
                self.data_configs = data_configs
            else:
                self.lerobot_dataset = WanMultiLeRobotDataset(
                    data_configs=data_configs.lerobot_datasets,
                    image_transforms=img_tf,
                    video_backend=args.video_backend,
                    state_mode=args.state_mode or "MEAN_STD",
                    chunk_size=args.chunk_size,
                    split=split,
                    disable_lang=args.disable_lang,
                    lazy=args.lazy_data,
                    target_image_size=target_image_size,
                    add_joint_in_action=bool(add_joint_in_action),
                    target_action_fps=target_action_fps,
                    action_dim=resolved_action_dim,
                    action_layout=action_layout_name,
                )
        else:
            self.lerobot_dataset = _EmptyDataset()

        self._apply_clip_anchor_stride(split=split)

    @staticmethod
    def _normalize_split(split: str | None) -> str | None:
        if split is None:
            return None
        normalized = str(split).lower().strip()
        if normalized == "eval":
            return "val"
        return normalized

    @staticmethod
    def _to_int_meta(value) -> int | None:
        try:
            if value is None:
                return None
            if hasattr(value, "item"):
                value = value.item()
            return int(value)
        except Exception:
            return None

    @staticmethod
    def _resolve_rule_paths(values, *, base_dir: str | None = None) -> set[str]:
        if values is None:
            return set()
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list):
            return set()
        out: set[str] = set()
        for value in values:
            if not isinstance(value, str) or not value.strip():
                continue
            path = os.path.expanduser(value.strip())
            if base_dir and not os.path.isabs(path):
                out.add(os.path.abspath(os.path.join(base_dir, path)))
            out.add(os.path.abspath(path))
        return out

    @staticmethod
    def _stable_int(text: str) -> int:
        return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)

    @staticmethod
    def _match_text(value: str, pattern) -> bool:
        if pattern is None:
            return True
        patterns = pattern if isinstance(pattern, list) else [pattern]
        for rule in patterns:
            if not isinstance(rule, str) or not rule:
                continue
            if rule.startswith("re:"):
                import re

                if re.search(rule[3:], value):
                    return True
                continue
            if any(ch in rule for ch in ["*", "?", "["]):
                if fnmatch.fnmatch(value, rule):
                    return True
                continue
            if value == rule:
                return True
        return False

    @staticmethod
    def _matches_policy(
        cfg: LeRobotSourceConfig,
        match: dict,
        *,
        split: str | None,
        base_dir: str | None,
    ) -> bool:
        if not match:
            return True

        match_split = match.get("split", None)
        if match_split is not None:
            splits = match_split if isinstance(match_split, list) else [match_split]
            splits = [WanDatasetBase._normalize_split(value) for value in splits]
            if WanDatasetBase._normalize_split(split) not in splits:
                return False

        sources = WanDatasetBase._resolve_rule_paths(
            match.get("source", None), base_dir=base_dir
        )
        if sources:
            src = getattr(cfg, "_source_yaml", None)
            if not src or os.path.abspath(src) not in sources:
                return False

        tags_any = match.get("tags_any", None) or match.get("tags", None)
        if tags_any is not None:
            want = tags_any if isinstance(tags_any, list) else [tags_any]
            want = [str(value) for value in want if value is not None]
            have = set(
                [str(getattr(cfg, "tag", "") or "")]
                + list(getattr(cfg, "tags", None) or [])
            )
            have.discard("")
            if not any(tag in have for tag in want):
                return False

        tag = match.get("tag", None)
        if tag is not None:
            want = tag if isinstance(tag, list) else [tag]
            want = [str(value) for value in want if value is not None]
            if str(getattr(cfg, "tag", "") or "") not in want:
                return False

        config_ordinal = match.get("config_ordinal", None)
        if config_ordinal is not None:
            want = (
                config_ordinal if isinstance(config_ordinal, list) else [config_ordinal]
            )
            want = {int(value) for value in want}
            if int(getattr(cfg, "_indexed_config_ordinal", -1)) not in want:
                return False

        if not WanDatasetBase._match_text(
            str(getattr(cfg, "repo_id", "") or ""),
            match.get("repo_id", None),
        ):
            return False
        if not WanDatasetBase._match_text(
            str(getattr(cfg, "root", "") or ""),
            match.get("root", None),
        ):
            return False
        return True

    @staticmethod
    def _apply_lerobot_policies(
        data_configs: SourceManifest, *, split: str | None
    ) -> None:
        policies = list(data_configs.selection.lerobot_policies)
        if not policies:
            return
        split_norm = WanDatasetBase._normalize_split(split)
        repo_positions = None

        for rule in policies:
            if not isinstance(rule, dict):
                continue
            when = rule.get("when", None) or {}
            if not isinstance(when, dict):
                when = {}

            when_split = when.get("split", None)
            if when_split is not None:
                splits = when_split if isinstance(when_split, list) else [when_split]
                splits = [WanDatasetBase._normalize_split(value) for value in splits]
                if split_norm not in splits:
                    continue

            base_dir = rule.get("_base_dir", None)
            match = rule.get("match", None) or {}
            if not isinstance(match, dict):
                match = {}

            # Policies cannot rename repo_id. Use its exact-match index to
            # avoid scanning every source for each source-scoped camera rule.
            patterns = match.get('repo_id')
            patterns = patterns if isinstance(patterns, list) else [patterns]
            exact = all(isinstance(value, str) and value and not value.startswith('re:')
                and not any(character in value for character in '*?[') for value in patterns)
            ordinals = match.get('config_ordinal')
            if exact and ordinals is not None:
                try:
                    for value in ordinals if isinstance(ordinals, list) else [ordinals]:
                        int(value)
                except (TypeError, ValueError):
                    exact = False
            candidates = data_configs.lerobot_datasets
            if exact:
                if repo_positions is None:
                    repo_positions = {}
                    for position, cfg in enumerate(data_configs.lerobot_datasets):
                        repo_positions.setdefault(str(cfg.repo_id or ''), []).append(position)
                positions = sorted({position for value in patterns
                    for position in repo_positions.get(value, ())})
                candidates = [data_configs.lerobot_datasets[position] for position in positions]

            matched = [
                cfg
                for cfg in candidates
                if WanDatasetBase._matches_policy(
                    cfg, match, split=split_norm, base_dir=base_dir
                )
            ]

            set_fields = rule.get("set", None) or {}
            if isinstance(set_fields, dict) and set_fields:
                for cfg in matched:
                    for key, value in set_fields.items():
                        if key == "repo_id":
                            continue
                        WanDatasetBase._set_source_config_field(cfg, key, value)

            select_tasks = rule.get("select_tasks", None) or {}
            if not isinstance(select_tasks, dict) or not select_tasks:
                continue

            count = select_tasks.get("count", None)
            if count is None:
                count = select_tasks.get("max_tasks", None)
            if count is None:
                count = select_tasks.get("n", None)
            if count is None:
                continue
            count = int(count)
            if count <= 0:
                continue

            strategy = str(select_tasks.get("strategy", "random")).lower()
            seed = int(select_tasks.get("seed", 0))
            group_by = str(select_tasks.get("group_by", "none")).lower()

            def group_key(cfg: LeRobotSourceConfig) -> str:
                if group_by == "source":
                    return str(getattr(cfg, "_source_yaml", "") or "")
                if group_by == "tag":
                    return str(getattr(cfg, "tag", "") or "")
                if group_by == "none":
                    return "__all__"
                return str(getattr(cfg, group_by, "") or "")

            groups: dict[str, list[LeRobotSourceConfig]] = {}
            for cfg in matched:
                groups.setdefault(group_key(cfg), []).append(cfg)

            keep_ids: set[int] = set()
            for group_name, items in groups.items():
                if len(items) <= count:
                    keep_ids.update([id(item) for item in items])
                    continue
                if strategy == "first":
                    keep_ids.update([id(item) for item in items[:count]])
                    continue
                rng = random.Random(seed + WanDatasetBase._stable_int(group_name))
                chosen = rng.sample(items, k=count)
                keep_ids.update([id(item) for item in chosen])

            matched_ids = {id(item) for item in matched}
            data_configs.lerobot_datasets = [
                cfg
                for cfg in data_configs.lerobot_datasets
                if (id(cfg) not in matched_ids) or (id(cfg) in keep_ids)
            ]
            repo_positions = None

    @staticmethod
    def _apply_lerobot_overrides(data_configs: SourceManifest) -> None:
        overrides = data_configs.selection.lerobot_overrides
        scoped_overrides = list(
            getattr(data_configs, "_scoped_lerobot_overrides", None) or []
        )
        if not overrides:
            overrides = {}
        if not isinstance(overrides, dict):
            raise ValueError(
                "Invalid SourceManifest.lerobot_overrides (expected dict)."
            )

        for cfg in data_configs.lerobot_datasets:
            for key, value in overrides.items():
                if key == "repo_id":
                    continue
                WanDatasetBase._set_source_config_field(cfg, key, value)

        for rule in scoped_overrides:
            if not isinstance(rule, dict):
                continue
            match = rule.get("match", None) or {}
            if not isinstance(match, dict):
                continue
            set_fields = rule.get("set", None) or {}
            if not isinstance(set_fields, dict):
                continue
            base_dir = rule.get("_base_dir", None)
            for cfg in data_configs.lerobot_datasets:
                if not WanDatasetBase._matches_policy(
                    cfg, match, split=None, base_dir=base_dir
                ):
                    continue
                for key, value in set_fields.items():
                    if key == "repo_id":
                        continue
                    WanDatasetBase._set_source_config_field(cfg, key, value)

    @staticmethod
    def _set_source_config_field(
        config: LeRobotSourceConfig,
        key: str,
        value,
    ) -> None:
        if key.startswith("meta."):
            meta_key = key.removeprefix("meta.").strip()
            if not meta_key or "." in meta_key:
                raise ValueError(
                    f"Invalid LeRobot meta override field {key!r} "
                    f"for repo_id={config.repo_id!r}"
                )
            meta = dict(config.meta or {})
            meta[meta_key] = value
            config.meta = meta
            return
        if hasattr(config, key):
            setattr(config, key, value)
            return
        if hasattr(config.selection, key):
            setattr(config.selection, key, value)
            return
        raise ValueError(
            f"Unknown LeRobot source override field {key!r} "
            f"for repo_id={config.repo_id!r}"
        )

    @staticmethod
    def _collect_split_json_paths(
        args: WanVideoDataConfig,
        data_configs: SourceManifest | None = None,
    ) -> list[str]:
        runtime_paths: list[str] = []
        if args.split_json:
            runtime_paths.append(args.split_json)
        runtime_paths.extend(args.split_jsons)
        manifest_paths: list[str] = []
        if data_configs is not None:
            if data_configs.selection.split_json:
                manifest_paths.append(data_configs.selection.split_json)
            manifest_paths.extend(data_configs.selection.split_jsons)
        if runtime_paths and manifest_paths:
            raise ValueError(
                "SOURCE_SPLIT_CONFLICT: split is configured in both runtime "
                "data selection and source manifest"
            )
        split_json_paths = runtime_paths or manifest_paths
        split_json_paths = [
            os.path.abspath(os.path.expanduser(path))
            for path in split_json_paths
            if path
        ]
        return list(dict.fromkeys(split_json_paths))

    @staticmethod
    def _get_data_sources(args: WanVideoDataConfig) -> list[str]:
        sources: list[str] = []
        sources.extend(args.data_paths)
        if not sources and args.data_path:
            sources.append(args.data_path)
        sources = [
            str(source).strip() for source in sources if source and str(source).strip()
        ]
        if not sources:
            raise ValueError(
                "No dataset source provided. Set --data-path or --data-paths."
            )
        return sources

    @staticmethod
    def _load_data_configs(args: WanVideoDataConfig) -> SourceManifest:
        sources = WanDatasetBase._get_data_sources(args)
        merged = SourceManifest(
            lerobot_datasets=[],
            has_action=True,
            selection=ManifestSelectionConfig(),
        )
        setattr(merged, "_scoped_lerobot_overrides", [])
        seen_yaml: set[str] = set()

        def load_src(src: str, *, base_dir: str | None = None) -> None:
            src = str(src).strip()
            if not src:
                return
            if src.endswith(".yaml"):
                path_candidate = os.path.expanduser(src)
                if not os.path.isabs(path_candidate):
                    cand_cwd = os.path.abspath(path_candidate)
                    if base_dir:
                        cand_base = os.path.abspath(
                            os.path.join(base_dir, path_candidate)
                        )
                        path = (
                            cand_base
                            if os.path.exists(cand_base)
                            else cand_cwd
                            if os.path.exists(cand_cwd)
                            else cand_base
                        )
                    else:
                        path = cand_cwd
                else:
                    path = os.path.abspath(path_candidate)
                if path in seen_yaml:
                    return
                seen_yaml.add(path)

                cfg = SourceManifest.from_yaml(path)
                merged.has_action = bool(merged.has_action) and bool(cfg.has_action)
                merged.lerobot_datasets.extend(cfg.lerobot_datasets)
                cfg_overrides = cfg.selection.lerobot_overrides
                if cfg_overrides:
                    if cfg.lerobot_datasets:
                        scoped_rule = {
                            "match": {"source": path},
                            "set": dict(cfg_overrides),
                            "_base_dir": os.path.dirname(path),
                        }
                        getattr(merged, "_scoped_lerobot_overrides").append(scoped_rule)
                    else:
                        merged.selection.lerobot_overrides.update(cfg_overrides)
                if cfg.selection.split_json:
                    if (
                        merged.selection.split_json
                        and merged.selection.split_json != cfg.selection.split_json
                    ):
                        raise ValueError(
                            "SOURCE_SPLIT_CONFLICT: included manifests define "
                            "different selection.split_json values"
                        )
                    merged.selection.split_json = cfg.selection.split_json
                merged.selection.split_jsons.extend(cfg.selection.split_jsons)
                merged.selection.split_apply_tags.extend(cfg.selection.split_apply_tags)
                merged.selection.eval_lerobot_tags.extend(
                    cfg.selection.eval_lerobot_tags
                )
                for rule in cfg.selection.lerobot_policies:
                    if not isinstance(rule, dict):
                        continue
                    rule_copy = dict(rule)
                    if cfg.lerobot_datasets:
                        match = rule_copy.get("match", None) or {}
                        if not isinstance(match, dict):
                            match = {}
                        if "source" not in match:
                            match = dict(match)
                            match["source"] = path
                        rule_copy["match"] = match
                    rule_copy["_base_dir"] = os.path.dirname(path)
                    merged.selection.lerobot_policies.append(rule_copy)

                for child in cfg.selection.data_paths:
                    load_src(child, base_dir=os.path.dirname(path))
            else:
                merged.lerobot_datasets.append(LeRobotSourceConfig(repo_id=src))

        for src in sources:
            load_src(src, base_dir=None)

        runtime_policies = list(args._lerobot_runtime_policies)
        for rule in runtime_policies:
            if not isinstance(rule, dict):
                continue
            rule_copy = dict(rule)
            rule_copy.setdefault("_base_dir", os.getcwd())
            merged.selection.lerobot_policies.append(rule_copy)

        ordinal_counts: dict[tuple[str, str], int] = {}
        for config in merged.lerobot_datasets:
            source_yaml = str(getattr(config, "_source_yaml", None) or "")
            source_yaml = (
                os.path.abspath(os.path.expanduser(source_yaml))
                if source_yaml
                else ""
            )
            key = ("lerobot", source_yaml)
            ordinal = int(ordinal_counts.get(key, 0))
            ordinal_counts[key] = ordinal + 1
            setattr(config, "_indexed_config_ordinal", ordinal)

        route_filter = args._route_index_filter
        if route_filter:
            kind = str(route_filter.get("kind", "") or "").strip().lower()
            source_yaml = str(route_filter.get("source_yaml", "") or "")
            source_yaml = (
                os.path.abspath(os.path.expanduser(source_yaml)) if source_yaml else ""
            )
            config_ordinal = int(route_filter.get("config_ordinal", -1))

            def matches(config) -> bool:
                config_source = str(getattr(config, "_source_yaml", None) or "")
                config_source = (
                    os.path.abspath(os.path.expanduser(config_source))
                    if config_source
                    else ""
                )
                return (
                    config_source == source_yaml
                    and int(getattr(config, "_indexed_config_ordinal", -1))
                    == config_ordinal
                )

            if kind == "lerobot":
                merged.lerobot_datasets = [
                    config for config in merged.lerobot_datasets if matches(config)
                ]
            else:
                raise ValueError(
                    f"Unsupported indexed multi-source route kind: {kind!r}"
                )
        return merged

    def __len__(self):
        return len(self.lerobot_dataset)

    def _apply_clip_anchor_stride(self, *, split: str | None) -> None:
        stride = int(self.args.clip_anchor_stride or 1)
        split_norm = str(split).lower().strip() if split is not None else "train"
        if stride <= 1:
            return
        if split_norm not in {"train", ""}:
            return
        self.lerobot_dataset = _AnchorStrideDataset(self.lerobot_dataset, stride=stride)

class WanVideoClipMixin:
    def _init_camera_and_size_controls(self) -> None:
        args: WanVideoDataConfig = self.args
        self._camera_view_roles_by_source: dict[str, dict[str, set[str]]] = {}
        self._camera_view_roles_by_identity: dict[str, dict[str, set[str]]] = {}
        self._camera_source_identity_cache: dict[str, str | None] = {}
        self._camera_view_ids_unknown_by_key: dict[str, int] = {}
        self._camera_view_ids_unknown_next = int(args.unknown_view_id_start or 128)
        self._video_size_by_source: dict[str, tuple[int, int]] = {}
        self._source_yaml_aliases_cache: dict[str, list[str]] = {}
        self._default_video_size = tuple(getattr(self, "video_size", (224, 224)))

        camera_info_path = args.camera_info_path
        if camera_info_path:
            self._load_camera_info_mapping(str(camera_info_path))

        size_map_path = args.dataset_video_size_map_path
        if size_map_path:
            self._load_dataset_video_size_map(str(size_map_path))
        for source, size in args.source_video_sizes_by_yaml.items():
            self._video_size_by_source[os.path.abspath(source)] = tuple(int(v) for v in size)

    @staticmethod
    def _resolve_config_relpath(path: str, *, base_dir: str | None = None) -> str:
        p = os.path.expanduser(str(path))
        if os.path.isabs(p):
            return os.path.abspath(p)
        if base_dir:
            candidate = os.path.abspath(os.path.join(base_dir, p))
            if os.path.exists(candidate):
                return candidate
        return os.path.abspath(p)

    @staticmethod
    def _load_yaml_or_json(path: str):
        with open(path, "r", encoding="utf-8") as file_obj:
            if str(path).endswith(".json"):
                return json.load(file_obj)
            # Merged source manifests can be large. Match the safe C loader
            # used by SourceManifest and camera-info without Python parsing
            # in each worker's first camera/size lookup.
            return yaml.load(file_obj, Loader=yaml.CSafeLoader)

    def _load_camera_info_mapping(self, camera_info_path: str) -> None:
        abs_path = self._resolve_config_relpath(camera_info_path)
        stamp = os.stat(abs_path)
        raw = self._camera_info_content(abs_path, stamp.st_mtime_ns, stamp.st_size)
        self._strict_camera_roles = raw.get("strict", False)
        if type(self._strict_camera_roles) is not bool:
            raise ValueError("Camera mapping strict must be a boolean")
        datasets = raw.get("datasets", None)
        if not isinstance(datasets, list):
            if self._strict_camera_roles:
                raise ValueError("Camera mapping requires a datasets list")
            return

        info_dir = os.path.dirname(abs_path)
        for entry in datasets:
            if not isinstance(entry, dict):
                continue
            rel = str(entry.get("dataset", "")).strip()
            identity = str(entry.get("dataset_mlp_name", "")).strip()
            if not rel and not identity:
                continue
            third_keys = {
                str(key)
                for key in (entry.get("third_view_camera_keys", None) or [])
                if str(key)
            }
            first_keys = {
                str(key)
                for key in (entry.get("first_view_camera_keys", None) or [])
                if str(key)
            }
            if not third_keys and not first_keys:
                continue
            if third_keys & first_keys:
                raise ValueError(f"Overlapping camera roles: {rel or identity}")
            roles = {
                "third": third_keys,
                "first": first_keys,
            }
            if rel:
                source_abs = self._resolve_config_relpath(rel, base_dir=info_dir)
                self._camera_view_roles_by_source[source_abs] = roles
            if identity:
                table = self.__dict__.setdefault('_camera_view_roles_by_identity', {})
                if identity in table:
                    raise ValueError(f"Duplicate camera source identity: {identity}")
                table[identity] = roles

    @staticmethod
    @lru_cache(maxsize=8)
    def _camera_info_content(path: str, mtime_ns: int, size: int) -> dict:
        # The file stamp invalidates shared parsing across hundreds of sources.
        with open(path, encoding='utf-8') as stream:
            return yaml.load(stream, Loader=yaml.CSafeLoader) or {}

    def _load_dataset_video_size_map(self, size_map_path: str) -> None:
        self._video_size_by_source.update(_load_video_size_lookup_file(size_map_path))

    def _source_yaml_aliases(self, source_yaml: str | None) -> list[str]:
        if not source_yaml:
            return []
        source_abs = self._resolve_config_relpath(source_yaml)
        cached = self._source_yaml_aliases_cache.get(source_abs, None)
        if cached is not None:
            return list(cached)

        aliases: list[str] = []
        seen: set[str] = set()
        current = source_abs
        for _ in range(8):
            if current in seen:
                break
            seen.add(current)
            aliases.append(current)
            if not os.path.isfile(current):
                break
            try:
                raw = self._load_yaml_or_json(current) or {}
            except Exception:
                break
            include = raw.get("include", None) if isinstance(raw, dict) else None
            if not include or not isinstance(include, str):
                break
            current = self._resolve_config_relpath(
                include, base_dir=os.path.dirname(current)
            )

        self._source_yaml_aliases_cache[source_abs] = list(aliases)
        return aliases

    def _resolve_video_size_for_source(
        self, source_yaml: str | None
    ) -> tuple[int, int]:
        if not source_yaml:
            return tuple(self._default_video_size)
        for source_abs in self._source_yaml_aliases(source_yaml):
            if source_abs in self._video_size_by_source:
                return tuple(self._video_size_by_source[source_abs])
        return tuple(self._default_video_size)

    def _lookup_mapped_view_ids(
        self, keys: list[str], *, source_yaml: str | None = None
    ) -> list[int] | None:
        mapping_table = getattr(self, "_camera_view_roles_by_source", None) or {}
        identity_table = getattr(self, "_camera_view_roles_by_identity", None) or {}
        strict_roles = getattr(self, "_strict_camera_roles", False)
        if (not mapping_table and not identity_table) or not source_yaml:
            if strict_roles:
                raise ValueError(f"Camera mapping requires a declared source: {source_yaml}")
            return None
        source_abs = self._resolve_config_relpath(source_yaml)
        role_cfg = None
        for source_alias in self._source_yaml_aliases(source_yaml):
            role_cfg = mapping_table.get(source_alias, None)
            if role_cfg is None and identity_table:
                cache = self.__dict__.setdefault('_camera_source_identity_cache', {})
                if source_alias not in cache:
                    raw = self._load_yaml_or_json(source_alias)
                    sources = raw.get('lerobot_datasets', []) or []
                    identities = {s.get('dataset_mlp_name') for s in sources}
                    cache[source_alias] = next(iter(identities)) if len(identities) == 1 else None
                role_cfg = identity_table.get(cache[source_alias])
                strict_roles = strict_roles or role_cfg is not None
            if role_cfg is not None:
                break
        if role_cfg is None:
            if strict_roles:
                raise ValueError(f"Camera mapping missing for source: {source_abs}")
            return None

        if not hasattr(self, "_camera_view_ids_unknown_by_key"):
            self._camera_view_ids_unknown_by_key = {}
        if not hasattr(self, "_camera_view_ids_unknown_next"):
            self._camera_view_ids_unknown_next = 128
        third_start = int(self.args.third_view_id_start or 0)
        first_start = int(self.args.first_view_id_start or 64)
        if first_start <= third_start:
            first_start = third_start + 16
        third_keys = set(role_cfg.get("third", set()))
        first_keys = set(role_cfg.get("first", set()))
        third_patterns = [
            pattern
            for pattern in third_keys
            if any(token in pattern for token in ("*", "?", "["))
        ]
        first_patterns = [
            pattern
            for pattern in first_keys
            if any(token in pattern for token in ("*", "?", "["))
        ]
        sample_third_id_by_key: dict[str, int] = {}
        sample_first_id_by_key: dict[str, int] = {}
        next_third_id = int(third_start)
        next_first_id = int(first_start)

        used_ids: set[int] = set()
        out: list[int] = []
        for key in keys:
            is_third = key in third_keys or any(
                fnmatch.fnmatch(key, pattern) for pattern in third_patterns
            )
            is_first = key in first_keys or any(
                fnmatch.fnmatch(key, pattern) for pattern in first_patterns
            )
            if strict_roles and (is_first == is_third):
                raise ValueError(f"Camera needs exactly one explicit role: {source_abs}: {key}")
            if is_third:
                view_id = sample_third_id_by_key.get(key, None)
                if view_id is None:
                    view_id = int(next_third_id)
                    sample_third_id_by_key[key] = view_id
                    next_third_id += 1
            elif is_first:
                view_id = sample_first_id_by_key.get(key, None)
                if view_id is None:
                    view_id = int(next_first_id)
                    sample_first_id_by_key[key] = view_id
                    next_first_id += 1
            else:
                fallback_key = f"{source_abs}::{key}"
                view_id = self._camera_view_ids_unknown_by_key.get(fallback_key, None)
                if view_id is None:
                    view_id = int(self._camera_view_ids_unknown_next)
                    self._camera_view_ids_unknown_by_key[fallback_key] = view_id
                    self._camera_view_ids_unknown_next += 1
            while view_id in used_ids:
                view_id = int(self._camera_view_ids_unknown_next)
                self._camera_view_ids_unknown_next += 1
            used_ids.add(view_id)
            out.append(view_id)
        return out

    @staticmethod
    def _capture_rng_state() -> tuple[object, torch.Tensor, tuple]:
        return random.getstate(), torch.get_rng_state(), np.random.get_state()

    @staticmethod
    def _restore_rng_state(state: tuple[object, torch.Tensor, tuple]) -> None:
        py_state, torch_state, np_state = state
        random.setstate(py_state)
        torch.set_rng_state(torch_state)
        np.random.set_state(np_state)

    @staticmethod
    def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
        arr = np.asarray(image, dtype=np.uint8).copy()
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0

    def _frame_to_tensor(self, image_item) -> torch.Tensor:
        if isinstance(image_item, torch.Tensor):
            frame = image_item.float()
            if frame.max() > 1.0:
                frame = frame / 255.0
            return frame.clamp(0.0, 1.0)
        if isinstance(image_item, str):
            with Image.open(image_item) as img:
                return self._pil_to_tensor(img.convert("RGB"))
        if isinstance(image_item, Image.Image):
            return self._pil_to_tensor(image_item.convert("RGB"))
        raise TypeError(f"Unsupported image type: {type(image_item)}")

    def _get_lerobot_dataset_and_leaf(self, i: int):
        ds = self.lerobot_dataset
        resolved_i = int(i)
        while hasattr(ds, "dataset") and hasattr(ds, "_map_index"):
            resolved_i = int(ds._map_index(resolved_i))
            ds = ds.dataset
        if hasattr(ds, "cumulative_sizes") and hasattr(ds, "_datasets"):
            dataset_idx = bisect.bisect_right(ds.cumulative_sizes, resolved_i)
            base_ds = ds._datasets[dataset_idx]
        else:
            base_ds = ds

        leaf_ds = base_ds
        while hasattr(leaf_ds, "dataset"):
            leaf_ds = leaf_ds.dataset
        return base_ds, leaf_ds

    def _collect_video_keys(self, item: dict, i: int) -> list[str]:
        base_ds, leaf_ds = self._get_lerobot_dataset_and_leaf(i)
        # ``get_item_without_video`` temporarily clears the leaf's selected
        # video columns. Wait for that same-leaf transaction to restore them;
        # different leaves remain independently readable by prefetch threads.
        with _wan_lerobot_leaf_access_lock(leaf_ds):
            candidates = (
                list(getattr(base_ds, "select_video_keys", None) or []),
                list(getattr(leaf_ds, "select_video_keys", None) or []),
            )
        for candidate in candidates:
            if candidate:
                keys = [str(key) for key in candidate if key]
                if keys:
                    return keys

        keys = [
            str(key)
            for key in item.keys()
            if str(key).startswith("observation.images")
            or str(key).startswith("images.rgb.")
        ]
        if not keys:
            raise ValueError("LeRobot sample has no images.")
        return keys

    def _infer_view_ids(
        self, keys: list[str], *, source_yaml: str | None = None
    ) -> list[int]:
        mapped = self._lookup_mapped_view_ids(keys, source_yaml=source_yaml)
        if mapped is not None:
            return mapped

        key_to_other_id: dict[str, int] = {}
        # Reserved view ids:
        #   0 -> left/eef-like view
        #   1 -> right/wrist/eef-like view
        #   2 -> third-person/front/static-like view
        # Unknown camera keys must start from 3 to avoid accidental collisions,
        # otherwise two different cameras may be merged into one temporal block.
        next_other_id = 3
        out: list[int] = []
        for key in keys:
            view, _ = camera_defaults(str(key))
            if view is not None:
                out.append(view)
                continue
            if key not in key_to_other_id:
                key_to_other_id[key] = next_other_id
                next_other_id += 1
            out.append(key_to_other_id[key])

        # Guardrail: within one sample, each camera key should map to a unique view id.
        # If heuristic mapping collapses multiple physical cameras into one id
        # (e.g. two wrist cameras both mapped to 1), remap later duplicates to new ids.
        used_ids: set[int] = set()
        for idx, vid in enumerate(out):
            cur = int(vid)
            if cur not in used_ids:
                used_ids.add(cur)
                continue
            while next_other_id in used_ids:
                next_other_id += 1
            out[idx] = int(next_other_id)
            used_ids.add(int(next_other_id))
            next_other_id += 1
        return out

    def _get_source_video_fps(self, leaf_ds) -> float:
        fallback_fps = float(getattr(self, "target_action_fps", 30.0) or 30.0)
        meta = getattr(leaf_ds, "meta", None)
        if isinstance(meta, Mapping):
            meta_fps = meta.get("fps")
        else:
            meta_fps = getattr(meta, "fps", None)
        source_fps = meta_fps
        if source_fps is None:
            source_fps = getattr(leaf_ds, "fps", None)
        return float(source_fps or fallback_fps)

    @staticmethod
    def _to_float_meta(value) -> float | None:
        try:
            if value is None:
                return None
            if hasattr(value, "item"):
                value = value.item()
            return float(value)
        except Exception:
            return None

    def _get_hf_column_values(self, leaf_ds, indices: list[int], key: str) -> list:
        if not indices:
            return []
        try:
            values = leaf_ds.hf_dataset[indices][key]
            if torch.is_tensor(values):
                return values.tolist()
            if isinstance(values, np.ndarray):
                return values.tolist()
            return list(values)
        except Exception:
            out: list = []
            for index in indices:
                row = leaf_ds.hf_dataset[int(index)]
                out.append(row[key])
            return out

    def _get_episode_id_at_index(self, leaf_ds, index: int) -> int | None:
        if hasattr(leaf_ds, "get_episode_id"):
            try:
                return self._to_int_meta(leaf_ds.get_episode_id(int(index)))
            except Exception:
                return None
        try:
            episode_index = self._get_hf_column_values(
                leaf_ds, [int(index)], "episode_index"
            )[0]
            return self._to_int_meta(episode_index)
        except Exception:
            return None

    def _resolve_episode_indices(
        self,
        item: dict,
        leaf_ds,
        *,
        num_frames: int,
        stride: float,
    ) -> tuple[int, list[int], list[bool]]:
        cur_base_idx = self._to_int_meta(item.get("base_index", None))
        if cur_base_idx is None:
            raise ValueError(
                "LeRobot sample is missing base_index; cannot build future video clip."
            )

        cur_episode = self._to_int_meta(item.get("episode_index", None))
        if cur_episode is None:
            cur_episode = self._get_episode_id_at_index(leaf_ds, cur_base_idx)
        if cur_episode is None:
            raise ValueError(
                "LeRobot sample is missing episode_index; cannot build future video clip."
            )

        candidate_indices = [
            int(cur_base_idx + fractional_frame_offset(step, float(stride)))
            for step in range(int(num_frames))
        ]
        max_index = len(leaf_ds.hf_dataset)
        fetch_positions: list[int] = []
        fetch_indices: list[int] = []
        for pos, target_idx in enumerate(candidate_indices):
            if 0 <= int(target_idx) < int(max_index):
                fetch_positions.append(pos)
                fetch_indices.append(int(target_idx))
        fetched_episode_ids: dict[int, int | None] = {}
        if fetch_indices:
            values = self._get_hf_column_values(leaf_ds, fetch_indices, "episode_index")
            for pos, value in zip(fetch_positions, values, strict=False):
                fetched_episode_ids[pos] = self._to_int_meta(value)

        effective_indices: list[int] = []
        frame_is_pad: list[bool] = []
        last_valid_idx = int(cur_base_idx)
        for step, target_idx in enumerate(candidate_indices):
            effective_idx = last_valid_idx
            is_pad = step > 0
            future_episode = fetched_episode_ids.get(step, None)
            if future_episode == cur_episode:
                effective_idx = int(target_idx)
                last_valid_idx = effective_idx
                is_pad = False
            effective_indices.append(effective_idx)
            frame_is_pad.append(is_pad)
        return int(cur_episode), effective_indices, frame_is_pad

    def _apply_video_transforms(
        self,
        frames: torch.Tensor,
        *,
        effective_indices: list[int],
        key: str,
        leaf_ds,
        target_size: tuple[int, int],
    ) -> torch.Tensor:
        dst_h, dst_w = int(target_size[0]), int(target_size[1])
        geometry = getattr(leaf_ds, "image_geometry", None)
        if geometry is not None:
            from humaniom.data.vision.image_geometry import resize_and_pad_frames

            if list(target_size) != geometry["canvas_hw"]:
                raise ValueError("Source image canvas differs from the resolved shape bucket")
            record = next((camera for camera in geometry["cameras"] if camera["source_key"] == key), None)
            if record is None:
                raise ValueError("Source image camera is absent from its geometry contract")
            return resize_and_pad_frames(
                frames, source_hw=record["source_hw"], canvas_hw=geometry["canvas_hw"],
                scale_denominator=geometry["scale_denominator"], scale_numerator=geometry.get("scale_numerator", 1),
            )

        def _force_resize_4d(tensor_4d: torch.Tensor) -> torch.Tensor:
            if int(tensor_4d.shape[-2]) == dst_h and int(tensor_4d.shape[-1]) == dst_w:
                return tensor_4d
            return F.interpolate(
                tensor_4d,
                size=(dst_h, dst_w),
                mode="bilinear",
                align_corners=False,
            )

        def _force_resize_3d(tensor_3d: torch.Tensor) -> torch.Tensor:
            if int(tensor_3d.shape[-2]) == dst_h and int(tensor_3d.shape[-1]) == dst_w:
                return tensor_3d
            return F.interpolate(
                tensor_3d.unsqueeze(0),
                size=(dst_h, dst_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        if not torch.is_tensor(frames):
            frames = torch.stack(
                [self._frame_to_tensor(frame) for frame in frames], dim=0
            )

        image_transforms = getattr(leaf_ds, "image_transforms", None)
        if image_transforms is None:
            frames = frames.float()
            if frames.max() > 1.0:
                frames = frames / 255.0
            frames = frames.clamp(0.0, 1.0)
            frames = _force_resize_4d(frames)
            return frames

        transformed: list[torch.Tensor] = []
        cache: dict[int, torch.Tensor] = {}
        clip_transform_seed_state: tuple[object, torch.Tensor, tuple] | None = None
        clip_transform_post_state: tuple[object, torch.Tensor, tuple] | None = None
        try:
            for step, effective_idx in enumerate(effective_indices):
                # Tail padding repeats the final frame, so reuse its transformed result by index.
                if effective_idx in cache:
                    transformed.append(cache[effective_idx])
                    continue
                if clip_transform_seed_state is None:
                    clip_transform_seed_state = self._capture_rng_state()
                else:
                    self._restore_rng_state(clip_transform_seed_state)
                frame = image_transforms(frames[step], key=key)
                if clip_transform_post_state is None:
                    clip_transform_post_state = self._capture_rng_state()
                frame = self._frame_to_tensor(frame)
                frame = _force_resize_3d(frame)
                cache[effective_idx] = frame
                transformed.append(frame)
        finally:
            if clip_transform_post_state is not None:
                self._restore_rng_state(clip_transform_post_state)
        return torch.stack(transformed, dim=0)

    # -- data loading profiler (lightweight, per-worker accumulator) --
    _bvt_prof_interval: int = 50
    _bvt_prof_count: int = 0
    _bvt_prof_accum: dict[str, float] = {}

    @classmethod
    def _bvt_tick(cls, key: str, dt: float) -> None:
        if not _profile_enabled_from_env():
            return
        cls._bvt_prof_accum[key] = cls._bvt_prof_accum.get(key, 0.0) + dt

    @classmethod
    def _bvt_step(cls) -> None:
        if not _profile_enabled_from_env():
            return
        cls._bvt_prof_count += 1
        if cls._bvt_prof_count % cls._bvt_prof_interval == 0:
            n = cls._bvt_prof_interval
            worker_info = torch.utils.data.get_worker_info()
            wid = str(worker_info.id) if worker_info else "main"
            parts = []
            for k in ("meta", "decode_total", "transform", "assemble", "item_total"):
                v = cls._bvt_prof_accum.get(k, 0.0)
                parts.append(f"{k}={v / n * 1000:.1f}ms")
            # per-camera decode breakdown
            cam_keys = sorted(k for k in cls._bvt_prof_accum if k.startswith("cam:"))
            for k in cam_keys:
                v = cls._bvt_prof_accum[k]
                parts.append(f"{k}={v / n * 1000:.1f}ms")
            print(
                f"[w{wid}][BuildVideoProf] n={cls._bvt_prof_count} {' | '.join(parts)}",
                flush=True,
            )
            cls._bvt_prof_accum = {}


class WanMultiLeRobotDataset(MultiLeRobotDataset):
    """LeRobot dataset wrapper specialized for Wan training.

    Adds only a no-video sampling path so the standard ``__getitem__`` does
    not decode the current frame twice. Subset, normalization, and metadata
    behavior remains owned by ``MultiLeRobotDataset``.
    """

    @contextmanager
    def _disable_leaf_video_loading(self, dataset, *, include_actions: bool = False):
        leaf = self._unwrap_leaf_dataset(dataset)
        # Lazy LeRobot readers keep column selection and their parquet LRU on
        # the leaf instance. The no-video fast path mutates that selection, so
        # the entire mutation/read/restore transaction must be atomic per leaf.
        # A per-leaf lock preserves parallel decode across independent sources.
        with _wan_lerobot_leaf_access_lock(leaf):
            select_video_keys = list(getattr(leaf, "select_video_keys", None) or [])
            select_state_keys = list(getattr(leaf, "select_state_keys", None) or [])
            state_input_keys = list(
                getattr(getattr(leaf, "config", None), "state_input_keys", None) or []
            )
            select_action_keys = list(getattr(leaf, "select_action_keys", None) or [])
            select_feature_keys = list(getattr(leaf, "select_feature_keys", None) or [])
            select_action_is_pad_keys = list(
                getattr(leaf, "select_action_is_pad_keys", None) or []
            )
            parquet_columns = list(getattr(leaf, "_parquet_columns", None) or [])
            action_transform = getattr(leaf, "action_transform", None)
            try:
                leaf.select_video_keys = []
                merged_state_keys = list(
                    dict.fromkeys(select_state_keys + state_input_keys)
                )
                leaf.select_state_keys = merged_state_keys
                if include_actions:
                    leaf.select_action_keys = list(select_action_keys)
                    leaf.select_feature_keys = list(
                        dict.fromkeys(merged_state_keys + select_action_keys)
                    )
                    leaf.select_action_is_pad_keys = [
                        f"{key}_is_pad" for key in select_action_keys
                    ]
                else:
                    leaf.select_action_keys = []
                    leaf.select_feature_keys = list(merged_state_keys)
                    leaf.select_action_is_pad_keys = []
                if hasattr(leaf, "_parquet_columns"):
                    # Action transforms can require source columns beyond their
                    # public state/action output keys, including validity masks.
                    leaf._parquet_columns = list(dict.fromkeys(
                        leaf.select_feature_keys + (parquet_columns if include_actions else [])
                    ))
                if hasattr(leaf, "action_transform") and not include_actions:
                    leaf.action_transform = None
                yield
            finally:
                leaf.select_video_keys = select_video_keys
                leaf.select_state_keys = select_state_keys
                leaf.select_action_keys = select_action_keys
                leaf.select_feature_keys = select_feature_keys
                leaf.select_action_is_pad_keys = select_action_is_pad_keys
                if hasattr(leaf, "_parquet_columns"):
                    leaf._parquet_columns = parquet_columns
                if hasattr(leaf, "action_transform"):
                    leaf.action_transform = action_transform

    def get_item_without_video(
        self, idx: int, *, include_actions: bool = False
    ) -> dict[str, torch.Tensor]:
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")

        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        ds = self._datasets[dataset_idx]

        with self._disable_leaf_video_loading(
            ds, include_actions=bool(include_actions)
        ):
            item = ds[sample_idx]

        item = self._attach_sample_metadata(item, dataset=ds, sample_idx=sample_idx)
        if self.disable_lang:
            item["task"] = ""
        repo_id = getattr(ds, "repo_id", None)
        item = self._ensure_action_dim(item, repo_id=repo_id)
        leaf = self._unwrap_leaf_dataset(ds)
        if not getattr(leaf, "_enable_normalization", False):
            item = self.post_process(item, repo_id=repo_id)
        try:
            item["repo_id"] = self._norm_repo_id(repo_id)
            item["robot_name"] = (
                self._repo_id_to_robot_name.get(item["repo_id"])
                if item.get("repo_id")
                else None
            )
            item["dataset_mlp_name"] = self.get_dataset_mlp_name_for_index(idx)
        except Exception:
            pass
        return item
