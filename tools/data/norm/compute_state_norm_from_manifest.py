#!/usr/bin/env python3
from __future__ import annotations

import argparse
import bisect
import fnmatch
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from humaniom.utils.env import set_project_env

set_project_env("LAZY_PARQUET_CACHE_SIZE", "8", overwrite=False)

from humaniom.data.backends.wan_base import (
    WanDatasetBase,
    _load_and_merge_lerobot_splits,
)
from humaniom.data.sources.lerobot.multi_dataset import MultiLeRobotDataset
from humaniom.data.config.source import SourceManifest, LeRobotSourceConfig
from humaniom.data.state.input import build_state_tensors, normalize_state_anchor, state_input_keys_from_config


def _flatten_patterns(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for value in values or []:
        out.extend([part.strip() for part in str(value).split(",") if part.strip()])
    return out


def _parse_repo_filters(values: list[str] | None) -> set[str]:
    repos: set[str] = set()
    for value in values or []:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                repos.add(part)
    return repos


def _matches_source(path: str, patterns: list[str]) -> bool:
    if not patterns:
        return True
    abs_path = os.path.abspath(path)
    rel_path = os.path.relpath(abs_path, os.getcwd())
    name = os.path.basename(abs_path)
    candidates = {abs_path, rel_path, name, path}
    for pattern in patterns:
        p = os.path.abspath(pattern) if pattern.endswith(".yaml") and os.path.exists(pattern) else pattern
        for candidate in candidates:
            if candidate == p or fnmatch.fnmatch(candidate, pattern) or fnmatch.fnmatch(candidate, p):
                return True
    return False


def _load_configs(manifest: str, include_sources: list[str], *, split='train') -> list[LeRobotSourceConfig]:
    manifest = str(Path(manifest).expanduser())
    document = yaml.safe_load(Path(manifest).read_text())
    if isinstance(document, dict) and document.get('kind') == 'dataset_plan':
        from humaniom.data.config.dataset_plan import load_dataset_plan
        from humaniom.data.backends.multi_source_video_action import _resolve_binding_episode_pools, _validate_dataset_plan_binding

        plan = load_dataset_plan({'data':{'plan':manifest}})
        configs = []
        key = 'train_episode_ids' if WanDatasetBase._normalize_split(split) == 'train' else 'eval_episode_ids'
        for binding in plan.enabled_sources:
            cfg = _validate_dataset_plan_binding(binding)
            WanDatasetBase._apply_lerobot_overrides(cfg)
            WanDatasetBase._apply_lerobot_policies(cfg, split=split)
            pool = _resolve_binding_episode_pools(binding,cfg).to_summary()
            for repository in pool['repositories']:
                config = cfg.lerobot_datasets[int(repository['repo_ordinal'])]
                config.selection.episodes = list(repository[key])
                config.selection.sample_fraction = 1.
                config.selection.weight = None
                config._source_yaml = binding.manifest_path
                configs.append(config)
    else:
        cfg = WanDatasetBase._load_data_configs(argparse.Namespace(
            data_path=None, data_paths=[manifest],
            _lerobot_runtime_policies=[], _route_index_filter=None))
        WanDatasetBase._apply_lerobot_overrides(cfg)
        WanDatasetBase._apply_lerobot_policies(cfg, split=split)
        configs = list(cfg.lerobot_datasets)
    patterns = _flatten_patterns(include_sources)
    if patterns:
        configs = [
            c
            for c in configs
            if _matches_source(str(getattr(c, "_source_yaml", "") or ""), patterns)
        ]
    return configs


def _filter_configs_by_repo(configs: list[LeRobotSourceConfig], repo_ids: set[str]) -> list[LeRobotSourceConfig]:
    if not repo_ids:
        return configs
    out = []
    for cfg in configs:
        repo_id = str(getattr(cfg, "repo_id", "") or "")
        if repo_id in repo_ids or repo_id.replace("/", ".") in repo_ids or repo_id.replace(".", "/") in repo_ids:
            out.append(cfg)
    return out


def _read_reference_meta(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    ref_path = Path(str(path))
    if not ref_path.exists():
        raise FileNotFoundError(f"reference norm file not found: {ref_path}")
    data = json.loads(ref_path.read_text(encoding="utf-8"))
    meta = data.get("meta")
    return meta if isinstance(meta, dict) else {}


def _apply_split(configs: list[LeRobotSourceConfig], *, split_json: str | None, split: str | None) -> list[LeRobotSourceConfig]:
    if not split_json:
        return configs
    data_cfg = SourceManifest(lerobot_datasets=configs)
    split_info = _load_and_merge_lerobot_splits([split_json])
    split_key = "train_episode_ids" if WanDatasetBase._normalize_split(split) == "train" else "val_episode_ids"
    split_lerobot = split_info.get("lerobot") or {}
    filtered_configs: list[LeRobotSourceConfig] = []
    for cfg in data_cfg.lerobot_datasets:
        repo_id = getattr(cfg, "repo_id", None)
        payload = split_lerobot.get(repo_id)
        if payload is None:
            continue
        episode_ids = payload.get(split_key)
        if episode_ids is None:
            continue
        cfg.selection.episodes = [int(value) for value in episode_ids]
        if len(cfg.selection.episodes) > 0:
            filtered_configs.append(cfg)
    data_cfg.lerobot_datasets = filtered_configs
    return [
        config
        for config in data_cfg.lerobot_datasets
        if config.selection.episodes is None
        or len(config.selection.episodes) > 0
    ]


def _leaf_for_index(dataset: MultiLeRobotDataset, index: int):
    dataset_idx = bisect.bisect_right(dataset.cumulative_sizes, int(index))
    leaf = dataset._datasets[dataset_idx]
    while hasattr(leaf, "dataset"):
        leaf = leaf.dataset
    return leaf


def _state_keys_from_leaf(leaf: Any, *, fallback_to_select_state: bool) -> list[str]:
    config = getattr(leaf, "config", None)
    keys = state_input_keys_from_config(config)
    if keys or not bool(fallback_to_select_state):
        has_explicit_state_input_keys = bool(getattr(config, "state_input_keys", None))
        return _sanitize_state_keys(keys, drop_plain_action=not has_explicit_state_input_keys)
    return _sanitize_state_keys(getattr(leaf, "select_state_keys", None) or [], drop_plain_action=True)


def _sanitize_state_keys(keys: list[str], *, drop_plain_action: bool) -> list[str]:
    out: list[str] = []
    for key in keys or []:
        key = str(key)
        if drop_plain_action and key == "action":
            continue
        if key not in out:
            out.append(key)
    return out


def _get_state_only_item(
    dataset: MultiLeRobotDataset,
    index: int,
    *,
    state_keys: list[str] | None = None,
) -> tuple[dict[str, Any], Any]:
    """Fetch only current-frame state keys, avoiding action transform side effects."""
    dataset_idx = bisect.bisect_right(dataset.cumulative_sizes, int(index))
    sample_idx = int(index) if dataset_idx == 0 else int(index) - int(dataset.cumulative_sizes[dataset_idx - 1])
    ds = dataset._datasets[dataset_idx]
    leaf = _leaf_for_index(dataset, int(index))

    saved_video_keys = list(getattr(leaf, "select_video_keys", None) or [])
    saved_state_keys = list(getattr(leaf, "select_state_keys", None) or [])
    saved_feature_keys = list(getattr(leaf, "select_feature_keys", None) or [])
    saved_action_keys = list(getattr(leaf, "select_action_keys", None) or [])
    saved_action_is_pad_keys = list(getattr(leaf, "select_action_is_pad_keys", None) or [])
    saved_parquet_columns = list(getattr(leaf, "_parquet_columns", None) or [])
    saved_action_transform = getattr(leaf, "action_transform", None) if hasattr(leaf, "action_transform") else None
    read_state_keys = list(dict.fromkeys(state_keys or saved_state_keys))

    try:
        leaf.select_video_keys = []
        leaf.select_action_keys = []
        leaf.select_action_is_pad_keys = []
        leaf.select_state_keys = list(read_state_keys)
        leaf.select_feature_keys = list(read_state_keys)
        if hasattr(leaf, "_parquet_columns"):
            leaf._parquet_columns = list(read_state_keys)
        if hasattr(leaf, "action_transform"):
            leaf.action_transform = None
        item = ds[sample_idx]
    finally:
        leaf.select_video_keys = saved_video_keys
        leaf.select_state_keys = saved_state_keys
        leaf.select_feature_keys = saved_feature_keys
        leaf.select_action_keys = saved_action_keys
        leaf.select_action_is_pad_keys = saved_action_is_pad_keys
        if hasattr(leaf, "_parquet_columns"):
            leaf._parquet_columns = saved_parquet_columns
        if hasattr(leaf, "action_transform"):
            leaf.action_transform = saved_action_transform

    state_transform = getattr(leaf, "state_transform", None)
    if state_transform is not None:
        item = state_transform(item)
    if hasattr(dataset, "_attach_sample_metadata"):
        item = dataset._attach_sample_metadata(item, dataset=ds, sample_idx=sample_idx)
    try:
        repo_id = getattr(leaf, "repo_id", None) or getattr(ds, "repo_id", None)
        norm_repo_id = dataset._norm_repo_id(repo_id) if hasattr(dataset, "_norm_repo_id") else repo_id
        item["repo_id"] = norm_repo_id
        item["robot_name"] = getattr(leaf, "robot_name", None) or (
            dataset._repo_id_to_robot_name.get(norm_repo_id) if norm_repo_id else None)
    except Exception:
        pass
    return item, leaf


def _sample_indices(total: int, *, fraction: float, strategy: str, seed: int) -> list[int]:
    total = int(total)
    fraction = max(0.0, min(float(fraction), 1.0))
    keep = int(math.ceil(total * fraction))
    if keep <= 0:
        return []
    if keep >= total:
        return list(range(total))
    if strategy == "first":
        return list(range(keep))
    if strategy == "random":
        rng = random.Random(int(seed))
        return sorted(rng.sample(range(total), k=keep))
    if strategy == "strided_random_offset":
        rng = random.Random(int(seed))
        spacing = total / keep
        offset = rng.random() * spacing
        return [min(total - 1, int(math.floor(offset + index * spacing))) for index in range(keep)]
    raise ValueError(f"Unsupported index_strategy={strategy!r}")


class _MaskedRunningStats:
    def __init__(self, dim: int):
        self.dim = int(dim)
        self.count_per_dim = torch.zeros((dim,), dtype=torch.long)
        self.sum = torch.zeros((dim,), dtype=torch.float64)
        self.sumsq = torch.zeros((dim,), dtype=torch.float64)
        self.min = torch.full((dim,), float("inf"), dtype=torch.float64)
        self.max = torch.full((dim,), float("-inf"), dtype=torch.float64)
        self.rows = 0

    def update(self, value: torch.Tensor, mask: torch.Tensor) -> None:
        value = value.reshape(-1).to(dtype=torch.float64)
        mask = mask.reshape(-1).to(dtype=torch.bool)
        if value.numel() != self.dim or mask.numel() != self.dim:
            raise ValueError(f"state dim mismatch: got {value.numel()} / {mask.numel()}, expected {self.dim}")
        if not bool(mask.any().item()):
            return
        valid = mask
        self.count_per_dim[valid] += 1
        self.sum[valid] += value[valid]
        self.sumsq[valid] += value[valid] * value[valid]
        self.min[valid] = torch.minimum(self.min[valid], value[valid])
        self.max[valid] = torch.maximum(self.max[valid], value[valid])
        self.rows += 1

    def update_batch(self, value: torch.Tensor, mask: torch.Tensor) -> None:
        """Accumulate [rows,dim] values with per-component validity."""
        value = torch.as_tensor(value, dtype=torch.float64)
        mask = torch.as_tensor(mask, dtype=torch.bool)
        if value.ndim != 2 or value.shape[-1] != self.dim or mask.shape != value.shape:
            raise ValueError(f"state dim mismatch: got {tuple(value.shape)} / {tuple(mask.shape)}, expected [rows,{self.dim}]")
        if len(value) == 0:
            return
        clean = torch.where(mask, value, torch.zeros_like(value))
        self.count_per_dim += mask.sum(0)
        self.sum += clean.sum(0)
        self.sumsq += (clean * clean).sum(0)
        self.min = torch.minimum(self.min, value.masked_fill(~mask, float("inf")).amin(0))
        self.max = torch.maximum(self.max, value.masked_fill(~mask, float("-inf")).amax(0))
        self.rows += int(mask.any(-1).sum())

    def to_dict(self) -> dict[str, Any]:
        count = self.count_per_dim.to(dtype=torch.float64)
        mean = torch.zeros((self.dim,), dtype=torch.float64)
        nonzero = count > 0
        mean[nonzero] = self.sum[nonzero] / count[nonzero]
        var = torch.zeros((self.dim,), dtype=torch.float64)
        var[nonzero] = self.sumsq[nonzero] / count[nonzero] - mean[nonzero] * mean[nonzero]
        std = torch.sqrt(torch.clamp(var, min=1e-12))
        min_v = torch.where(nonzero, self.min, torch.zeros_like(self.min))
        max_v = torch.where(nonzero, self.max, torch.zeros_like(self.max))
        return {
            "mean": mean.to(dtype=torch.float32).tolist(),
            "std": std.to(dtype=torch.float32).tolist(),
            "count": int(self.rows),
            "count_per_dim": self.count_per_dim.tolist(),
            "min": min_v.to(dtype=torch.float32).tolist(),
            "max": max_v.to(dtype=torch.float32).tolist(),
        }


_STATE_SOURCE_JOBS = None


def _process_state_source(index):
    """Fork-inherited readers retain their original bindings without serialization."""
    return [(values.numpy(), masks.numpy(), *metadata)
            for values, masks, *metadata in _state_projection_batches(*_STATE_SOURCE_JOBS[index])]


def _state_projection_batches(dataset, args, indices):
    """Yield selected reader-equivalent observations from complete source readers."""
    if int(getattr(args, "num_workers", 0)) > 0:
        from concurrent.futures import ThreadPoolExecutor
        from copy import copy
        from types import SimpleNamespace

        worker_args = copy(args)
        worker_args.num_workers = 0
        jobs = []
        offset = 0
        for leaf in dataset._datasets:
            if hasattr(leaf, "dataset") or getattr(leaf, "weight", None) is not None:
                raise ValueError("Batch state norm requires unweighted source readers without frame-subset wrappers")
            if args.batch_current_state and getattr(leaf, "iter_canonical_state_batches", None) is None:
                raise ValueError(f"Source {leaf.repo_id} has no canonical state batch projection")
            stop = offset + len(leaf)
            selected = indices[bisect.bisect_left(indices, offset):bisect.bisect_left(indices, stop)]
            if len(selected):
                proxy = SimpleNamespace(_datasets=[leaf], cumulative_sizes=[len(leaf)], _norm_repo_id=dataset._norm_repo_id,
                    _repo_id_to_robot_name=dataset._repo_id_to_robot_name)
                jobs.append((proxy, worker_args, [int(i) - offset for i in selected]))
            offset = stop

        def project_source(job):
            return list(_state_projection_batches(*job))

        if getattr(args, 'worker_backend', 'thread') == 'process':
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing

            global _STATE_SOURCE_JOBS
            previous_jobs, previous_threads = _STATE_SOURCE_JOBS, torch.get_num_threads()
            _STATE_SOURCE_JOBS = jobs
            torch.set_num_threads(1)
            try:
                with ProcessPoolExecutor(max_workers=int(args.num_workers),
                        mp_context=multiprocessing.get_context('fork')) as pool:
                    for batches in pool.map(_process_state_source, range(len(jobs))):
                        for values, masks, *metadata in batches:
                            yield torch.from_numpy(values), torch.from_numpy(masks), *metadata
            finally:
                _STATE_SOURCE_JOBS = previous_jobs
                torch.set_num_threads(previous_threads)
        else:
            with ThreadPoolExecutor(max_workers=int(args.num_workers)) as pool:
                for batches in pool.map(project_source, jobs):
                    yield from batches
        return
    if args.batch_current_state:
        offset = 0
        for leaf in tqdm(dataset._datasets, desc="state norm sources"):
            if hasattr(leaf, "dataset") or getattr(leaf, "weight", None) is not None:
                raise ValueError("Batch state norm requires unweighted source readers without frame-subset wrappers")
            project = getattr(leaf, "iter_canonical_state_batches", None)
            if project is None:
                raise ValueError(f"Source {leaf.repo_id} has no canonical state batch projection")
            keys = _state_keys_from_leaf(leaf, fallback_to_select_state=bool(args.fallback_to_select_state_keys))
            repo_id = dataset._norm_repo_id(leaf.repo_id)
            robot = getattr(leaf, "robot_name", None) or dataset._repo_id_to_robot_name.get(repo_id) or args.robot_name or ""
            import inspect
            if 'frame_indices' in inspect.signature(project).parameters:
                stop = offset + len(leaf)
                selected = indices[bisect.bisect_left(indices, offset):bisect.bisect_left(indices, stop)]
                local = [int(index)-offset for index in selected]
                for batch in project(args.canonical_state_batch_size, frame_indices=local):
                    value = torch.as_tensor(batch['values'], dtype=torch.float32)
                    mask = torch.as_tensor(batch['dim_mask'], dtype=torch.bool)
                    if value.ndim != 2 or mask.shape != value.shape or value.shape[-1] > args.max_state_dim:
                        raise ValueError('Canonical state batch shape exceeds the requested state layout')
                    if not torch.isfinite(value[mask]).all():
                        raise ValueError('Canonical state batch contains nonfinite valid values')
                    if value.shape[-1] < args.max_state_dim:
                        value = torch.nn.functional.pad(value, (0, args.max_state_dim-value.shape[-1]))
                        mask = torch.nn.functional.pad(mask, (0, args.max_state_dim-mask.shape[-1]), value=False)
                    yield value, mask, str(robot), str(repo_id), str(batch['layout']), keys
                offset = stop
                continue
            for batch in project(args.canonical_state_batch_size):
                value = torch.as_tensor(batch["values"], dtype=torch.float32)
                mask = torch.as_tensor(batch["dim_mask"], dtype=torch.bool)
                if value.ndim != 2 or mask.shape != value.shape or value.shape[-1] > args.max_state_dim:
                    raise ValueError("Canonical state batch shape exceeds the requested state layout")
                stop = offset + len(value)
                selected = indices[bisect.bisect_left(indices, offset):bisect.bisect_left(indices, stop)]
                selected = torch.as_tensor([int(index) - offset for index in selected], dtype=torch.long)
                offset = stop
                if not len(selected):
                    continue
                value, mask = value[selected], mask[selected]
                if not torch.isfinite(value[mask]).all():
                    raise ValueError("Canonical state batch contains nonfinite valid values")
                pad = args.max_state_dim - value.shape[-1]
                if pad:
                    value = torch.nn.functional.pad(value, (0, pad))
                    mask = torch.nn.functional.pad(mask, (0, pad))
                yield value, mask, str(robot), str(repo_id), str(batch["layout"]), keys
        return
    for index in tqdm(indices, desc="state norm"):
        leaf = _leaf_for_index(dataset, int(index))
        keys = _state_keys_from_leaf(leaf, fallback_to_select_state=bool(args.fallback_to_select_state_keys))
        item, leaf = _get_state_only_item(dataset, int(index), state_keys=keys)
        projection_keys = ["_canonical_state"] if item.get("_canonical_state") is not None else keys
        projected = build_state_tensors(item, state_input_keys=projection_keys, max_state_dim=int(args.max_state_dim),
            state_horizon=int(args.state_horizon), state_anchor=str(args.state_anchor), state_norm=None,
            require_state=False)
        canonical = item.get("_canonical_state")
        layout = str(canonical["layout"]) if canonical is not None else None
        yield (projected["state"], projected["state_dim_mask"], str(item.get("robot_name") or args.robot_name or ""),
               str(item.get("repo_id") or getattr(leaf, "repo_id", "unknown")), layout,
               [key for key in keys if key in item])


def _state_source_metadata(dataset, configs):
    """Persist resolved reader bindings without mutating source configuration."""
    counts = Counter(cfg.repo_id for cfg in configs)
    keys = {id(cfg): cfg.repo_id if counts[cfg.repo_id] == 1 else f"{cfg.repo_id}#{i}"
            for i, cfg in enumerate(configs)}
    metadata = {keys[id(cfg)]: dict(cfg.meta or {}) for cfg in configs}
    loaded = getattr(dataset, "_loaded_data_configs", None)
    if loaded is not None and len(loaded) != len(dataset._datasets):
        raise ValueError("State reader source configuration count differs")
    for i, leaf in enumerate(dataset._datasets):
        while hasattr(leaf, "dataset"):
            leaf = leaf.dataset
        binding = getattr(leaf, "source_binding", None)
        if not binding:
            continue
        cfg = loaded[i] if loaded is not None else getattr(leaf, "config", None)
        key = keys.get(id(cfg))
        if key is None:
            if loaded is not None or counts[leaf.repo_id] != 1:
                raise ValueError("State reader source identity is ambiguous or absent")
            key = leaf.repo_id
        row = metadata[key]
        if any(key in row and row[key] != value for key, value in binding.items()):
            raise ValueError("State reader binding conflicts with source metadata")
        row.update(binding)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute state normalization stats from a LeRobot manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--worker-backend", choices=["thread", "process"], default="thread",
        help="Process mode uses fork-inherited source readers; results merge in source order.")
    parser.add_argument("--include-sources", action="append", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-state-dim", type=int, default=128)
    parser.add_argument("--state-horizon", type=int, default=1)
    parser.add_argument("--state-anchor", type=str, default="current")
    parser.add_argument("--sample-fraction", type=float, default=0.25)
    parser.add_argument("--index-strategy", type=str, default="strided_random_offset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-json", type=str, default=None)
    parser.add_argument("--clean-split", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--reference-norm-path", type=str, default=None)
    parser.add_argument("--repo-id", action="append", default=[])
    parser.add_argument("--state-input-key", action="append", default=[])
    parser.add_argument("--robot-name", type=str, default=None)
    parser.add_argument("--fallback-to-select-state-keys", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--loader-batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-current-state", action="store_true",
                        help="Use source-owned batched projection and accumulate only sampled current states")
    parser.add_argument("--canonical-state-batch-size", type=int, default=4096)
    parser.add_argument("--statistics-out", help="Write float64 moments for disjoint source-pool aggregation")
    parser.add_argument("--target-action-fps", type=float, default=20.0)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--action-layout", type=str, default="raw_7")
    args = parser.parse_args()

    if int(args.state_horizon) != 1:
        raise ValueError("state_horizon > 1 is not supported yet.")
    args.state_anchor = normalize_state_anchor(args.state_anchor)
    ref_meta = _read_reference_meta(args.reference_norm_path)
    split_json = args.clean_split or args.split_json or ref_meta.get("clean_split")
    if float(args.target_action_fps) == 20.0 and ref_meta.get("target_action_fps") is not None:
        args.target_action_fps = float(ref_meta["target_action_fps"])
    if str(args.index_strategy) == "strided_random_offset" and ref_meta.get("index_strategy"):
        args.index_strategy = str(ref_meta["index_strategy"])
    configs = _load_configs(args.manifest, args.include_sources, split=args.split)
    configs = _filter_configs_by_repo(configs, _parse_repo_filters(args.repo_id))
    configs = _apply_split(configs, split_json=split_json, split=args.split)
    if not configs:
        raise ValueError(f"No lerobot configs selected from {args.manifest}")

    override_state_keys = _flatten_patterns(args.state_input_key)
    for cfg in configs:
        if override_state_keys:
            cfg.use_state_input = True
            cfg.state_input_keys = list(override_state_keys)
            cfg.select_state_keys = list(dict.fromkeys(list(getattr(cfg, "select_state_keys", None) or []) + override_state_keys))
        elif not state_input_keys_from_config(cfg):
            cfg.use_state_input = bool(getattr(cfg, "use_state_input", False))

    dataset = MultiLeRobotDataset(
        data_configs=configs,
        chunk_size=1,
        split=WanDatasetBase._normalize_split(args.split),
        lazy=True,
        download_videos=False,
        add_joint_in_action=False,
        target_action_fps=float(args.target_action_fps),
        action_dim=int(args.action_dim),
        action_layout=str(args.action_layout),
    )
    total = int(len(dataset))
    if args.batch_current_state and (not 0 < float(args.sample_fraction) <= 1 or args.canonical_state_batch_size < 1):
        raise ValueError("Batch current-state norm requires sample-fraction in (0,1] and a positive batch size")
    if args.statistics_out and float(args.sample_fraction) != 1:
        raise ValueError("State moment shards require the complete selected source pool")
    indices = range(total) if float(args.sample_fraction) == 1 else _sample_indices(
        total,
        fraction=float(args.sample_fraction),
        strategy=str(args.index_strategy),
        seed=int(args.seed),
    )
    stats = _MaskedRunningStats(int(args.max_state_dim))
    stats_by_robot: dict[str, _MaskedRunningStats] = {}
    stats_by_dataset: dict[str, _MaskedRunningStats] = {}
    key_counts: dict[str, int] = {}
    repo_counts: dict[str, int] = {}
    canonical_layout_counts: dict[str, int] = {}
    missing = 0

    for values, masks, robot_name, repo_id, layout, keys in _state_projection_batches(dataset, args, indices):
        active = masks.any(-1)
        rows = int(active.sum())
        missing += int(len(values) - rows)
        if not rows:
            continue
        values, masks = values[active], masks[active]
        if layout is not None:
            canonical_layout_counts[layout] = canonical_layout_counts.get(layout, 0) + rows
        stats.update_batch(values, masks)
        if robot_name:
            stats_by_robot.setdefault(robot_name, _MaskedRunningStats(int(args.max_state_dim))).update_batch(values, masks)
        if repo_id:
            stats_by_dataset.setdefault(repo_id, _MaskedRunningStats(int(args.max_state_dim))).update_batch(values, masks)
        for key in keys:
            key_counts[key] = key_counts.get(key, 0) + rows
        repo_counts[repo_id] = repo_counts.get(repo_id, 0) + rows

    stat_dict = stats.to_dict()
    if int(stat_dict["count"]) <= 0:
        raise ValueError("No state samples found; check use_state_input/state_input_keys in YAML.")
    out = {
        "state": stat_dict,
        "by_robot": {
            robot_name: robot_stats.to_dict()
            for robot_name, robot_stats in sorted(stats_by_robot.items())
            if int(robot_stats.rows) > 0
        },
        "by_dataset": {
            repo_id: dataset_stats.to_dict()
            for repo_id, dataset_stats in sorted(stats_by_dataset.items())
            if int(dataset_stats.rows) > 0
        },
        "meta": {
            "manifest": str(args.manifest),
            "include_sources": _flatten_patterns(args.include_sources),
            "split_json": split_json,
            "split": str(args.split),
            "sample_fraction": float(args.sample_fraction),
            "index_strategy": str(args.index_strategy),
            "seed": int(args.seed),
            "max_state_dim": int(args.max_state_dim),
            "state_horizon": int(args.state_horizon),
            "state_anchor": str(args.state_anchor),
            "total_dataset_samples": total,
            "sampled_indices": len(indices),
            "state_samples": int(stat_dict["count"]),
            "missing_state_samples": int(missing),
            "state_input_keys": sorted(key_counts),
            "state_input_key_counts": key_counts,
            "repo_counts": repo_counts,
            "robot_name": str(args.robot_name or ""),
            "reference_norm_path": str(args.reference_norm_path or ""),
            "fallback_to_select_state_keys": bool(args.fallback_to_select_state_keys),
            "method": "masked_mean_std_streaming",
            "projection_mode": "canonical_batches" if args.batch_current_state else "current_frame",
            "worker_backend": args.worker_backend,
            "num_workers": int(args.num_workers),
            **({"canonical_state_layout_counts": canonical_layout_counts,
                "source_metadata": _state_source_metadata(dataset, configs)}
               if canonical_layout_counts else {}),
            "normalization": "mean_std",
        },
    }
    out_path = Path(args.out)
    if args.statistics_out:
        from tools.data.norm.moments import moment_payload, write_statistics

        if Path(args.statistics_out).resolve() == out_path.resolve():
            raise ValueError("Statistics sidecar and runtime state norm must use different paths")
        def raw_moments(value):
            return moment_payload(value.sum, value.sumsq, value.count_per_dim, value.rows, value.min, value.max)
        from tools.data.norm.merge_statistics import state_sources

        sources = state_sources(configs)
        write_statistics(args.statistics_out, {
            "schema": "humaniom.norm_moments.v1", "kind": "state", "sources": sources,
            "interface": {key: out["meta"][key] for key in ("max_state_dim", "state_horizon", "state_anchor", "sample_fraction", "normalization")},
            "meta": out["meta"], "moments": raw_moments(stats),
            "by_robot": {key: raw_moments(value) for key, value in stats_by_robot.items()},
            "by_dataset": {key: raw_moments(value) for key, value in stats_by_dataset.items()}})
    from tools.data.norm.moments import write_state_norm

    write_state_norm(out_path, out)
    print(f"Wrote {out_path} with {int(stat_dict['count'])} state samples from {len(indices)} sampled indices.")


if __name__ == "__main__":
    main()
