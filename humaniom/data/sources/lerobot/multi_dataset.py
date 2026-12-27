# Copyright 2025 Humaniom Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Multi-repo LeRobot dataset wrapper used by Wan training."""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Callable
from functools import partial
from typing import Any

import datasets
import numpy as np
import torch
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.datasets.lerobot_dataset import MultiLeRobotDataset as BaseMultiLeRobotDataset
from lerobot.datasets.utils import serialize_dict
from lerobot.policies.normalize import Normalize
from torch.utils.data import ConcatDataset
from tqdm import tqdm

from humaniom.contracts.action import get_action_layout
from humaniom.data.action.humaniom_extension import expand_action_for_layout
from humaniom.data.config.source import LeRobotSourceConfig
from humaniom.contracts.robot_identity import (
    canonicalize_identity,
    format_unknown_robot_error,
    is_known_robot_name,
    require_robot_embedding_name,
)
from .load_single import _load_single_lerobot_dataset
from .ranges import (
    RangeSubset,
    WeightedResample,
    _build_ep2range_from_meta,
    _ranges_from_episode_ids,
    _safe_int,
    build_ep_ranges_from_hf,
    sample_episode_ids,
    sample_scoped_episode_ids,
)


class MultiLeRobotDataset(BaseMultiLeRobotDataset):
    """A dataset consisting of multiple underlying `LeRobotDataset`.
    The underlying `LeRobotDataset`s are effectively concatenated, and this class adopts much of the API
    structure of `LeRobotDataset`.
    """

    def __init__(
        self,
        data_configs: list[LeRobotSourceConfig],
        state_mode: str | NormalizationMode | None = "MEAN_STD",
        image_transforms: Callable | None = None,
        download_videos: bool = True,
        video_backend: str | None = None,
        chunk_size: int = 32,
        split: str | None = None,
        disable_lang: bool = False,
        lazy: bool = True,
        target_image_size: int | tuple[int, int] | None = None,
        add_joint_in_action: bool = True,
        target_action_fps: float | None = 30.0,
        action_dim: int | None = None,
        action_layout: str | None = None,
        **kwargs: Any,
    ):
        self.data_configs = data_configs
        self.chunk_size = chunk_size
        self.disabled_features = set()
        self.disable_lang = disable_lang
        self.add_joint_in_action = bool(add_joint_in_action)
        self.target_action_fps = target_action_fps
        self._repo_id_to_robot_name: dict[str, str] = {}
        self.stats_by_robot: dict[str, dict] = {}
        self.normalizer_by_robot: dict[str, Normalize] = {}
        self.qrange_global: tuple[np.ndarray, np.ndarray] | None = None
        self.qrange_by_robot: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.gripper_invert_by_robot: dict[str, bool] = {}
        self.gripper_indices_by_robot: dict[str, list[int]] = {}

        # load lerobot datasets serially to avoid startup deadlocks / IO storms in multi-node training
        print(f"* load {len(data_configs)} lerobot datasets serially ...")
        fn = partial(
            _load_single_lerobot_dataset,
            data_configs=self.data_configs,
            image_transforms=image_transforms,
            download_videos=download_videos,
            video_backend=video_backend,
            chunk_size=chunk_size,
            split=split,
            lazy=lazy,
            target_image_size=target_image_size,
            add_joint_in_action=self.add_joint_in_action,
            target_action_fps=target_action_fps,
            action_dim=action_dim,
            action_layout=action_layout,
        )
        datasets = [fn(i) for i in tqdm(range(len(data_configs)), total=len(data_configs), desc="Loading lerobot datasets")]

        self._datasets = [ds for ds in datasets if ds is not None]
        self._loaded_data_configs = [cfg for cfg, ds in zip(self.data_configs, datasets) if ds is not None]
        self.repo_ids = [ds.repo_id for ds in self._datasets]
        print(f"successfully load dataset {len(self.repo_ids)}/{len(data_configs)}:\n{self.repo_ids} ")
        self.apply_subset_after_load(split=split)
        
        self._refresh_cumulative_sizes()
        self.image_transforms = image_transforms

        # set select feature keys
        self.state_mode = state_mode or "MEAN_STD"
        # self.state_mode = "IDENTITY"
        self._select_video_keys = {
            ds.repo_id.replace("/", "."): ds.select_video_keys for ds in self._datasets
        }
        self._select_state_keys = {
            ds.repo_id.replace("/", "."): ds.select_state_keys for ds in self._datasets
        }
        # self._select_action_keys = {
        #     ds.repo_id.replace("/", "."): ds.select_action_keys for ds in self._datasets
        # }
        self._select_action_keys = {
            ds.repo_id.replace("/", "."): (
                list(set((ds.select_action_keys or []) + ["action"]))
            )
            for ds in self._datasets
        }
        
        if action_layout is None:
            action_layout = "extended_hand_162"
        self.action_layout = get_action_layout(action_layout)
        self.action_dim = int(action_dim or self.action_layout.dim)
        if self.action_dim < int(self.action_layout.dim):
            raise ValueError(
                f"action_dim must be >= action_layout dim; got action_dim={self.action_dim}, "
                f"layout={self.action_layout.name}, layout_dim={int(self.action_layout.dim)}"
            )
        self._warned_action_dim_repo_ids: set[str] = set()
        self.stats_global = {
            "action": {
                "mean": np.zeros((self.action_dim,), dtype=np.float32),
                "std":  np.ones((self.action_dim,), dtype=np.float32),
                
                "max": np.ones((self.action_dim,), dtype=np.float32),
                "min":  np.zeros((self.action_dim,), dtype=np.float32),
            }
        }
        self.set_normalization(state_mode=self.state_mode)
        self._init_robot_name_map()

    def _refresh_cumulative_sizes(self):
        self.cumulative_sizes = ConcatDataset.cumsum(self._datasets)
        return self.cumulative_sizes

    @staticmethod
    def _unwrap_leaf_dataset(ds):
        """Unwrap RangeSubset / WeightedResample to reach the leaf LeRobotDataset."""
        while hasattr(ds, "dataset"):
            ds = ds.dataset
        return ds

    @staticmethod
    def _to_int_meta(value: Any) -> int | None:
        try:
            if value is None:
                return None
            if hasattr(value, "item"):
                value = value.item()
            return int(value)
        except Exception:
            return None

    def _attach_sample_metadata(
        self,
        item: dict[str, Any],
        *,
        dataset,
        sample_idx: int,
    ) -> dict[str, Any]:
        if not isinstance(item, dict):
            return item

        base_idx = self._to_int_meta(item.pop("_dataset_index", None))
        if base_idx is None:
            base_idx = int(sample_idx)
        item["base_index"] = int(base_idx)

        leaf = self._unwrap_leaf_dataset(dataset)
        robot_name = getattr(dataset, 'robot_name', None) or getattr(leaf, 'robot_name', None)
        if robot_name:
            item['robot_name'] = robot_name
        item['_norm_source_yaml'] = getattr(leaf, '_source_yaml', None)

        if item.get("episode_index", None) is not None:
            return item

        leaf = self._unwrap_leaf_dataset(dataset)
        episode_index = None
        if hasattr(leaf, "get_episode_id"):
            try:
                episode_index = self._to_int_meta(leaf.get_episode_id(base_idx))
            except Exception:
                episode_index = None

        if episode_index is None and hasattr(leaf, "hf_dataset"):
            try:
                row = leaf.hf_dataset[int(base_idx)]
                if isinstance(row, dict):
                    episode_index = self._to_int_meta(row.get("episode_index"))
            except Exception:
                episode_index = None

        if episode_index is not None:
            item["episode_index"] = episode_index
        return item

    @staticmethod
    def _norm_repo_id(repo_id: str | None) -> str | None:
        if repo_id is None:
            return None
        if not isinstance(repo_id, str):
            return repo_id
        return repo_id.replace("/", ".")

    @staticmethod
    def _state_mode_key(state_mode: str | NormalizationMode | None) -> str:
        if state_mode is None:
            return ""
        if isinstance(state_mode, NormalizationMode):
            mode = getattr(state_mode, "value", None) or getattr(state_mode, "name", None) or str(state_mode)
        else:
            mode = str(state_mode)
        return str(mode).strip().lower()

    @classmethod
    def _is_qrange_mode(cls, state_mode: str | NormalizationMode | None) -> bool:
        mode = cls._state_mode_key(state_mode)
        return mode in {"q01_q99", "q01q99", "quantile", "percentile", "qnorm", "q_norm", "q-norm"}

    def _init_robot_name_map(self) -> None:
        self._repo_id_to_robot_name = {}
        for ds, cfg in zip(self._datasets, self._loaded_data_configs):
            repo_id = getattr(ds, "repo_id", None)
            norm_repo_id = self._norm_repo_id(repo_id)
            if norm_repo_id is None:
                continue
            raw_robot_name = getattr(cfg, "robot_name", None)
            robot_name = canonicalize_identity(
                raw_robot_name=raw_robot_name,
                tag=getattr(cfg, "tag", None),
                repo_id=getattr(cfg, "repo_id", None) or repo_id,
                source_yaml=getattr(cfg, "_source_yaml", None),
            )
            if not is_known_robot_name(robot_name):
                raise ValueError(
                    format_unknown_robot_error(
                        raw_robot_name=raw_robot_name,
                        canonical_name=robot_name,
                        tag=getattr(cfg, "tag", None),
                        repo_id=getattr(cfg, "repo_id", None) or repo_id,
                        source_yaml=getattr(cfg, "_source_yaml", None),
                    )
                )
            self._repo_id_to_robot_name[norm_repo_id] = robot_name
            meta = getattr(cfg, "meta", None) or {}
            if isinstance(meta, dict):
                embedding_name = meta.get("robot_embedding_name")
                if embedding_name is not None:
                    ds.robot_embedding_name = require_robot_embedding_name(embedding_name)
                if "gripper_invert" in meta:
                    try:
                        self.gripper_invert_by_robot[str(robot_name)] = bool(meta["gripper_invert"])
                    except Exception:
                        pass
                if "gripper_indices" in meta:
                    try:
                        self.gripper_indices_by_robot[str(robot_name)] = [int(x) for x in meta["gripper_indices"]]
                    except Exception:
                        pass
            try:
                setattr(ds, "robot_name", robot_name)
            except Exception:
                pass

    def get_robot_name_for_index(self, idx: int) -> str | None:
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        ds = self._datasets[dataset_idx]
        repo_id = getattr(ds, "repo_id", None)
        norm_repo_id = self._norm_repo_id(repo_id)
        if norm_repo_id is None:
            return None
        return getattr(ds, 'robot_name', None) or self._repo_id_to_robot_name.get(norm_repo_id)

    def get_repo_id_for_index(self, idx: int) -> str | None:
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        ds = self._datasets[dataset_idx]
        repo_id = getattr(ds, "repo_id", None)
        return self._norm_repo_id(repo_id)

    def sample_index_same_source(self, idx: int) -> int:
        """Sample another global index from the same child dataset as ``idx``."""
        idx = int(idx)
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        previous = 0 if dataset_idx == 0 else int(self.cumulative_sizes[dataset_idx - 1])
        source_length = int(len(self._datasets[dataset_idx]))
        if source_length <= 1:
            return int(previous)
        current_local = idx - previous
        local_idx = int(torch.randint(0, source_length - 1, (1,)).item())
        if local_idx >= current_local:
            local_idx += 1
        return int(previous + local_idx)

    def get_dataset_mlp_name_for_index(self, idx: int) -> str | None:
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx >= len(self._loaded_data_configs):
            return None
        value = getattr(self._loaded_data_configs[dataset_idx], "dataset_mlp_name", None)
        if value is None:
            return None
        value = str(value).strip()
        return value or None

    def _coerce_action_to_layout(
        self,
        action: torch.Tensor,
        action_dim_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not torch.is_tensor(action):
            return action, action_dim_mask
        target_layout = get_action_layout(getattr(self, "action_layout", None))
        target_dim = int(getattr(self, "action_dim", target_layout.dim) or target_layout.dim)

        if action.ndim == 1:
            action_2d = action.unsqueeze(0)
            squeeze = True
        elif action.ndim == 2:
            action_2d = action
            squeeze = False
        else:
            action_2d = action.reshape(int(action.shape[0]), -1)
            squeeze = False
        if action_2d.ndim != 2:
            return action, action_dim_mask

        source_dim = int(action_2d.shape[-1])
        layout_dim = int(target_layout.dim)
        source_mask = action_dim_mask
        if source_mask is None:
            source_mask = torch.zeros((source_dim,), dtype=torch.bool, device=action_2d.device)
            source_mask[:source_dim] = True
        else:
            source_mask = torch.as_tensor(source_mask, dtype=torch.bool, device=action_2d.device).reshape(-1)

        if target_dim < layout_dim:
            raise ValueError(
                f"action_dim must be >= action_layout dim; got action_dim={target_dim}, "
                f"layout={target_layout.name}, layout_dim={layout_dim}"
            )
        if source_dim == target_dim:
            fixed = action_2d
        elif source_dim == layout_dim and target_dim > layout_dim:
            fixed = action_2d.new_zeros((int(action_2d.shape[0]), target_dim))
            fixed[:, :layout_dim] = action_2d
        else:
            raise ValueError(
                f"action dim mismatch: got {source_dim}, expected {target_dim} "
                f"or layout_dim={layout_dim} for layout={target_layout.name}; "
                f"implicit layout conversion is disabled"
            )

        fixed_mask = torch.zeros((target_dim,), dtype=torch.bool, device=action_2d.device)
        keep = min(int(source_mask.numel()), int(target_dim))
        if keep > 0:
            fixed_mask[:keep] = source_mask[:keep]

        if squeeze:
            fixed = fixed.squeeze(0)
        return fixed, fixed_mask

    def _ensure_action_dim(self, item: dict[str, torch.Tensor], *, repo_id: str | None) -> dict[str, torch.Tensor]:
        """
        MultiLeRobotDataset's global normalizer assumes a fixed-layout `action` tensor.

        Project the explicit hand-joint expansion here, before normalization.
        Additional capacity above the declared layout is masked tail padding.

        We also attach an `action_dim_mask` (bool, shape [action_dim]) so downstream loss/metrics
        can ignore padded dimensions (True = valid dim, False = padded dim).
        """
        action = item.get("action", None)
        if not torch.is_tensor(action):
            return item
        expand_action_for_layout(item, self.action_layout.name)
        action = item["action"]
        orig_shape = tuple(action.shape)
        target_dim = int(getattr(self, "action_dim", self.action_layout.dim) or self.action_layout.dim)
        fixed, fixed_mask = self._coerce_action_to_layout(action, item.get("action_dim_mask", None))
        if torch.is_tensor(fixed) and tuple(fixed.shape) != orig_shape:
            rid = str(repo_id or "")
            if rid and rid not in self._warned_action_dim_repo_ids:
                self._warned_action_dim_repo_ids.add(rid)
                print(f"[warn] repo_id={rid} action_dim mismatch: {orig_shape} -> {tuple(fixed.shape)} (layout={self.action_layout.name})")
            item["action"] = fixed

        if fixed_mask is None:
            fixed_mask = torch.zeros((target_dim,), dtype=torch.bool)
            fixed_mask[:target_dim] = True
        fixed_mask = torch.as_tensor(fixed_mask, dtype=torch.bool).reshape(-1)
        if int(fixed_mask.numel()) < target_dim:
            fixed_mask = torch.cat([fixed_mask, torch.zeros((target_dim - int(fixed_mask.numel()),), dtype=torch.bool)])
        elif int(fixed_mask.numel()) > target_dim:
            fixed_mask = fixed_mask[:target_dim]
        item["action_dim_mask"] = fixed_mask
        if "action_component_mask" in item:
            component = torch.as_tensor(item["action_component_mask"], dtype=torch.bool)
            if tuple(component.shape) != orig_shape:
                raise ValueError("action_component_mask must match source action shape")
            padded = torch.zeros_like(fixed, dtype=torch.bool)
            width = min(component.shape[-1], target_dim)
            padded[..., :width] = component[..., :width]
            item["action_component_mask"] = padded & fixed_mask
        return item

    def apply_subset_after_load(self, split: str | None):
        split_norm = (split or "").lower().strip()
        if split_norm == "eval":
            split_norm = "val"
        if split_norm not in ("train", "val"):
            return

        def _try_build_ep2range_from_meta_for_loaded_subset(ds) -> tuple[dict[int, tuple[int, int]] | None, list[int] | None]:
            """
            Fast path for datasets that were already loaded with an explicit episode subset.

            When `ds.episodes` is set, many adapters build `hf_dataset` by concatenating only those episodes'
            parquet files. In that case:
              - `len(ds.hf_dataset)` is the total frames of the *loaded* subset, not the full meta episodes.
              - meta-based "full offset" ranges do not match, and we would otherwise fall back to scanning the
                `episode_index` column (very slow / materializes full column).

            Here we build (start,end) ranges in the *current* hf_dataset index space by accumulating per-episode
            lengths from metadata in the order of `ds.episodes`.
            """
            loaded_eps = getattr(ds, "episodes", None)
            if not loaded_eps:
                return None, None
            try:
                loaded_eps = [int(x) for x in loaded_eps]
            except Exception:
                return None, None
            # Preserve order but drop duplicates defensively.
            seen: set[int] = set()
            ordered: list[int] = []
            for e in loaded_eps:
                if e not in seen:
                    seen.add(e)
                    ordered.append(int(e))
            if not ordered:
                return None, None

            meta = getattr(ds, "meta", None)
            if meta is None:
                return None, None

            eps = getattr(meta, "episodes", None) or {}
            len_by_ep: dict[int, int] = {}
            if isinstance(eps, dict):
                it = eps.values()
            elif isinstance(eps, list):
                it = eps
            else:
                return None, None
            for ev in it:
                if not isinstance(ev, dict):
                    continue
                eid = _safe_int(ev.get("episode_index"))
                ln = _safe_int(ev.get("length"))
                if ln is None:
                    ln = _safe_int(ev.get("num_frames"))
                if eid is None or ln is None:
                    continue
                len_by_ep[int(eid)] = int(ln)

            if not len_by_ep:
                return None, None

            ep2range: dict[int, tuple[int, int]] = {}
            offset = 0
            for eid in ordered:
                ln = len_by_ep.get(int(eid))
                if ln is None:
                    return None, None
                start = offset
                end = offset + int(ln)
                ep2range[int(eid)] = (int(start), int(end))
                offset = end

            hf_ds = getattr(ds, "hf_dataset", None)
            if hf_ds is not None and int(len(hf_ds)) != int(offset):
                # If meta lengths don't match the loaded hf_dataset, bail out to the robust (but slow) path.
                return None, None

            return ep2range, ordered

        pbar = tqdm(
            list(zip(self._datasets, self._loaded_data_configs)),
            total=len(self._datasets),
            desc="Apply subset",
            unit="ds",
        )
        for i, (ds, cfg) in enumerate(pbar):
            pbar.set_postfix(repo_id=getattr(ds, "repo_id", "unknown"))
            frac = float(cfg.selection.sample_fraction)
            base_seed = int(cfg.selection.sample_seed)
            repo_id = str(getattr(ds, "repo_id", ""))
            repo_seed = int(hashlib.md5(repo_id.encode("utf-8")).hexdigest()[:8], 16)
            seed = base_seed + repo_seed

            # Base episode set for this dataset (e.g. split_json train/val episodes).
            base_eps = cfg.selection.episodes
            if base_eps is not None:
                base_eps = [int(x) for x in base_eps]

            # Fast path: no split episodes and no subsampling -> nothing to apply.
            # Avoid scanning episode_index / metadata for large datasets.
            if base_eps is None and float(frac) >= 1.0:
                if hasattr(ds, "set_episode_subset"):
                    try:
                        ds.set_episode_subset(None)
                    except Exception:
                        pass
                continue

            # Common fast path:
            # If the dataset was already loaded from exactly the split episodes and we are not subsampling episodes,
            # there's nothing to do (and we should avoid any episode_index scanning).
            if float(frac) >= 1.0 and base_eps is not None:
                try:
                    loaded_eps = getattr(ds, "episodes", None)
                    if loaded_eps is not None:
                        loaded_eps = [int(x) for x in loaded_eps]
                        if set(loaded_eps) == set(base_eps):
                            continue
                except Exception:
                    pass

            # Prefer metadata-based episode ranges to avoid scanning full HF columns.
            ep2range = None
            all_eps: list[int] | None = None
            try:
                meta = getattr(ds, "meta", None)
                if meta is not None:
                    # If this dataset was loaded from an explicit subset of episodes, build ranges in the current
                    # hf_dataset index space using meta lengths + `ds.episodes` order (fast).
                    ep2range, all_eps = _try_build_ep2range_from_meta_for_loaded_subset(ds)
                    if ep2range is None or all_eps is None:
                        ep2range = _build_ep2range_from_meta(meta)
                        all_eps = sorted(ep2range.keys())
                        # Guard: if the on-disk HF cache was created from a subset of episodes previously,
                        # meta-based offsets may not match the current hf_dataset index space.
                        hf_ds = getattr(ds, "hf_dataset", None)
                        if hf_ds is not None:
                            try:
                                meta_total = max((e for (_, e) in ep2range.values()), default=0)
                                if int(len(hf_ds)) != int(meta_total) and meta_total > 0:
                                    ep2range = None
                                    all_eps = None
                            except Exception:
                                pass
            except Exception:
                ep2range = None
                all_eps = None

            if ep2range is None or all_eps is None:
                # Fallback: slower; materializes episode_index column.
                try:
                    ep_ids, ep2range2, _ = build_ep_ranges_from_hf(ds.hf_dataset, ep_col="episode_index")
                    all_eps = [int(x) for x in ep_ids]
                    ep2range = {int(k): (int(v[0]), int(v[1])) for k, v in ep2range2.items()}
                except Exception as e:
                    print(f"[warn] failed to build episode ranges for repo_id={repo_id}: {e}")
                    continue

            if base_eps is not None:
                base_set = set(int(x) for x in base_eps)
                available_eps = [int(e) for e in all_eps if int(e) in base_set]
            else:
                available_eps = all_eps
            if not available_eps:
                continue

            if frac < 1.0:
                plan_source_identity = getattr(
                    cfg.selection,
                    "_dataset_plan_source_identity",
                    None,
                )
                if plan_source_identity:
                    chosen_eps = sample_scoped_episode_ids(
                        available_eps,
                        fraction=frac,
                        seed=base_seed,
                        canonical_source_identity=str(plan_source_identity),
                        repo_id=repo_id,
                    )
                else:
                    chosen_eps = sample_episode_ids(available_eps, fraction=frac, seed=seed)
            else:
                chosen_eps = available_eps if base_eps is not None else None
            if chosen_eps is not None:
                chosen_eps = sorted(set(int(x) for x in chosen_eps))

            # Apply in adapter-native way when supported (e.g., Droid/XVLA/UMI/Bridgev2),
            # otherwise use a RangeSubset in full hf_dataset index space.
            if chosen_eps is None:
                if hasattr(ds, "set_episode_subset"):
                    try:
                        ds.set_episode_subset(None)
                    except Exception:
                        pass
                continue

            if hasattr(ds, "set_episode_subset"):
                ds.set_episode_subset(chosen_eps)
                continue

            ranges = _ranges_from_episode_ids(ep2range, chosen_eps)
            # Legacy adapters implement "weight" by random sampling from the full dataset inside __getitem__.
            # When we subset via RangeSubset, that internal resampling would ignore the subset; disable it and
            # re-apply the semantics via a wrapper that resamples from the subset.
            weight_val = getattr(ds, "weight", None)
            if weight_val is not None:
                try:
                    ds.weight = None
                except Exception:
                    pass

            subset = RangeSubset(ds, ranges or [])
            if weight_val is not None:
                subset = WeightedResample(subset, float(weight_val))
            self._datasets[i] = subset
        self._refresh_cumulative_sizes()
            
    def __len__(self):
        if not hasattr(self, "cumulative_sizes"):
            self._refresh_cumulative_sizes()
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        self._refresh_cumulative_sizes()
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")

        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        ds = self._datasets[dataset_idx]
        item = ds[sample_idx]
        item = self._attach_sample_metadata(item, dataset=ds, sample_idx=sample_idx)
        if self.disable_lang:
            item["task"] = ""
        repo_id = getattr(ds, "repo_id", None)
        item = self._ensure_action_dim(item, repo_id=repo_id)
        # Skip Multi-level normalization when the sub-dataset already normalized
        # (enable_normalization=True). This avoids double-normalization while
        # keeping eval (unnormalize_gt_action via processor) working correctly
        # — the processor uses stats_global which is set by update_stats_global().
        _leaf = self._unwrap_leaf_dataset(ds)
        if not getattr(_leaf, "_enable_normalization", False):
            item = self.post_process(item, repo_id=repo_id)
        # Attach identifiers for per-robot norm/debugging (non-tensor fields are safe for trainer).
        try:
            item["repo_id"] = self._norm_repo_id(repo_id)
            item["robot_name"] = self.get_robot_name_for_index(idx)
            item["dataset_mlp_name"] = self.get_dataset_mlp_name_for_index(idx)
        except Exception:
            pass
        return item

    def get_item_without_video(self, idx: int) -> dict[str, torch.Tensor]:
        """Same as ``__getitem__`` but temporarily disables video decoding.

        The caller can then decode the required frames in a single query.
        """
        self._refresh_cumulative_sizes()
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")

        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        ds = self._datasets[dataset_idx]

        # Temporarily disable video loading on the leaf dataset.
        leaf = self._unwrap_leaf_dataset(ds)
        saved_video_keys = list(getattr(leaf, "select_video_keys", None) or [])
        saved_feature_keys = list(getattr(leaf, "select_feature_keys", None) or [])
        saved_action_is_pad_keys = list(getattr(leaf, "select_action_is_pad_keys", None) or [])
        saved_state_keys = list(getattr(leaf, "select_state_keys", None) or [])
        select_state_keys = list(getattr(leaf, "select_state_keys", None) or [])
        state_input_keys = list(getattr(getattr(leaf, "config", None), "state_input_keys", None) or [])
        select_action_keys = list(getattr(leaf, "select_action_keys", None) or [])
        try:
            leaf.select_video_keys = []
            merged_state_keys = list(dict.fromkeys(select_state_keys + state_input_keys))
            leaf.select_state_keys = merged_state_keys
            leaf.select_feature_keys = list(dict.fromkeys(merged_state_keys + select_action_keys))
            leaf.select_action_is_pad_keys = [f"{key}_is_pad" for key in select_action_keys]
            item = ds[sample_idx]
        finally:
            leaf.select_video_keys = saved_video_keys
            leaf.select_feature_keys = saved_feature_keys
            leaf.select_action_is_pad_keys = saved_action_is_pad_keys
            leaf.select_state_keys = saved_state_keys

        item = self._attach_sample_metadata(item, dataset=ds, sample_idx=sample_idx)
        if self.disable_lang:
            item["task"] = ""
        repo_id = getattr(ds, "repo_id", None)
        item = self._ensure_action_dim(item, repo_id=repo_id)
        _leaf = self._unwrap_leaf_dataset(ds)
        if not getattr(_leaf, "_enable_normalization", False):
            item = self.post_process(item, repo_id=repo_id)
        try:
            item["repo_id"] = self._norm_repo_id(repo_id)
            item["robot_name"] = self.get_robot_name_for_index(idx)
            item["dataset_mlp_name"] = self.get_dataset_mlp_name_for_index(idx)
        except Exception:
            pass
        return item
    
    def get_action_only(self, idx: int, *, chunk_size: int | None = None):
        self._refresh_cumulative_sizes()
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds.")

        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        lerobot_dataset = self._datasets[dataset_idx]
        if chunk_size is None:
            action = lerobot_dataset.get_action_only(sample_idx)
        else:
            cs = int(chunk_size)
            if cs <= 0:
                raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
            keys = list(getattr(lerobot_dataset, "select_action_keys", None) or [])
            if not keys:
                keys = ["action"]
            delta_indices = {k: list(range(0, cs)) for k in keys}
            action = lerobot_dataset.get_action_only(sample_idx, delta_indices=delta_indices)
        if action is None:
            return None
        repo_id = getattr(lerobot_dataset, "repo_id", None)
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

    def get_action_only_with_meta(self, idx: int, *, chunk_size: int | None = None):
        action = self.get_action_only(idx, chunk_size=chunk_size)
        if action is None:
            return None
        robot_name = self.get_robot_name_for_index(idx)
        repo_id = self.get_repo_id_for_index(idx)
        if isinstance(action, dict):
            out = dict(action)
        elif isinstance(action, (tuple, list)) and len(action) >= 1:
            out = {"action": action[0]}
            if len(action) >= 2:
                out["is_pad"] = action[1]
                out["action_is_pad"] = action[1]
            if len(action) >= 3:
                out["action_dim_mask"] = action[2]
        else:
            out = {"action": action}
        out["robot_name"] = robot_name
        out["repo_id"] = repo_id
        out["dataset_mlp_name"] = self.get_dataset_mlp_name_for_index(idx)
        return out

    def post_process(self, item: dict[str, torch.Tensor], *, repo_id: str | None = None) -> dict[str, torch.Tensor]:
        """unify video keys across datasets."""
        norm_repo_id = self._norm_repo_id(repo_id)
        robot_name = item.get('robot_name') or (self._repo_id_to_robot_name.get(norm_repo_id) if norm_repo_id else None)

        def _zero_inactive_action_dims(sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            action = sample.get("action", None)
            mask = sample.get("action_dim_mask", None)
            if not torch.is_tensor(action) or mask is None:
                return sample
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=action.device).reshape(-1)
            action_dim = int(action.shape[-1])
            if int(mask_t.numel()) < action_dim:
                pad = torch.zeros((action_dim - int(mask_t.numel()),), dtype=torch.bool, device=action.device)
                mask_t = torch.cat([mask_t, pad], dim=0)
            elif int(mask_t.numel()) > action_dim:
                mask_t = mask_t[:action_dim]
            sample["action"] = action * mask_t.to(dtype=action.dtype).view(*([1] * (action.ndim - 1)), action_dim)
            return sample

        # breakpoint()
        action = item.get("action", None)
        qrange = None
        if robot_name and robot_name in self.qrange_by_robot:
            qrange = self.qrange_by_robot.get(robot_name)
        elif self.qrange_global is not None:
            qrange = self.qrange_global

        if bool(getattr(self, "_use_qrange", False)) and qrange is not None and torch.is_tensor(action):
            q_low, q_high = qrange
            q_low_t = torch.as_tensor(q_low, dtype=action.dtype, device=action.device)
            q_high_t = torch.as_tensor(q_high, dtype=action.dtype, device=action.device)
            if q_low_t.numel() == int(action.shape[-1]) and q_high_t.numel() == int(action.shape[-1]):
                squeeze_back = False
                if action.ndim == 1:
                    action = action.unsqueeze(0)
                    squeeze_back = True
                q_low_t = q_low_t.view(1, -1)
                q_high_t = q_high_t.view(1, -1)
                denom = torch.clamp(q_high_t - q_low_t, min=1e-12)
                action = (action - q_low_t) / denom
                action = action * 2 - 1
                # action = action.clamp(0.0, 1.0)

                invert = False
                if robot_name in self.gripper_invert_by_robot:
                    invert = bool(self.gripper_invert_by_robot.get(robot_name))
                elif "global" in self.gripper_invert_by_robot:
                    invert = bool(self.gripper_invert_by_robot.get("global"))
                if invert:
                    indices = self.gripper_indices_by_robot.get(robot_name)
                    if not indices and "global" in self.gripper_indices_by_robot:
                        indices = self.gripper_indices_by_robot.get("global")
                    if not indices:
                        indices = [6, 13]
                    mask = item.get("action_dim_mask", None)
                    if mask is not None and torch.is_tensor(mask):
                        m = mask.to(torch.bool).reshape(-1)
                        indices = [int(i) for i in indices if int(i) < int(m.numel()) and bool(m[int(i)])]
                    else:
                        indices = [int(i) for i in indices if int(i) < int(action.shape[-1])]
                    if indices:
                        action[..., indices] = -action[..., indices]

                if squeeze_back:
                    action = action.squeeze(0)
                item["action"] = action
                return _zero_inactive_action_dims(item)

        normalizer = self.normalizer
        scoped_norm = getattr(self, '_scoped_norm_artifact', None)
        if scoped_norm is not None:
            from humaniom.data.action.norm_groups import scoped_robot_statistics

            dataset_id, stats = scoped_robot_statistics(scoped_norm,
                robot_name=robot_name, source_yaml=item.get('_norm_source_yaml'))
            key = dataset_id, robot_name
            if key not in self._scoped_action_normalizers:
                mean = np.asarray(stats['mean'], dtype=np.float32)
                std = np.asarray(stats['std'], dtype=np.float32)
                std = np.where(np.abs(std) <= 1e-8, 1., std)
                features = {'action': PolicyFeature(type=FeatureType('ACTION'), shape=(self.action_dim,))}
                self._scoped_action_normalizers[key] = Normalize(features,
                    {'ACTION': NormalizationMode.MEAN_STD}, {'action': {'mean': mean, 'std': std}})
            normalizer = self._scoped_action_normalizers[key]
        elif self.normalizer_by_robot:
            if robot_name and robot_name in self.normalizer_by_robot:
                normalizer = self.normalizer_by_robot[robot_name]
        item = normalizer(item)
        if "action_component_mask" in item:
            item["action"] = item["action"].masked_fill(~item["action_component_mask"], 0)
        return _zero_inactive_action_dims(item)

    def set_normalization(self, state_mode: str | NormalizationMode | None = None):
        """Set normalization mode for the merged fixed-size action feature.

        Note: when `state_mode` is None, we default to `self.state_mode` (set in __init__).
        """
        if state_mode is None:
            state_mode = getattr(self, "state_mode", None) or "MEAN_STD"
        self._use_qrange = self._is_qrange_mode(state_mode)
        state_mode_norm = state_mode
        mode = self._state_mode_key(state_mode)
        if mode in {"q01_q99", "q01q99", "quantile", "percentile", "qnorm", "q_norm", "q-norm"}:
            state_mode_norm = "MIN_MAX"
        elif mode in {"min_max", "minmax"}:
            action_stat = self.stats_global.get("action", {})
            if not (isinstance(action_stat, dict) and "min" in action_stat and "max" in action_stat):
                state_mode_norm = "MEAN_STD"
            else:
                state_mode_norm = "MIN_MAX"
        features = {"action": PolicyFeature(type=FeatureType("ACTION"), shape=(int(self.action_dim),))}
        mapping = {"ACTION": NormalizationMode(state_mode_norm)}
        self.normalizer = Normalize(features, mapping, self.stats_global)
        self.normalizer_by_robot = {}
        for robot_name, stats in (self.stats_by_robot or {}).items():
            try:
                if isinstance(state_mode, str) and state_mode.strip().lower() in {"min_max", "minmax"}:
                    action_stat = stats.get("action", stats)
                    if not (isinstance(action_stat, dict) and "min" in action_stat and "max" in action_stat):
                        continue
                self.normalizer_by_robot[str(robot_name)] = Normalize(features, mapping, stats)
            except Exception:
                continue
    
    @property
    def _features(self) -> datasets.Features:
        features = {}
        for dataset in self._datasets:
            repo_id_suffix = dataset.repo_id.replace("/", ".")
            features[repo_id_suffix] = dataset._features
        return features

    @property
    def _stats(self) -> datasets.Features:
        stats = {}
        for dataset in self._datasets:
            repo_id_suffix = dataset.repo_id.replace("/", ".")
            stats[repo_id_suffix] = dataset._stats
        return stats
    
    def action_stats_to_ndarray(self, dtype=np.float32):
        self.stats_global["action"]["mean"] = np.asarray(self.stats_global["action"]["mean"], dtype=dtype)
        self.stats_global["action"]["std"]  = np.asarray(self.stats_global["action"]["std"],  dtype=dtype)
        if "min" in self.stats_global["action"] and "max" in self.stats_global["action"]:
            self.stats_global["action"]["min"] = np.asarray(self.stats_global["action"]["min"], dtype=dtype)
            self.stats_global["action"]["max"] = np.asarray(self.stats_global["action"]["max"], dtype=dtype)
        if "q_low" in self.stats_global["action"] and "q_high" in self.stats_global["action"]:
            self.stats_global["action"]["q_low"] = np.asarray(self.stats_global["action"]["q_low"], dtype=dtype)
            self.stats_global["action"]["q_high"] = np.asarray(self.stats_global["action"]["q_high"], dtype=dtype)
        for _, stats in (self.stats_by_robot or {}).items():
            try:
                stats["action"]["mean"] = np.asarray(stats["action"]["mean"], dtype=dtype)
                stats["action"]["std"] = np.asarray(stats["action"]["std"], dtype=dtype)
                if "min" in stats["action"] and "max" in stats["action"]:
                    stats["action"]["min"] = np.asarray(stats["action"]["min"], dtype=dtype)
                    stats["action"]["max"] = np.asarray(stats["action"]["max"], dtype=dtype)
                if "q_low" in stats["action"] and "q_high" in stats["action"]:
                    stats["action"]["q_low"] = np.asarray(stats["action"]["q_low"], dtype=dtype)
                    stats["action"]["q_high"] = np.asarray(stats["action"]["q_high"], dtype=dtype)
            except Exception:
                continue

    def _refresh_qranges(self) -> None:
        self.qrange_global = None
        self.qrange_by_robot = {}
        try:
            action_stat = self.stats_global.get("action", {})
            if "q_low" in action_stat and "q_high" in action_stat:
                self.qrange_global = (action_stat["q_low"], action_stat["q_high"])
        except Exception:
            self.qrange_global = None
        for robot_name, stat in (self.stats_by_robot or {}).items():
            try:
                inner = stat.get("action", stat)
                if "q_low" in inner and "q_high" in inner:
                    self.qrange_by_robot[str(robot_name)] = (inner["q_low"], inner["q_high"])
            except Exception:
                continue

    # @property
    def update_stats_global(self, new_norm) -> datasets.Features:
        from humaniom.data.action.norm_groups import action_statistics, validate_scoped_robot_statistics

        self._scoped_norm_artifact = None
        self._scoped_action_normalizers = {}
        if isinstance(new_norm, dict) and (new_norm.get('norm_grouping') or {}).get('scope') in (
                'dataset_robot', 'dataset_body_end_effector'):
            validate_scoped_robot_statistics(new_norm, dimension=int(self.action_dim))
            if self._state_mode_key(self.state_mode) != 'mean_std':
                raise ValueError('Dataset/robot scoped normalization currently requires mean_std')
            self._scoped_norm_artifact = new_norm

        def _coerce_stat_vector(values, *, target_dim: int) -> list[float]:
            try:
                vector = torch.as_tensor(values, dtype=torch.float32)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError(f"normalization action stat dim mismatch: expected {target_dim} values") from exc
            if vector.shape != (target_dim,):
                raise ValueError(
                    f"normalization action stat dim mismatch: got {tuple(vector.shape)}, expected ({target_dim},)"
                )
            return vector.tolist()

        def _sanitize_std_vector(values: list[float], *, eps: float = 1e-8) -> list[float]:
            std = torch.as_tensor(values, dtype=torch.float32).clone()
            bad = (~torch.isfinite(std)) | (std.abs() <= float(eps))
            if bool(bad.any().item()):
                std[bad] = 1.0
            return std.tolist()

        def _coerce_action_stat(stat: dict | None, *, target_dim: int) -> dict | None:
            if not isinstance(stat, dict):
                return None

            if "mean" not in stat or "std" not in stat:
                return None

            out = {
                "mean": _coerce_stat_vector(stat.get("mean"), target_dim=target_dim),
                "std": _coerce_stat_vector(stat.get("std"), target_dim=target_dim),
            }
            out["std"] = _sanitize_std_vector(out["std"])
            if "min" in stat and "max" in stat:
                out["min"] = _coerce_stat_vector(stat.get("min"), target_dim=target_dim)
                out["max"] = _coerce_stat_vector(stat.get("max"), target_dim=target_dim)
            if "q_low" in stat and "q_high" in stat:
                out["q_low"] = _coerce_stat_vector(stat.get("q_low"), target_dim=target_dim)
                out["q_high"] = _coerce_stat_vector(stat.get("q_high"), target_dim=target_dim)
            return out

        global_stat = action_statistics(new_norm)
        by_robot = new_norm.get("by_robot")
        if by_robot is not None and not isinstance(by_robot, dict):
            raise ValueError("Expected a by_robot statistics mapping")

        target_dim = int(getattr(self, "action_dim", self.action_layout.dim) or self.action_layout.dim)

        stats_by_robot: dict[str, dict] = {}
        if isinstance(by_robot, dict):
            for robot_name, stat in by_robot.items():
                stat_use = action_statistics(stat)
                stat_use = _coerce_action_stat(stat_use, target_dim=target_dim)
                if stat_use is None:
                    raise ValueError(f"Invalid action stats for robot {robot_name!r}")
                entry = {"mean": stat_use["mean"], "std": stat_use["std"]}
                if "min" in stat_use and "max" in stat_use:
                    entry["min"] = stat_use["min"]
                    entry["max"] = stat_use["max"]
                if "q_low" in stat_use and "q_high" in stat_use:
                    entry["q_low"] = stat_use["q_low"]
                    entry["q_high"] = stat_use["q_high"]
                stats_by_robot[str(robot_name)] = {"action": entry}
        self.stats_by_robot = stats_by_robot

        global_stat = _coerce_action_stat(global_stat, target_dim=target_dim)
        if not isinstance(global_stat, dict) or "mean" not in global_stat or "std" not in global_stat:
            raise ValueError(
                f"Invalid norm dict for action stats: keys={list(new_norm.keys()) if isinstance(new_norm, dict) else type(new_norm)}"
            )

        entry = {"mean": global_stat["mean"], "std": global_stat["std"]}
        if "min" in global_stat and "max" in global_stat:
            entry["min"] = global_stat["min"]
            entry["max"] = global_stat["max"]
        if "q_low" in global_stat and "q_high" in global_stat:
            entry["q_low"] = global_stat["q_low"]
            entry["q_high"] = global_stat["q_high"]
        self.stats_global = {"action": entry}

        self.action_stats_to_ndarray()
        self._refresh_qranges()


    @property
    def configuration(self) -> dict:
        stats_by_robot = {}
        for robot_name, stat in (self.stats_by_robot or {}).items():
            try:
                stats_by_robot[str(robot_name)] = serialize_dict(stat)
            except Exception:
                continue
        return {
            "features": {"action": PolicyFeature(type=FeatureType("ACTION"), shape=(int(self.action_dim),))},
            "stats": serialize_dict(self.stats_global),
            "by_robot": stats_by_robot,
            "state_mode": self.state_mode,
            "max_action_dim": int(self.action_dim),
            "action_layout": str(self.action_layout.name),
            "select_video_keys": self._select_video_keys,
            "select_state_keys": self._select_state_keys,
            "select_action_keys": self._select_action_keys,
            "repo_id_to_robot_name": dict(self._repo_id_to_robot_name),
            "gripper_invert_by_robot": dict(self.gripper_invert_by_robot),
            "gripper_indices_by_robot": dict(self.gripper_indices_by_robot),
        }
