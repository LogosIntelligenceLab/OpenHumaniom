# Copyright 2025 Humaniom Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lazy LeRobot v2 dataset: init reads only metadata, __getitem__ decodes on demand.

Drop-in replacement for LeRobotDataset (tag=None) within MultiLeRobotDataset.
Controlled by ``--lazy-data True`` CLI flag.  Default off — no impact on existing flows.

Video decode uses a configurable fresh VideoReader per call (no caching, no fd accumulation):
  - default ``decord.VideoReader(path, height=h, width=w, num_threads=1)``
  - optional ``video_reader.PyVideoReader(path, target_height=h, target_width=w)``
  - ``vr.get_batch(indices)`` + ``torch.from_numpy()``
Parquet data is loaded on-demand with an LRU cache controlled by
``HUMANIOM_LAZY_PARQUET_CACHE_SIZE``.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from humaniom.data.storage.errors import MissingEpisodeAssetError, episode_asset_recovery_enabled
from humaniom.data.vision.errors import VideoDecodeSampleError
from torch.utils.data import Dataset
from humaniom.utils.env import get_project_env

from humaniom.data.storage.keep_steps import load_keep_steps_sidecar
from humaniom.data.text.episode import episode_task
from .hf_proxy import _HfDatasetProxy, _LazyMeta
from .index import LazyLeRobotIndexMixin
from .io import LazyLeRobotIOMixin
from .item_ops import LazyLeRobotItemOpsMixin
from .keep_steps import LazyLeRobotKeepStepsMixin
from .parquet import LazyLeRobotParquetMixin
from .runtime import (
    _Profiler,
    _env_flag,
    _normalize_lazy_video_backend,
    _parse_video_reader_with_fallback,
)
from .text import LazyLeRobotTextMixin


# ---------------------------------------------------------------------------
# LazyLeRobotDataset
# ---------------------------------------------------------------------------

class LazyLeRobotDataset(
    LazyLeRobotTextMixin,
    LazyLeRobotParquetMixin,
    LazyLeRobotIndexMixin,
    LazyLeRobotItemOpsMixin,
    LazyLeRobotIOMixin,
    LazyLeRobotKeepStepsMixin,
    Dataset,
):
    """LeRobot v2 dataset with lazy per-sample IO (parquet + decord).

    *init* reads only JSON/JSONL metadata (< 1 s).  Parquet files are pre-loaded into numpy
    arrays (typically < 100 MB total).  Video frames are decoded on-demand via *decord*.

    Video decoding uses a worker-safe per-sample path:
      - Fresh ``decord.VideoReader(path, height=h, width=w, num_threads=1)`` per call
      - ``vr.get_batch([idx])`` + ``asnumpy()`` + ``torch.from_numpy()``
      - No VR caching (avoids fd exhaustion with 16 workers x 864 videos)
      - No ``decord.bridge.set_bridge("torch")`` (avoids GIL contention in workers)

    The returned dict is wire-compatible with the existing ``LeRobotDataset.__getitem__`` output
    so that ``MultiLeRobotDataset`` can consume it without changes.
    """

    source_store = None

    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        episodes: list[int] | None = None,
        image_transforms: Callable | None = None,
        chunk_size: int = 32,
        select_video_keys: list[str] | None = None,
        select_state_keys: list[str] | None = None,
        select_action_keys: list[str] | None = None,
        split: str | None = None,
        weight: float | None = None,
        target_image_size: int | tuple[int, int] | None = None,
        action_transform: Callable[[dict], dict] | None = None,
        action_chunk_extra: int = 0,
        multi_text_training: bool = False,
        keep_steps_path: str | os.PathLike[str] | None = None,
        filter_static_steps: bool = False,
        static_filter_key: str = "action",
        static_filter_eps: float = 1e-4,
        video_backend: str | None = None,
        source_store=None,
        strict_sample_errors: bool | None = None,
    ):
        super().__init__()
        self.repo_id = repo_id
        self.root = Path(root)
        self.source_store = source_store
        self._requested_episodes = episodes
        if strict_sample_errors is not None:
            self.strict_sample_errors = strict_sample_errors
        self.image_transforms = image_transforms
        self.chunk_size = chunk_size
        self.split = split
        self.weight = weight
        self.action_transform = action_transform
        self.action_chunk_extra = int(action_chunk_extra)
        self.multi_text_training = bool(multi_text_training)
        self.filter_static_steps = bool(filter_static_steps)
        self.static_filter_key = str(static_filter_key or "action").strip().lower()
        self.static_filter_eps = float(static_filter_eps)
        self._video_backend = _normalize_lazy_video_backend(
            video_backend if video_backend is not None else get_project_env("LAZY_VIDEO_BACKEND", "decord")
        )
        if any(get_project_env(key) for key in ("LAZY_VIDEO_FRAME_ARCHIVE", "TRAINING_MEDIA_INDEX")):
            raise ValueError("Legacy video substitutions are unsupported. Use the source videos in the manifest.")
        self._video_reader_with_fallback = _parse_video_reader_with_fallback(
            get_project_env("LAZY_VIDEO_READER_WITH_FALLBACK", "auto")
        )
        self._use_virtual_frame_map = _env_flag("LAZY_USE_VIRTUAL_FRAME_MAP", True)
        self._validate_files_on_init = _env_flag("LAZY_VALIDATE_FILES_ON_INIT", False)
        self._bad_episode_ids: set[int] = set()
        self._bad_video_paths: set[str] = set()
        self._bad_parquet_paths: set[str] = set()
        # Decode-side self-healing knobs. These are worker-local and are meant
        # to reduce long-run decord/ffmpeg instability without changing sample semantics.
        self._decode_failure_streak: int = 0
        self._decode_fail_sleep_s: float = float(get_project_env("LAZY_DECODE_FAIL_SLEEP_S", "0.0") or 0.0)
        self._decode_fail_sleep_max_s: float = float(
            get_project_env(
                "LAZY_DECODE_FAIL_SLEEP_MAX_S",
                str(max(self._decode_fail_sleep_s, 0.0)),
            )
            or max(self._decode_fail_sleep_s, 0.0)
        )
        self._decode_fail_backoff: bool = _env_flag("LAZY_DECODE_FAIL_BACKOFF", True)
        self._decode_gc_on_fail: bool = _env_flag("LAZY_DECODE_GC_ON_FAIL", True)
        self._decode_malloc_trim_on_fail: bool = _env_flag("LAZY_DECODE_MALLOC_TRIM_ON_FAIL", True)
        self._decode_clear_parquet_cache_on_fail: bool = _env_flag("LAZY_DECODE_CLEAR_PARQUET_CACHE_ON_FAIL", False)
        self._decode_backend: str = str(
            get_project_env("LAZY_DECODE_BACKEND", "thread") or "thread"
        ).strip().lower()
        if self._decode_backend in {"proc", "subproc"}:
            self._decode_backend = "process"
        if self._decode_backend not in {"thread", "process"}:
            raise ValueError(
                f"Unsupported HUMANIOM_LAZY_DECODE_BACKEND={self._decode_backend!r}; "
                "expected thread or process."
            )
        self._decode_ipc_timeout_s: float = float(
            get_project_env("LAZY_DECODE_IPC_TIMEOUT", "10.0") or 10.0
        )
        self._decode_process_client = None
        self._keep_steps_path = Path(keep_steps_path).expanduser() if keep_steps_path and self.filter_static_steps else None
        self._episode_keep_steps_by_id: dict[int, np.ndarray] = {}
        self._raw_ep_to_length: dict[int, int] = {}
        # ---- read meta/info.json ----
        info = self._read_source_info()
        self._fps = float(info["fps"])
        self._chunks_size = int(info.get("chunks_size", 1000))
        self._data_path_tpl = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
        self._video_path_tpl = info.get("video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
        self._features: dict[str, dict] = info.get("features", {})

        # ---- read meta/tasks.jsonl ----
        tasks_map = self._read_source_tasks()
        self._tasks = tasks_map

        # ---- read meta/episodes.jsonl ----
        raw_episodes = self._read_source_episodes()

        # ---- video keys (needed early for file existence check) ----
        video_keys_from_features = [k for k, v in self._features.items() if v.get("dtype") == "video"]
        self._all_video_feature_keys = list(video_keys_from_features)

        # ---- feature keys ----
        self.select_video_keys = list(video_keys_from_features) if select_video_keys is None else list(select_video_keys)
        self.select_state_keys = (
            [k for k in self._features if k.startswith("observation.state")]
            if select_state_keys is None
            else list(select_state_keys)
        )
        self.select_action_keys = (
            [
                k for k in self._features if k.startswith("action")
                and not k.endswith("_is_pad")
                and self._features[k].get("dtype") != "video"
            ]
            if select_action_keys is None
            else list(select_action_keys)
        )
        self.select_feature_keys = self.select_video_keys + self.select_state_keys + self.select_action_keys
        self.select_action_is_pad_keys = [f"{k}_is_pad" for k in self.select_action_keys]

        selected_episodes = list(raw_episodes)

        # ---- filter episodes ----
        if episodes is not None:
            ep_set = set(int(e) for e in episodes)
            selected_episodes = [ep for ep in selected_episodes if int(ep["episode_index"]) in ep_set]

        if self._validate_files_on_init:
            # Legacy eager validation path. Useful for debugging bad conversions, but slow on huge repos.
            _valid_episodes: list[dict] = []
            _dropped: list[int] = []
            for ep in selected_episodes:
                ep_idx = int(ep["episode_index"])
                pq_path = self._parquet_path(ep_idx)
                if not pq_path.exists():
                    if getattr(self, "strict_sample_errors", False):
                        raise FileNotFoundError(f"Missing LeRobot episode data: {pq_path}")
                    _dropped.append(ep_idx)
                    continue
                _vid_ok = True
                for vk in self.select_video_keys[:1]:
                    vp = self._video_path(ep_idx, vk)
                    if not vp.exists():
                        if getattr(self, "strict_sample_errors", False):
                            raise FileNotFoundError(f"Missing LeRobot episode video: {vp}")
                        _vid_ok = False
                        break
                if not _vid_ok:
                    _dropped.append(ep_idx)
                    continue
                _valid_episodes.append(ep)
            if _dropped:
                _rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or ""
                print(
                    f"[rank{_rank}][LazyLeRobotDataset] repo_id={repo_id} "
                    f"dropped {len(_dropped)} episodes with missing files "
                    f"(e.g. {_dropped[:5]})"
                )
            selected_episodes = _valid_episodes

        selected_episode_ids = [int(ep["episode_index"]) for ep in selected_episodes]
        selected_raw_lengths = [int(ep.get("length") or ep.get("num_frames", 0)) for ep in selected_episodes]
        self._raw_ep_to_length = {
            int(ep["episode_index"]): int(length)
            for ep, length in zip(selected_episodes, selected_raw_lengths, strict=False)
        }

        if self.filter_static_steps and self._keep_steps_path is None:
            self._keep_steps_path = self._default_keep_steps_path(selected_episode_ids)

        if self._keep_steps_path:
            loaded_keep_steps = load_keep_steps_sidecar(self._keep_steps_path, selected_raw_lengths)
            if loaded_keep_steps is None and self.filter_static_steps:
                loaded_keep_steps = self._build_and_save_keep_steps(selected_episodes, selected_raw_lengths)
            if loaded_keep_steps is None:
                raise ValueError(
                    f"Failed to load keep_steps sidecar for repo_id={repo_id}: {self._keep_steps_path}"
                )
            self._episode_keep_steps_by_id = {
                int(ep_idx): np.asarray(steps, dtype=np.int64)
                for ep_idx, steps in zip(selected_episode_ids, loaded_keep_steps, strict=False)
            }
        else:
            self._episode_keep_steps_by_id = {}

        self._episodes = []
        for ep in selected_episodes:
            cur = dict(ep)
            ep_idx = int(cur["episode_index"])
            raw_length = int(cur.get("length") or cur.get("num_frames", 0))
            keep_steps = self._episode_keep_steps_by_id.get(ep_idx)
            current_length = int(keep_steps.size) if keep_steps is not None else raw_length
            cur["length"] = current_length
            if "num_frames" in cur:
                cur["num_frames"] = current_length
            self._episodes.append(cur)

        self.episodes = [int(ep["episode_index"]) for ep in self._episodes]
        self._ep_to_multi_texts = self._load_episode_multi_texts(self.episodes)

        # Columns we actually need from parquet (skip index/timestamp/frame_index/video columns)
        self._parquet_columns = list(set(self.select_state_keys + self.select_action_keys))

        # ---- episode -> task string lookup ----
        self._ep_to_task: dict[int, str] = {}
        for ep in self._episodes:
            ep_idx = int(ep["episode_index"])
            tasks_list = self._ep_to_multi_texts.get(ep_idx) if self.multi_text_training else None
            self._ep_to_task[ep_idx] = tasks_list[0] if tasks_list else episode_task(ep, self._tasks)

        # ---- episode -> task_index lookup ----
        self._ep_to_task_index: dict[int, int] = {}
        task_str_to_idx = {v: k for k, v in self._tasks.items()}
        for ep in self._episodes:
            ep_idx = int(ep["episode_index"])
            task_str = self._ep_to_task.get(ep_idx, "")
            self._ep_to_task_index[ep_idx] = task_str_to_idx.get(task_str, 0)

        # ---- episode -> length lookup ----
        self._ep_to_length: dict[int, int] = {}
        for ep in self._episodes:
            self._ep_to_length[int(ep["episode_index"])] = int(ep.get("length") or ep.get("num_frames", 0))
        self._rebuild_episode_index()
        self._refresh_keep_steps_summary()

        # ---- lightweight meta object ----
        self.meta = _LazyMeta(
            fps=self._fps,
            features=self._features,
            video_keys=video_keys_from_features,
            episodes=self._episodes,
            tasks=self._tasks,
        )

        # ---- normalization (disabled; handled by --norm-path) ----
        self._enable_normalization = False
        self.normalizer = None

        # ---- hf_dataset proxy for WanVideoClipMixin compatibility ----
        self.hf_dataset = _HfDatasetProxy(self)

        # ---- Compute decord decode-time resize dimensions ----
        # Pass height/width to VideoReader so decode and resize are fused.
        self._decord_height: int | None = None
        self._decord_width: int | None = None

        if target_image_size is not None:
            if isinstance(target_image_size, int):
                target_image_size = (target_image_size, target_image_size)
            self._decord_height = int(target_image_size[0])
            self._decord_width = int(target_image_size[1])

        # ---- Parquet arrays: on-demand per-episode loading with LRU cache ----
        # Init only builds the empty cache; actual IO happens in __getitem__
        # on first access per episode, amortising startup across training steps.
        # LRU cap prevents unbounded memory growth when datasets have many episodes.
        # 128 episodes ≈ 128 * ~0.5MB ≈ 64MB per worker — safe for 4-8 workers.
        self._cache_max_size: int = int(get_project_env("LAZY_PARQUET_CACHE_SIZE", "128") or 128)
        self._all_arrays: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()

        # ---- Per-worker profiler ----
        self._prof = _Profiler(interval=500)

        _rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or ""
        _prefix = f"[rank{_rank}] " if _rank else ""
        resize_str = f"{self._decord_height}x{self._decord_width}" if self._decord_height else "off"
        keep_steps_str = "on" if self._episode_keep_steps_by_id else "off"
        keep_ratio_str = ""
        if self._keep_steps_summary is not None:
            raw_steps, kept_steps, keep_ratio = self._keep_steps_summary
            keep_ratio_str = f" raw={raw_steps} kept={kept_steps} ratio={keep_ratio:.3f}"
        print(
            f"{_prefix}[LazyLeRobotDataset] repo_id={repo_id} "
            f"episodes={len(self._episodes)} frames={self._base_num_frames} "
            f"parquet=on_demand "
            f"keep_steps={keep_steps_str}{keep_ratio_str} "
            f"virtual_frame_map={self._use_virtual_frame_map} "
            f"validate_files_on_init={self._validate_files_on_init} "
            f"multi_text={'on' if self.multi_text_training else 'off'} "
            f"video_backend={self._video_backend} "
            f"decode_resize={resize_str} "
            f"video_keys={self.select_video_keys} state_keys={self.select_state_keys} "
            f"action_keys={self.select_action_keys}"
        )

    def _read_source_info(self):
        """Allow source-owned metadata IO without copying dataset assembly."""
        if self.source_store is not None:
            return self.source_store.info
        return json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))

    def _read_source_tasks(self):
        if self.source_store is not None:
            return self.source_store.tasks
        path = self.root / "meta/tasks.jsonl"
        if not path.exists():
            return {}
        return {int(row["task_index"]): row["task"] for row in
                (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}

    def _read_source_episodes(self):
        if self.source_store is not None:
            return self.source_store.episodes(self._requested_episodes)
        path = self.root / "meta/episodes.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []

    def __getstate__(self):
        state = self.__dict__.copy()
        # The process-local registry owns this client, not the dataset.
        # Serialization must not interrupt other runtimes sharing it.
        state["_decode_process_client"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._decode_process_client = None

    def release_worker_state(self) -> None:
        """Release worker-local native and cache state before reader teardown."""
        # Route teardown only drops a borrowed reference. The worker registry
        # closes shared decoders; decode failures and request budgets recycle them.
        self._decode_process_client = None
        cache = getattr(self, "_all_arrays", None)
        if cache is not None:
            cache.clear()

    # ------------------------------------------------------------------
    # __getitem__
    # ------------------------------------------------------------------

    _MAX_RETRIES = 5

    def __getitem__(self, idx: int, delta_indices: dict | None = None) -> dict[str, Any]:
        for attempt in range(self._MAX_RETRIES):
            try:
                return self._getitem_impl(idx, delta_indices)
            except Exception as exc:  # noqa: BLE001
                if getattr(self, "strict_sample_errors", False):
                    raise
                if isinstance(exc, MissingEpisodeAssetError) and episode_asset_recovery_enabled():
                    raise
                import logging as _logging

                _logger = _logging.getLogger(__name__)
                _logger.warning(
                    "[LazyLeRobotDataset] __getitem__ failed (repo=%s idx=%d attempt=%d/%d): %s",
                    self.repo_id, idx, attempt + 1, self._MAX_RETRIES, exc,
                )
                # Fallback to a random different index
                idx = self._sample_base_index()
        # Last resort: still try, let exception propagate if all retries fail
        return self._getitem_impl(idx, delta_indices)

    def _getitem_impl(self, idx: int, delta_indices: dict | None = None) -> dict[str, Any]:
        t_start = time.monotonic()

        # Weight-based random resampling (same semantics as default.py)
        if self.weight is not None:
            idx = self._sample_base_index()

        ep_idx, frame_idx = self._resolve_frame_index(idx)
        raw_frame_idx = self._compact_to_raw_frame_index(ep_idx, frame_idx)
        if int(ep_idx) in self._bad_episode_ids:
            raise VideoDecodeSampleError(f"blacklisted bad episode: repo_id={self.repo_id} episode_index={int(ep_idx)}")

        # ---- parquet data (on-demand load + LRU cache) ----
        t0 = time.monotonic()
        arrays = self._load_episode_parquet(ep_idx)
        self._prof.tick("parquet", time.monotonic() - t0)

        item: dict[str, Any] = {}

        # ---- state keys ----
        t0 = time.monotonic()
        state_as_sequence = self._transform_requires_state_sequence()
        for k in self.select_state_keys:
            arr = arrays.get(k)
            if arr is None:
                continue
            if state_as_sequence:
                self._load_temporal_chunk(
                    item,
                    arrays,
                    key=k,
                    frame_idx=frame_idx,
                    ep_length=self._ep_to_length[ep_idx],
                    ep_idx=ep_idx,
                )
                continue
            val = arr[raw_frame_idx]
            val = np.atleast_1d(val).copy()
            item[k] = torch.from_numpy(val).float()
        self._prof.tick("state", time.monotonic() - t0)

        # ---- action chunk (vectorized numpy slice) ----
        t0 = time.monotonic()
        ep_length = self._ep_to_length[ep_idx]
        for k in self.select_action_keys:
            self._load_temporal_chunk(
                item,
                arrays,
                key=k,
                frame_idx=frame_idx,
                ep_length=ep_length,
                ep_idx=ep_idx,
            )
        self._prof.tick("action", time.monotonic() - t0)

        # ---- video frames (fresh VideoReader per call, without reader caching) ----
        t0 = time.monotonic()
        for cam_key in self.select_video_keys:
            item[cam_key] = self._decode_frame(ep_idx, cam_key, raw_frame_idx)
        self._prof.tick("video_decode", time.monotonic() - t0)

        # ---- apply image transforms ----
        t0 = time.monotonic()
        if self.image_transforms is not None:
            for cam_key in self.select_video_keys:
                item[cam_key] = self.image_transforms(item[cam_key], key=cam_key)
        self._prof.tick("img_tf", time.monotonic() - t0)

        # ---- scalar metadata ----
        item["task"] = self._episode_task_text(ep_idx)
        item["episode_index"] = ep_idx
        item["frame_index"] = frame_idx
        item["_dataset_index"] = idx
        item["task_index"] = self._ep_to_task_index.get(ep_idx, 0)
        item["timestamp"] = float(frame_idx) / self._fps

        self._prof.tick("total", time.monotonic() - t_start)

        # Worker ID for log disambiguation
        worker_info = torch.utils.data.get_worker_info()
        wid = str(worker_info.id) if worker_info else "main"
        self._prof.step(wid)

        # ---- per-tag action transform (e.g. robocoin absolute→delta) ----
        item = self._apply_action_transform(item)
        if state_as_sequence:
            for k in self.select_state_keys:
                val = item.get(k)
                if torch.is_tensor(val) and val.ndim >= 2 and int(val.shape[0]) > 0:
                    item[k] = val[0]

        return self.post_process(item)
    
    def get_action_only(self, idx: int, delta_indices=None) -> dict[str, Any]:
        """Return only the unified action tensor (no video/image/state decode).

        Compatible with MultiLeRobotDataset.get_action_only() dispatch.
        The ``delta_indices`` parameter is accepted for API compat but ignored —
        lazy datasets already use self.chunk_size for the action window.
        """
        # Weight-based random resampling (same semantics as _getitem_impl)
        if self.weight is not None:
            idx = self._sample_base_index()

        ep_idx, frame_idx = self._resolve_frame_index(idx)
        raw_frame_idx = self._compact_to_raw_frame_index(ep_idx, frame_idx)
        if int(ep_idx) in self._bad_episode_ids:
            raise VideoDecodeSampleError(f"blacklisted bad episode: repo_id={self.repo_id} episode_index={int(ep_idx)}")

        # Load parquet (action columns only, from LRU cache)
        arrays = self._load_episode_parquet(ep_idx)

        ep_length = self._ep_to_length[ep_idx]
        item: dict[str, Any] = {}
        if self._transform_requires_state_sequence():
            for k in self.select_state_keys:
                self._load_temporal_chunk(
                    item,
                    arrays,
                    key=k,
                    frame_idx=frame_idx,
                    ep_length=ep_length,
                    ep_idx=ep_idx,
                )
        else:
            for k in self._transform_required_state_keys():
                if k not in self.select_state_keys:
                    raise KeyError(
                        f"Action transform requires state key {k!r}, but it is "
                        f"not selected for repo_id={self.repo_id!r}"
                    )
                arr = arrays.get(k)
                if arr is None:
                    raise KeyError(
                        f"Action transform requires state key {k!r}, but it is "
                        f"missing for repo_id={self.repo_id!r}"
                    )
                value = np.atleast_1d(arr[raw_frame_idx]).copy()
                item[k] = torch.from_numpy(value).float()
        for k in self.select_action_keys:
            self._load_temporal_chunk(
                item,
                arrays,
                key=k,
                frame_idx=frame_idx,
                ep_length=ep_length,
                ep_idx=ep_idx,
            )

        # Episode-bound transforms need the same identity in norm-only reads.
        item["episode_index"] = ep_idx
        item["frame_index"] = frame_idx
        item = self._apply_action_transform(item)

        if "action" in item:
            out = {
                k: item[k]
                for k in ("action", "action_is_pad", "action_dim_mask", "action_component_mask", "action_format")
                if k in item
            }
            if "action_is_pad" in out:
                out["is_pad"] = out["action_is_pad"]
            return out
        return item
