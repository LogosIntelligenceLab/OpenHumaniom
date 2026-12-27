"""Dataset item assembly helpers for lazy LeRobot."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


class LazyLeRobotItemOpsMixin:
    """Dataset interface and item assembly helpers for ``LazyLeRobotDataset``."""

    def set_episode_subset(self, episode_ids: list[int] | None):
        """Rebuild internal episode index for a new episode subset."""
        if episode_ids is None:
            return
        ep_set = set(int(e) for e in episode_ids)
        self._episodes = [ep for ep in self._episodes if int(ep["episode_index"]) in ep_set]
        self.episodes = [int(ep["episode_index"]) for ep in self._episodes]
        self._ep_to_task = {k: v for k, v in self._ep_to_task.items() if k in ep_set}
        self._ep_to_task_index = {k: v for k, v in self._ep_to_task_index.items() if k in ep_set}
        self._ep_to_length = {k: v for k, v in self._ep_to_length.items() if k in ep_set}
        self._episode_keep_steps_by_id = {k: v for k, v in self._episode_keep_steps_by_id.items() if k in ep_set}
        if hasattr(self, "meta"):
            self.meta.episodes = self._episodes
        self._rebuild_episode_index()
        self._refresh_keep_steps_summary()

    @property
    def num_frames(self) -> int:
        return self._base_num_frames

    def __len__(self) -> int:
        if self.weight is not None:
            return int(self._base_num_frames * self.weight)
        return self._base_num_frames

    def get_episode_id(self, idx: int) -> int:
        ep_idx, _ = self._resolve_frame_index(idx % self._base_num_frames)
        return ep_idx

    def post_process(self, item: dict[str, Any]) -> dict[str, Any]:
        """Filter keys to match LeRobotDataset.post_process (no normalization).

        When an ``action_transform`` is active, it may have replaced raw action
        keys with unified ``action`` / ``action_is_pad`` / ``action_dim_mask``.
        We keep all of those plus video + state + task keys.
        """
        keep = set(self.select_video_keys + self.select_state_keys + ["task", "action_format"])
        keep.update({"episode_index", "frame_index", "_dataset_index", "task_index", "timestamp"})
        keep.add("_canonical_state")
        # Always keep unified action keys if present (produced by action_transform).
        for k in ("action", "action_is_pad", "action_dim_mask", "action_component_mask"):
            if k in item:
                keep.add(k)
        # Also keep per-key action outputs (default path, no transform).
        for k in self.select_action_keys + self.select_action_is_pad_keys:
            if k in item:
                keep.add(k)
        return {k: item[k] for k in keep if k in item}

    def _transform_requires_state_sequence(self) -> bool:
        from humaniom.data.action.transforms import (
            get_action_transform_metadata,
        )

        return get_action_transform_metadata(
            self.action_transform
        ).requires_state_sequence

    def _transform_required_state_keys(self) -> tuple[str, ...]:
        from humaniom.data.action.transforms import (
            get_action_transform_metadata,
        )

        return get_action_transform_metadata(
            self.action_transform
        ).required_state_keys

    def _load_temporal_chunk(
        self,
        item: dict[str, Any],
        arrays: dict[str, np.ndarray],
        *,
        key: str,
        frame_idx: int,
        ep_length: int,
        ep_idx: int,
    ) -> None:
        arr = arrays.get(key)
        if arr is None:
            return

        raw_indices = self._compact_frame_indices(ep_idx, frame_idx, self.chunk_size)
        chunk = arr[raw_indices]
        if chunk.ndim == 1:
            chunk = chunk.reshape(-1, 1)

        item[key] = torch.from_numpy(chunk.copy()).float()

        valid_len = min(self.chunk_size, max(ep_length - frame_idx, 0))
        is_pad = np.zeros(self.chunk_size, dtype=np.bool_)
        is_pad[valid_len:] = True
        item[f"{key}_is_pad"] = torch.from_numpy(is_pad)

    def _apply_action_transform(self, item: dict[str, Any]) -> dict[str, Any]:
        if self.action_transform is None:
            return item
        item = self.action_transform(item)
        extension = getattr(self, "_hand_joint_action", None)
        if extension is not None:
            from humaniom.data.action.hand_joints import apply_hand_joint_action

            item = apply_hand_joint_action(self, item, extension)
        return item
