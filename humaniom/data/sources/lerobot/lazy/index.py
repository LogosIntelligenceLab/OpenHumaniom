"""Episode index and compact-frame mapping helpers for lazy LeRobot."""

from __future__ import annotations

import bisect
import random

import numpy as np


class LazyLeRobotIndexMixin:
    """Episode/frame index helpers for ``LazyLeRobotDataset``."""

    def _rebuild_episode_index(self) -> None:
        self._episode_ids: list[int] = []
        self._episode_lengths: list[int] = []
        self._cumulative_lengths: list[int] = []
        total = 0
        for ep in self._episodes:
            ep_idx = int(ep["episode_index"])
            length = int(ep.get("length") or ep.get("num_frames", 0))
            if length <= 0:
                continue
            self._episode_ids.append(ep_idx)
            self._episode_lengths.append(length)
            total += length
            self._cumulative_lengths.append(total)
        self._base_num_frames = int(total)
        if not self._use_virtual_frame_map:
            self._frame_map: list[tuple[int, int]] = []
            for ep_idx, length in zip(self._episode_ids, self._episode_lengths, strict=False):
                for frame_idx in range(length):
                    self._frame_map.append((int(ep_idx), int(frame_idx)))
        else:
            self._frame_map = []

    def _resolve_frame_index(self, idx: int) -> tuple[int, int]:
        if self._base_num_frames <= 0:
            raise IndexError("dataset is empty")
        base_idx = int(idx)
        if base_idx < 0 or base_idx >= self._base_num_frames:
            raise IndexError(f"frame index out of range: {base_idx}")
        if not self._use_virtual_frame_map:
            return self._frame_map[base_idx]
        episode_pos = bisect.bisect_right(self._cumulative_lengths, base_idx)
        prev_total = 0 if episode_pos == 0 else int(self._cumulative_lengths[episode_pos - 1])
        frame_idx = int(base_idx - prev_total)
        ep_idx = int(self._episode_ids[episode_pos])
        return ep_idx, frame_idx

    def _keep_steps_for_episode(self, ep_idx: int) -> np.ndarray | None:
        return self._episode_keep_steps_by_id.get(int(ep_idx))

    def _compact_to_raw_frame_index(self, ep_idx: int, compact_idx: int) -> int:
        keep_steps = self._keep_steps_for_episode(int(ep_idx))
        compact_idx = int(compact_idx)
        if keep_steps is None:
            return compact_idx
        if compact_idx < 0 or compact_idx >= int(keep_steps.size):
            raise IndexError(
                f"compact frame index out of range: episode_index={int(ep_idx)} compact_frame_index={compact_idx}"
            )
        return int(keep_steps[compact_idx])

    def _compact_frame_indices(self, ep_idx: int, frame_idx: int, chunk_size: int) -> np.ndarray:
        ep_idx = int(ep_idx)
        frame_idx = int(frame_idx)
        chunk_size = int(chunk_size)
        if chunk_size <= 0:
            return np.zeros((0,), dtype=np.int64)

        ep_length = int(self._ep_to_length[ep_idx])
        if ep_length <= 0:
            raise IndexError(f"episode {ep_idx} is empty")
        if frame_idx < 0 or frame_idx >= ep_length:
            raise IndexError(f"frame index out of range: episode_index={ep_idx} frame_index={frame_idx}")

        keep_steps = self._keep_steps_for_episode(ep_idx)
        end = min(frame_idx + chunk_size, ep_length)
        if keep_steps is None:
            indices = np.arange(frame_idx, end, dtype=np.int64)
            if int(indices.size) < chunk_size:
                pad = np.full(chunk_size - int(indices.size), ep_length - 1, dtype=np.int64)
                indices = np.concatenate([indices, pad])
            return indices

        indices = np.asarray(keep_steps[frame_idx:end], dtype=np.int64)
        if int(indices.size) < chunk_size:
            pad = np.full(chunk_size - int(indices.size), int(keep_steps[ep_length - 1]), dtype=np.int64)
            indices = np.concatenate([indices, pad])
        return indices

    def _sample_base_index(self) -> int:
        if self._base_num_frames <= 0:
            raise IndexError("dataset is empty")
        if not self._bad_episode_ids:
            return random.randint(0, self._base_num_frames - 1)
        for _ in range(128):
            candidate = random.randint(0, self._base_num_frames - 1)
            try:
                ep_idx, _ = self._resolve_frame_index(candidate)
            except Exception:
                continue
            if int(ep_idx) not in self._bad_episode_ids:
                return int(candidate)
        return random.randint(0, self._base_num_frames - 1)
