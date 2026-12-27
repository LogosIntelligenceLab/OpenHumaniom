"""HF Dataset-compatible row proxy objects for lazy LeRobot."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .dataset import LazyLeRobotDataset


@dataclass
class _LazyMeta:
    """Minimal metadata object satisfying MultiLeRobotDataset's expectations."""

    fps: float
    features: dict[str, dict]
    video_keys: list[str]
    episodes: list[dict]          # [{episode_index, length, tasks, ...}, ...]
    tasks: dict[int, str]         # task_index -> task string
    stats: dict = field(default_factory=dict)  # empty — norm handled by --norm-path


class _HfRowSingle:
    """Single row returned by _HfDatasetProxy[int_index]."""

    __slots__ = ("_owner", "_index")

    def __init__(self, owner: "LazyLeRobotDataset", index: int):
        self._owner = owner
        self._index = index

    def __getitem__(self, key: str):
        ep_idx, frame_idx = self._owner._resolve_frame_index(self._index)
        raw_frame_idx = self._owner._compact_to_raw_frame_index(ep_idx, frame_idx)
        if key == "episode_index":
            return ep_idx
        if key == "frame_index":
            return frame_idx
        if key == "timestamp":
            return float(frame_idx) / self._owner._fps
        # Parquet column
        arrays = self._owner._all_arrays.get(ep_idx)
        if arrays is None or key not in arrays:
            arrays = self._owner._load_episode_parquet(ep_idx)
        col = arrays.get(key)
        if col is not None:
            return col[raw_frame_idx]
        raise KeyError(f"Column '{key}' not found for episode {ep_idx}")


class _HfRowBatch:
    """Batch of rows returned by _HfDatasetProxy[indices]."""

    __slots__ = ("_owner", "_indices")

    def __init__(self, owner: "LazyLeRobotDataset", indices: list[int]):
        self._owner = owner
        self._indices = indices

    def __getitem__(self, key: str):
        if key == "episode_index":
            return [self._owner._resolve_frame_index(i)[0] for i in self._indices]
        if key == "frame_index":
            return [self._owner._resolve_frame_index(i)[1] for i in self._indices]
        if key == "timestamp":
            return [float(self._owner._resolve_frame_index(i)[1]) / self._owner._fps for i in self._indices]
        # Parquet columns (state / action)
        results = []
        for i in self._indices:
            ep_idx, frame_idx = self._owner._resolve_frame_index(i)
            raw_frame_idx = self._owner._compact_to_raw_frame_index(ep_idx, frame_idx)
            arrays = self._owner._all_arrays.get(ep_idx)
            if arrays is None or key not in arrays:
                arrays = self._owner._load_episode_parquet(ep_idx)
            col = arrays.get(key)
            if col is not None:
                results.append(col[raw_frame_idx])
            else:
                raise KeyError(f"Column '{key}' not found in parquet for episode {ep_idx}")
        return results


class _HfDatasetProxy:
    """Lightweight proxy that makes LazyLeRobotDataset.hf_dataset behave like an HF Dataset
    for the subset of operations used by WanVideoClipMixin."""

    __slots__ = ("_owner",)

    def __init__(self, owner: "LazyLeRobotDataset"):
        self._owner = owner

    def __len__(self) -> int:
        return self._owner._base_num_frames

    def __getitem__(self, indices):
        if isinstance(indices, int):
            return _HfRowSingle(self._owner, indices)
        if isinstance(indices, (list, tuple)):
            return _HfRowBatch(self._owner, [int(i) for i in indices])
        raise TypeError(f"Unsupported index type: {type(indices)}")
