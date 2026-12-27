"""Episode range and resampling wrappers for LeRobot datasets."""

from __future__ import annotations

import hashlib
import json
import random
from bisect import bisect_right
from typing import Any

import numpy as np
from torch.utils.data import Dataset


def build_ep_ranges_from_hf(hf_dataset, ep_col="episode_index"):
    """
    """
    if ep_col not in hf_dataset.column_names:
        raise ValueError(f"hf_dataset has no column '{ep_col}', columns={hf_dataset.column_names}")

    ep = np.asarray(hf_dataset[ep_col], dtype=np.int64)  # len = len(hf_dataset)
    if ep.size == 0:
        return [], {}, []

    cut = np.nonzero(ep[1:] != ep[:-1])[0] + 1
    starts = np.concatenate(([0], cut))
    ends = np.concatenate((cut, [len(ep)]))

    ep_ids = ep[starts].tolist()
    ep2range = {int(ep_ids[i]): (int(starts[i]), int(ends[i])) for i in range(len(ep_ids))}
    ranges = [(int(starts[i]), int(ends[i])) for i in range(len(ep_ids))]

    return ep_ids, ep2range, ranges


def sample_episode_ids(ep_ids, fraction: float, seed: int):
    if fraction >= 1.0:
        return ep_ids
    rng = np.random.default_rng(seed)
    k = max(1, int(len(ep_ids) * fraction))
    chosen = rng.choice(ep_ids, size=k, replace=False)
    return sorted([int(x) for x in chosen.tolist()])


def sample_scoped_episode_ids(
    ep_ids,
    *,
    fraction: float,
    seed: int,
    canonical_source_identity: str,
    repo_id: str,
    algorithm_version: str = "dataset_plan_episode_fraction_v2",
):
    """Select an episode fraction using the DatasetPlan stable hash contract."""

    episode_ids = sorted({int(value) for value in ep_ids})
    if float(fraction) >= 1.0:
        return episode_ids
    if not episode_ids:
        return []
    keep = max(1, int(len(episode_ids) * float(fraction)))

    def _score(episode_id: int) -> tuple[str, int]:
        payload = [
            str(algorithm_version),
            int(seed),
            str(canonical_source_identity),
            str(repo_id),
            int(episode_id),
        ]
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
        return hashlib.blake2s(encoded.encode("utf-8")).hexdigest(), int(episode_id)

    return sorted(episode_ids, key=_score)[:keep]


class RangeSubset(Dataset):
    """
    Subset by ranges [(start,end), ...] in base dataset index space.
    Keeps dataset attributes by passthrough.
    """

    def __init__(self, dataset, ranges):
        self.dataset = dataset
        self.ranges = [(int(s), int(e)) for s, e in ranges if e > s]
        self.ranges.sort()

        # prefix length of subset
        prefix = [0]
        for s, e in self.ranges:
            prefix.append(prefix[-1] + (e - s))
        self.prefix = prefix  # len = len(ranges)+1

    def __len__(self):
        return self.prefix[-1]

    def __getitem__(self, i):
        r = bisect_right(self.prefix, i) - 1
        s, e = self.ranges[r]
        local = i - self.prefix[r]
        item = self.dataset[s + local]
        if isinstance(item, dict) and "_dataset_index" not in item:
            item["_dataset_index"] = int(s + local)
        return item

    def get_action_only(self, i, delta_indices: dict | None = None):
        if hasattr(self.dataset, "get_action_only"):
            r = bisect_right(self.prefix, i) - 1
            s, e = self.ranges[r]
            local = i - self.prefix[r]
            if delta_indices is None:
                return self.dataset.get_action_only(s + local)
            try:
                return self.dataset.get_action_only(s + local, delta_indices=delta_indices)
            except TypeError:
                raise ValueError(
                    f"{getattr(self.dataset, 'repo_id', 'dataset')} does not support overriding window length via "
                    "get_action_only(..., delta_indices=...)."
                )
        raise AttributeError("Base dataset has no get_action_only")

    def __getattr__(self, name):
        return getattr(self.dataset, name)


class WeightedResample(Dataset):
    """
    Apply dataset `weight` semantics via resampling from the wrapped dataset.

    This mirrors the common pattern in action adapters:
    - __len__ scales by weight
    - __getitem__ ignores the provided index and returns a random sample from the base dataset
    """

    def __init__(self, dataset, weight: float):
        self.dataset = dataset
        self.weight = float(weight)
        self._base_len = int(len(dataset))

    def __len__(self):
        if self._base_len <= 0:
            return 0
        return int(self._base_len * self.weight)

    def __getitem__(self, i):
        if self._base_len <= 0:
            raise IndexError("Empty dataset.")
        j = random.randint(0, self._base_len - 1)
        item = self.dataset[j]
        if isinstance(item, dict) and "_dataset_index" not in item:
            item["_dataset_index"] = int(j)
        return item

    def get_action_only(self, i, delta_indices: dict | None = None):
        if self._base_len <= 0:
            raise IndexError("Empty dataset.")
        if hasattr(self.dataset, "get_action_only"):
            j = random.randint(0, self._base_len - 1)
            if delta_indices is None:
                return self.dataset.get_action_only(j)
            try:
                return self.dataset.get_action_only(j, delta_indices=delta_indices)
            except TypeError:
                raise ValueError(
                    f"{getattr(self.dataset, 'repo_id', 'dataset')} does not support overriding window length via "
                    "get_action_only(..., delta_indices=...)."
                )
        raise AttributeError("Base dataset has no get_action_only")

    def __getattr__(self, name):
        return getattr(self.dataset, name)


def _safe_int(x: Any) -> int | None:
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


def _build_ep2range_from_meta(meta) -> dict[int, tuple[int, int]]:
    """
    Build episode frame ranges (start,end) in the *full* hf_dataset index space using metadata.
    """
    eps = getattr(meta, "episodes", None) or {}
    items: list[tuple[int, int]] = []

    if isinstance(eps, dict):
        for _, ev in eps.items():
            if not isinstance(ev, dict):
                continue
            eid = _safe_int(ev.get("episode_index"))
            length = _safe_int(ev.get("length"))
            if length is None:
                length = _safe_int(ev.get("num_frames"))
            if eid is None or length is None:
                continue
            items.append((int(eid), int(length)))
    elif isinstance(eps, list):
        for ev in eps:
            if not isinstance(ev, dict):
                continue
            eid = _safe_int(ev.get("episode_index"))
            length = _safe_int(ev.get("length"))
            if length is None:
                length = _safe_int(ev.get("num_frames"))
            if eid is None or length is None:
                continue
            items.append((int(eid), int(length)))

    if not items:
        raise RuntimeError("failed to build episode ranges from meta (missing episode_index/length)")

    items.sort(key=lambda x: x[0])
    ep2range: dict[int, tuple[int, int]] = {}
    offset = 0
    for eid, length in items:
        start = offset
        end = offset + int(length)
        ep2range[int(eid)] = (int(start), int(end))
        offset = end
    return ep2range


def _ranges_from_episode_ids(ep2range: dict[int, tuple[int, int]], episode_ids: list[int]) -> list[tuple[int, int]]:
    raw: list[tuple[int, int]] = []
    for eid in episode_ids:
        r = ep2range.get(int(eid))
        if r is None:
            continue
        s, e = r
        if e > s:
            raw.append((int(s), int(e)))
    if not raw:
        return []

    raw.sort()
    merged: list[tuple[int, int]] = []
    cs, ce = raw[0]
    for s, e in raw[1:]:
        if s == ce:
            ce = e
        else:
            merged.append((cs, ce))
            cs, ce = s, e
    merged.append((cs, ce))
    return merged
