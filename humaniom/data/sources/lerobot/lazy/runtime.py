"""Runtime flags, backend parsing, and profiling helpers for lazy LeRobot."""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any

import numpy as np
import torch
from humaniom.utils.env import get_project_env


def _profile_enabled_from_env() -> bool:
    return str(get_project_env("ENABLE_PROFILE", "False")).strip().lower() in {"1", "true", "yes", "on"}


def _env_flag(name: str, default: bool) -> bool:
    raw = str(get_project_env(name, "") or "").strip().lower()
    if not raw:
        return bool(default)
    return raw in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = str(get_project_env(name, "") or "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except Exception:
        return int(default)


def _env_float(name: str, default: float) -> float:
    raw = str(get_project_env(name, "") or "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except Exception:
        return float(default)


class _BoundedSet:
    """Small ordered set with LRU eviction for worker-local growth state."""

    def __init__(self, max_size: int) -> None:
        self.max_size = max(int(max_size), 0)
        self._data: OrderedDict[Any, None] = OrderedDict()

    def __contains__(self, item: Any) -> bool:
        return item in self._data

    def __len__(self) -> int:
        return len(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)

    def add(self, item: Any) -> None:
        if self.max_size <= 0:
            return
        if item in self._data:
            self._data.move_to_end(item)
        else:
            self._data[item] = None
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()


class _BoundedCooldown:
    """Worker-local TTL map used for transient decode pressure."""

    def __init__(self, max_size: int) -> None:
        self.max_size = max(int(max_size), 0)
        self._data: OrderedDict[Any, float] = OrderedDict()

    def __contains__(self, item: Any) -> bool:
        if self.max_size <= 0:
            return False
        expiry = self._data.get(item)
        if expiry is None:
            return False
        if float(expiry) <= time.monotonic():
            self._data.pop(item, None)
            return False
        self._data.move_to_end(item)
        return True

    def __len__(self) -> int:
        now = time.monotonic()
        stale = [key for key, expiry in self._data.items() if float(expiry) <= now]
        for key in stale:
            self._data.pop(key, None)
        return len(self._data)

    def add(self, item: Any, ttl_s: float) -> None:
        if self.max_size <= 0 or ttl_s <= 0:
            return
        self._data[item] = time.monotonic() + float(ttl_s)
        self._data.move_to_end(item)
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()


def _normalize_lazy_video_backend(value: str | None) -> str:
    name = str(value or "decord").strip().lower().replace("-", "_")
    if not name:
        return "decord"
    aliases = {
        "default": "decord",
        "decord": "decord",
        "torchcodec": "torchcodec",
        "vr": "video_reader",
        "video_reader": "video_reader",
        "video_reader_rs": "video_reader",
        "video_reader_rs_next": "video_reader",
    }
    normalized = aliases.get(name)
    if normalized is None:
        raise ValueError(
            f"Unsupported lazy video backend={value!r}. "
            "Expected one of: decord, video_reader, torchcodec."
        )
    return normalized


def _parse_video_reader_with_fallback(value: str | None) -> bool | None:
    name = str(value or "auto").strip().lower()
    if name in {"", "auto", "none", "null"}:
        return None
    if name in {"1", "true", "yes", "on", "seq", "sequential", "fallback"}:
        return True
    if name in {"0", "false", "no", "off", "seek", "seek_based", "seek-based"}:
        return False
    raise ValueError(
        f"Unsupported HUMANIOM_LAZY_VIDEO_READER_WITH_FALLBACK={value!r}. "
        "Expected auto, seek, or sequential."
    )


def _video_batch_to_tensor(batch: Any) -> torch.Tensor:
    if isinstance(batch, torch.Tensor):
        return batch
    if isinstance(batch, np.ndarray):
        array = batch
    elif hasattr(batch, "asnumpy"):
        array = batch.asnumpy()
    else:
        array = np.asarray(batch)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    return torch.from_numpy(array)


class _Profiler:
    """Lightweight accumulator that prints stats every *interval* calls."""

    __slots__ = ("_interval", "_count", "_accum")

    def __init__(self, interval: int = 200):
        self._interval = interval
        self._count = 0
        self._accum: dict[str, float] = {}

    def tick(self, key: str, dt: float):
        if not _profile_enabled_from_env():
            return
        self._accum[key] = self._accum.get(key, 0.0) + dt

    def step(self, worker_id: str = ""):
        if not _profile_enabled_from_env():
            return
        self._count += 1
        if self._count % self._interval == 0:
            n = self._interval
            parts = []
            for k in ("parquet", "state", "action", "video_decode", "img_tf", "total"):
                v = self._accum.get(k, 0.0)
                parts.append(f"{k}={v / n * 1000:.2f}ms")
            prefix = f"[w{worker_id}] " if worker_id else ""
            print(f"{prefix}[LazyProf] n={self._count} {' | '.join(parts)}", flush=True)
            self._accum.clear()
