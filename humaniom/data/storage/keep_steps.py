"""Helpers for compact keep-step sidecars."""

from __future__ import annotations

import os
import uuid
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def resolve_keep_steps_path(
    path: str | os.PathLike[str] | None,
    *,
    source_yaml: str | None = None,
    data_root: str | os.PathLike[str] | None = None,
) -> Path | None:
    raw = str(path or "").strip()
    if not raw:
        return None

    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        return candidate

    if source_yaml:
        base = Path(source_yaml).expanduser().resolve().parent
        return (base / candidate).resolve()
    if data_root is not None:
        return (Path(data_root).expanduser() / candidate).resolve()
    return candidate


def build_keep_steps(signal: np.ndarray, static_filter_eps: float) -> np.ndarray:
    signal = np.asarray(signal)
    if signal.shape[0] == 0:
        raise ValueError("Cannot build keep_steps for an empty episode.")
    if signal.shape[0] == 1:
        return np.zeros(1, dtype=np.int64)

    signal_flat = signal.reshape(signal.shape[0], -1)
    motion = np.max(np.abs(np.diff(signal_flat, axis=0)), axis=1)
    keep_mask = np.concatenate([np.ones(1, dtype=bool), motion > float(static_filter_eps)])
    return np.flatnonzero(keep_mask).astype(np.int64)


def load_keep_steps_sidecar(path: str | os.PathLike[str], episode_lengths: Sequence[int]) -> list[np.ndarray] | None:
    path = Path(path).expanduser()
    if not path.exists():
        return None

    expected_lengths = np.asarray([int(length) for length in episode_lengths], dtype=np.int64)
    try:
        with np.load(path, allow_pickle=False) as cache:
            version = np.asarray(cache["version"], dtype=np.int64)
            raw_lengths = np.asarray(cache["episode_lengths"], dtype=np.int64)
            offsets = np.asarray(cache["offsets"], dtype=np.int64)
            flat_steps = np.asarray(cache["steps"], dtype=np.int64)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return None

    if version.shape != (1,) or int(version[0]) != 1:
        return None
    if raw_lengths.shape != expected_lengths.shape or not np.array_equal(raw_lengths, expected_lengths):
        return None
    if offsets.ndim != 1 or offsets.size != expected_lengths.size + 1:
        return None
    if offsets.size == 0 or int(offsets[0]) != 0 or int(offsets[-1]) != int(flat_steps.size):
        return None
    if flat_steps.ndim != 1 or np.any(np.diff(offsets) < 0):
        return None

    keep_steps_by_episode: list[np.ndarray] = []
    for episode_idx, episode_length in enumerate(expected_lengths):
        start = int(offsets[episode_idx])
        end = int(offsets[episode_idx + 1])
        steps = flat_steps[start:end].copy()
        if steps.ndim != 1 or steps.size == 0:
            return None
        if steps[0] < 0 or steps[-1] >= int(episode_length):
            return None
        if np.any(np.diff(steps) <= 0):
            return None
        keep_steps_by_episode.append(steps)
    return keep_steps_by_episode


def save_keep_steps_sidecar(
    path: str | os.PathLike[str],
    episode_lengths: Sequence[int],
    keep_steps_by_episode: Sequence[np.ndarray],
) -> None:
    path = Path(path).expanduser()
    episode_lengths = np.asarray([int(length) for length in episode_lengths], dtype=np.int64)
    if len(keep_steps_by_episode) != int(episode_lengths.size):
        raise ValueError(
            f"keep_steps length {len(keep_steps_by_episode)} does not match "
            f"episode_lengths length {int(episode_lengths.size)}."
        )

    keep_steps = [np.asarray(steps, dtype=np.int64) for steps in keep_steps_by_episode]
    step_lengths = np.asarray([int(steps.size) for steps in keep_steps], dtype=np.int64)
    offsets = np.zeros(int(step_lengths.size) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(step_lengths)
    flat_steps = np.concatenate(keep_steps) if keep_steps else np.zeros(0, dtype=np.int64)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp.npz")
    try:
        np.savez_compressed(
            tmp_path,
            version=np.asarray([1], dtype=np.int64),
            episode_lengths=episode_lengths,
            offsets=offsets,
            steps=flat_steps,
        )
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def summarize_keep_steps(episode_lengths: Sequence[int], keep_steps_by_episode: Sequence[np.ndarray]) -> tuple[int, int, float]:
    raw_steps = sum(int(length) for length in episode_lengths)
    kept_steps = sum(int(np.asarray(steps).size) for steps in keep_steps_by_episode)
    return raw_steps, kept_steps, kept_steps / max(raw_steps, 1)
