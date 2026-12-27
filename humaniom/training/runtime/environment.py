"""Worker-only environment projection for the training application."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Mapping

from humaniom.config.structured import REPO_ROOT, get_path
from humaniom.training.runtime.context import validate_worker_env_overrides


_DATA_ENV_PATHS = {
    "HUMANIOM_LAZY_VIDEO_BACKEND": "data.loader.lazy_video_backend",
    "HUMANIOM_LAZY_VIDEO_READER_THREADS": "data.loader.lazy_video_reader_threads",
    "HUMANIOM_LAZY_VIDEO_READER_LOG_LEVEL": "data.loader.lazy_video_reader_log_level",
    "HUMANIOM_LAZY_VIDEO_READER_RESIZE_ALGO": "data.loader.lazy_video_reader_resize_algo",
    "HUMANIOM_LAZY_VIDEO_READER_WITH_FALLBACK": "data.loader.lazy_video_reader_with_fallback",
}


def worker_env_overrides(config: Mapping[str, Any]) -> dict[str, str]:
    configured = get_path(config, "runtime.worker_env", {}) or {}
    if not isinstance(configured, dict):
        raise ValueError("runtime.worker_env must be a mapping")
    validate_worker_env_overrides(configured)

    non_scalar = sorted(
        str(key)
        for key, value in configured.items()
        if isinstance(value, (dict, list, tuple, set))
    )
    if non_scalar:
        raise ValueError(
            "runtime.worker_env values must be scalar: " + ", ".join(non_scalar)
        )

    overrides = {
        str(key): str(value)
        for key, value in configured.items()
        if value is not None
    }
    for key, path in _DATA_ENV_PATHS.items():
        value = get_path(config, path)
        if value is not None:
            overrides[key] = str(value)
    validate_worker_env_overrides(overrides)
    return overrides


def build_worker_environment(
    config: Mapping[str, Any],
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return the process environment after applying worker-safe config output."""

    env = dict(os.environ if base_env is None else base_env)
    env.update(worker_env_overrides(config))
    triton_cache_root = env.get("HUMANIOM_TRITON_RANK_CACHE_ROOT")
    if triton_cache_root:
        rank = int(env.get("RANK", "0"))
        env["TRITON_CACHE_DIR"] = str(Path(triton_cache_root) / f"rank-{rank}")
    # Some supported Torch releases read these as raw strings: even "0" is
    # truthy and disables compilation. Express an explicit false value by
    # removing the variable before Torch imports its process-wide config.
    for key in ("TORCHDYNAMO_DISABLE", "TORCH_COMPILE_DISABLE"):
        if env.get(key, "").strip().lower() in {"", "0", "false", "no", "off"}:
            env.pop(key, None)

    python_bin = str(Path(sys.executable).resolve().parent)
    path_entries = [item for item in env.get("PATH", "").split(os.pathsep) if item]
    env["PATH"] = os.pathsep.join(
        [python_bin, *[item for item in path_entries if item != python_bin]]
    )
    python_path_entries = [
        item for item in env.get("PYTHONPATH", "").split(os.pathsep) if item
    ]
    repo_root = str(REPO_ROOT)
    if repo_root not in python_path_entries:
        python_path_entries.append(repo_root)
    env["PYTHONPATH"] = os.pathsep.join(python_path_entries)
    return env


def apply_worker_environment(config: Mapping[str, Any]) -> dict[str, str]:
    """Apply worker-safe env before importing torch, transformers, model, or data code."""

    resolved = build_worker_environment(config)
    os.environ.clear()
    os.environ.update(resolved)
    return resolved
