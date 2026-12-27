"""Compute action normalization statistics from a source manifest or dataset plan."""

from __future__ import annotations

import argparse
import bisect
import copy
import fnmatch
import hashlib
import json
import math
import os
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

# Direct script execution adds only this tool directory to ``sys.path``.
# Add the repository root so canonical ``humaniom`` imports resolve.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from humaniom.utils.env import set_project_env  # noqa: E402

# Keep large temporary caches outside the source dataset unless the caller overrides it.
_DEFAULT_CACHE_ROOT = (
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    / "humaniom"
    / "hf_datasets"
)
set_project_env(
    "HF_CACHE_ROOT",
    str(_DEFAULT_CACHE_ROOT),
    overwrite=False,
)
os.environ.setdefault("LEROBOT_SKIP_TIMESTAMP_SYNC", "1")


def _ensure_writable_hf_datasets_cache_dir() -> None:
    """
    Ensure HuggingFace Datasets uses a writable cache directory.

    In some environments, the project-level default cache dir (or $HF_DATASETS_CACHE) may be
    on a filesystem that disallows lockfile creation (e.g. root-squash NFS), causing mysterious
    mid-run failures. We default to `<repo_root>/work_dirs/hf_datasets_cache` and override the env
    var if the configured path is not writable.
    """

    def _is_writable_dir(p: Path) -> bool:
        try:
            p.mkdir(parents=True, exist_ok=True)
        except Exception:
            return False
        if not p.is_dir():
            return False
        # `os.access(..., W_OK)` can lie on some NFS setups (e.g. root-squash). Do a real write test.
        probe = p / f".__write_probe_{os.getpid()}"
        try:
            probe.write_bytes(b"1")
            probe.unlink(missing_ok=True)
            return True
        except Exception:
            try:
                probe.unlink(missing_ok=True)
            except Exception:
                pass
            return False

    preferred = _REPO_ROOT / "work_dirs" / "hf_datasets_cache"
    fallback = Path(os.environ.get("TMPDIR") or "/tmp") / "hf_datasets_cache"

    env_path = os.environ.get("HF_DATASETS_CACHE")
    if env_path:
        p = Path(os.path.expanduser(env_path))
        if _is_writable_dir(p):
            return
        # Override to a known-writable location.
        if _is_writable_dir(preferred):
            os.environ["HF_DATASETS_CACHE"] = str(preferred)
        else:
            fallback.mkdir(parents=True, exist_ok=True)
            os.environ["HF_DATASETS_CACHE"] = str(fallback)
        return

    if _is_writable_dir(preferred):
        os.environ["HF_DATASETS_CACHE"] = str(preferred)
    else:
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["HF_DATASETS_CACHE"] = str(fallback)


_ensure_writable_hf_datasets_cache_dir()

import torch

from humaniom.data.backends.wan_base import (
    WanDatasetBase,
    _apply_lerobot_split_to_configs,
    _load_and_merge_lerobot_splits,
)
from humaniom.data.action.normalization import (  # noqa: E402
    _validate_norm_artifact_for_runtime,
    bind_dataset_plan_norm_artifact,
)
from humaniom.data.action.norm_compatibility import (  # noqa: E402
    action_norm_runtime_artifact,
)
from humaniom.data.backends.multi_source_video_action import (  # noqa: E402
    _resolve_binding_episode_pools,
    _validate_dataset_plan_binding,
    build_lerobot_runtime_sample_membership,
)
from humaniom.data.config import build_video_action_data_config  # noqa: E402
from humaniom.data.resolved_plan import build_episode_pool_identity  # noqa: E402
from humaniom.data.sources.lerobot.multi_dataset import MultiLeRobotDataset
from humaniom.contracts.robot_identity import canonicalize_identity
from humaniom.data.config.source import SourceManifest
from humaniom.training.config_entry import load_config  # noqa: E402


@dataclass
class WelfordState:
    sum: torch.Tensor | None = None  # float64 [A]
    sumsq: torch.Tensor | None = None  # float64 [A]
    count_per_dim: torch.Tensor | None = None  # float64 [A]
    count: int = 0  # rows


@dataclass
class MinMaxState:
    min: torch.Tensor | None = None  # float64 [A]
    max: torch.Tensor | None = None  # float64 [A]
    count_per_dim: torch.Tensor | None = None  # float64 [A]
    count: int = 0


@dataclass(frozen=True)
class DatasetPlanNormInputs:
    """Exact train-pool inputs projected from one canonical training config."""

    data_config: Any
    train_pool_identity: dict[str, Any]
    lerobot_configs: tuple[Any, ...]


def _train_episode_ids_by_repo_ordinal(
    pool_summary: dict[str, Any],
) -> dict[int, list[int]]:
    """Keep repeated repo ids distinct by their SourceManifest ordinal."""

    return {
        int(repository["repo_ordinal"]): [
            int(value)
            for value in repository.get("train_episode_ids", [])
        ]
        for repository in pool_summary.get("repositories", [])
        if str(repository.get("source_kind")) == "lerobot"
    }


def _apply_norm_source_overrides(manifest: SourceManifest, *, split: str) -> None:
    """Project the same identity, QC and geometry metadata as training."""
    WanDatasetBase._apply_lerobot_overrides(manifest)
    WanDatasetBase._apply_lerobot_policies(manifest, split=split)


def _prepare_dataset_plan_norm_inputs(
    training_config_path: str | Path,
) -> DatasetPlanNormInputs:
    config = load_config(
        Path(training_config_path),
        [],
    )
    data_config = build_video_action_data_config(config)
    plan = data_config.dataset_plan
    if plan is None:
        raise ValueError(
            "DATA_PLAN_NORM_CONFIG_REQUIRED: --training-config must resolve an "
            "inline or external DatasetPlan"
        )

    lerobot_configs: list[Any] = []
    pool_summaries: list[dict[str, Any]] = []
    sample_memberships: dict[str, dict[str, Any]] = {}
    for binding in plan.enabled_sources:
        manifest = _validate_dataset_plan_binding(binding)
        pool = _resolve_binding_episode_pools(binding, manifest)
        pool_summary = pool.to_summary()
        train_ids_by_ordinal = _train_episode_ids_by_repo_ordinal(pool_summary)
        _apply_norm_source_overrides(
            manifest,
            split="train",
        )
        source_configs: list[Any] = []
        runtime_profile = data_config.source_runtime_profiles.get(binding.id)
        target_action_fps = (
            float(runtime_profile.action.target_fps)
            if runtime_profile is not None
            else float(data_config.target_action_fps)
        )
        future_action_steps = (
            int(runtime_profile.action.future_steps)
            if runtime_profile is not None
            else int(data_config.future_action_steps)
        )
        size = data_config.source_sizes.get(binding.id)
        target_image_size = ((int(size.height), int(size.width)) if size is not None else
                             (int(data_config.video_height), int(data_config.video_width)))
        norm_runtime_profile = {
            "source_id": str(binding.id),
            "target_action_fps": target_action_fps,
            "future_action_steps": future_action_steps,
            "clip_anchor_stride": int(data_config.clip_anchor_stride),
            "target_image_size": target_image_size,
        }
        for repo_ordinal, source_config in enumerate(manifest.lerobot_datasets):
            source_config.selection.episodes = list(
                train_ids_by_ordinal.get(repo_ordinal, [])
            )
            source_config.selection.sample_fraction = 1.0
            source_config.selection.weight = None
            setattr(source_config, "_source_yaml", str(binding.manifest_path))
            setattr(source_config, "_norm_runtime_profile", norm_runtime_profile)
            source_configs.append(source_config)
            lerobot_configs.append(source_config)
        source_dataset = MultiLeRobotDataset(
            data_configs=source_configs,
            state_mode=data_config.state_mode or "MEAN_STD",
            image_transforms=None,
            target_image_size=target_image_size,
            download_videos=False,
            video_backend=data_config.video_backend,
            chunk_size=future_action_steps,
            split="train",
            disable_lang=bool(data_config.disable_lang),
            lazy=bool(data_config.lazy_data),
            add_joint_in_action=bool(data_config.add_joint_in_action),
            target_action_fps=target_action_fps,
            action_dim=int(data_config.max_action_dim),
            action_layout=str(data_config.action_layout),
        )
        sample_memberships[binding.id] = build_lerobot_runtime_sample_membership(
            source_id=binding.id,
            dataset=source_dataset,
            split="train",
            clip_anchor_stride=int(data_config.clip_anchor_stride),
        )
        pool_summaries.append(pool_summary)

    episode_pool_summary = {
        "version": 1,
        "schema": "humaniom.dataset_plan_episode_pools.v1",
        "algorithm_version": "source_scoped_split_fraction_v2",
        "sources": pool_summaries,
    }
    return DatasetPlanNormInputs(
        data_config=data_config,
        train_pool_identity=build_episode_pool_identity(
            episode_pool_summary,
            split="train",
            clip_anchor_stride=int(data_config.clip_anchor_stride),
            sample_memberships=sample_memberships,
        ),
        lerobot_configs=tuple(lerobot_configs),
    )


def _safe_relpath(p: str | Path) -> str:
    try:
        return os.path.relpath(str(p), os.getcwd())
    except Exception:
        return str(p)


def _normalize_action_dim_mask(action: torch.Tensor, action_dim_mask: Any | None) -> torch.Tensor | None:
    if action_dim_mask is None:
        return None
    mask = action_dim_mask
    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask)
    mask = mask.to(device=action.device, dtype=torch.bool)
    if mask.ndim == 1:
        if int(mask.numel()) != int(action.shape[-1]):
            if int(mask.numel()) > int(action.shape[-1]):
                mask = mask[: int(action.shape[-1])]
            else:
                pad = torch.zeros((int(action.shape[-1]) - int(mask.numel()),), dtype=torch.bool, device=action.device)
                mask = torch.cat([mask, pad], dim=0)
        mask = mask.unsqueeze(0).expand(int(action.shape[0]), -1)
        return mask
    if mask.ndim > 2:
        mask = mask.reshape(-1, mask.shape[-1])
    if int(mask.shape[-1]) != int(action.shape[-1]):
        if int(mask.shape[-1]) > int(action.shape[-1]):
            mask = mask[:, : int(action.shape[-1])]
        else:
            pad = torch.zeros(
                (int(mask.shape[0]), int(action.shape[-1]) - int(mask.shape[-1])),
                dtype=torch.bool,
                device=action.device,
            )
            mask = torch.cat([mask, pad], dim=-1)
    if int(mask.shape[0]) == 1 and int(action.shape[0]) != 1:
        mask = mask.expand(int(action.shape[0]), -1)
    elif int(mask.shape[0]) != int(action.shape[0]):
        if int(mask.shape[0]) > int(action.shape[0]):
            mask = mask[: int(action.shape[0])]
        else:
            pad = mask[-1:].expand(int(action.shape[0]) - int(mask.shape[0]), -1)
            mask = torch.cat([mask, pad], dim=0)
    return mask


def _align_action_to_target_rows(
    action: torch.Tensor,
    action_dim_mask: torch.Tensor | None,
    *,
    target_rows: int | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if target_rows is None or int(target_rows) <= 0:
        return action, action_dim_mask
    target = int(target_rows)
    rows = int(action.shape[0])
    if rows <= 0 or rows == target:
        return action, action_dim_mask

    mask = _normalize_action_dim_mask(action, action_dim_mask)
    if rows > target:
        action = action[:target]
        action_dim_mask = mask[:target] if mask is not None else None
        return action, action_dim_mask

    if int(action.shape[0]) < target:
        pad_rows = target - int(action.shape[0])
        action = torch.cat(
            [action, torch.zeros((pad_rows, int(action.shape[-1])), dtype=action.dtype, device=action.device)],
            dim=0,
        )
        if action_dim_mask is None:
            valid = torch.ones((target - pad_rows, int(action.shape[-1])), dtype=torch.bool, device=action.device)
            pad = torch.zeros((pad_rows, int(action.shape[-1])), dtype=torch.bool, device=action.device)
            action_dim_mask = torch.cat([valid, pad], dim=0)
        else:
            mask = _normalize_action_dim_mask(action[: target - pad_rows], action_dim_mask)
            pad = torch.zeros((pad_rows, int(mask.shape[-1])), dtype=torch.bool, device=mask.device)
            action_dim_mask = torch.cat([mask, pad], dim=0)

    return action, action_dim_mask


def _welford_update_batch(
    state: WelfordState,
    x: torch.Tensor,
    action_dim_mask: torch.Tensor | None = None,
) -> WelfordState:
    if x.numel() == 0:
        return state
    if x.dim() == 1:
        x = x.unsqueeze(0)
    elif x.dim() > 2:
        x = x.reshape(-1, x.shape[-1])

    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float64)
    mask = _normalize_action_dim_mask(x, action_dim_mask)
    if mask is None:
        mask_f = torch.ones_like(x, dtype=torch.float64)
    else:
        mask_f = mask.to(dtype=torch.float64)
    batch_count = int(x.shape[0])
    if batch_count <= 0:
        return state

    batch_sum = (x * mask_f).sum(dim=0)
    batch_sumsq = ((x * x) * mask_f).sum(dim=0)
    batch_count_per_dim = mask_f.sum(dim=0)

    if state.sum is None or state.sumsq is None or state.count_per_dim is None or state.count <= 0:
        return WelfordState(
            sum=batch_sum,
            sumsq=batch_sumsq,
            count_per_dim=batch_count_per_dim,
            count=batch_count,
        )

    return WelfordState(
        sum=state.sum + batch_sum,
        sumsq=state.sumsq + batch_sumsq,
        count_per_dim=state.count_per_dim + batch_count_per_dim,
        count=int(state.count + batch_count),
    )


def _welford_merge(a: WelfordState, b: WelfordState) -> WelfordState:
    if b.count <= 0 or b.sum is None or b.sumsq is None or b.count_per_dim is None:
        return a
    if a.count <= 0 or a.sum is None or a.sumsq is None or a.count_per_dim is None:
        return b
    return WelfordState(
        sum=a.sum + b.sum,
        sumsq=a.sumsq + b.sumsq,
        count_per_dim=a.count_per_dim + b.count_per_dim,
        count=int(a.count + b.count),
    )


def _finalize(state: WelfordState) -> dict:
    """Finalize *real* mean/std from Welford state.

    Note: we always return mean/std when count>0 (std=0 when count<2) so downstream
    consumers that require these keys don't crash on small samples.
    """
    if state.sum is None or state.sumsq is None or state.count_per_dim is None or state.count <= 0:
        return {"mean": [], "std": [], "count": 0}
    counts = state.count_per_dim.to(torch.float64)
    safe_counts = torch.clamp(counts, min=1.0)
    mean64 = state.sum / safe_counts
    centered_ss = torch.clamp(state.sumsq - (state.sum * state.sum) / safe_counts, min=0.0)
    denom = torch.clamp(counts - 1.0, min=1.0)
    std64 = torch.zeros_like(mean64)
    valid_std = counts >= 2.0
    std64[valid_std] = torch.sqrt(torch.clamp(centered_ss[valid_std] / denom[valid_std], min=1e-12))
    invalid = counts <= 0.0
    mean64[invalid] = 0.0
    std64[invalid] = 1.0
    return {
        "mean": mean64.to(torch.float32).tolist(),
        "std": std64.to(torch.float32).tolist(),
        "count": int(state.count),
        "count_per_dim": counts.to(torch.int64).tolist(),
    }


def _minmax_update_batch(
    state: MinMaxState,
    x: torch.Tensor,
    action_dim_mask: torch.Tensor | None = None,
) -> MinMaxState:
    if x.numel() == 0:
        return state
    if x.dim() == 1:
        x = x.unsqueeze(0)
    elif x.dim() > 2:
        x = x.reshape(-1, x.shape[-1])
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float64)
    mask = _normalize_action_dim_mask(x, action_dim_mask)
    if mask is None:
        mask = torch.ones_like(x, dtype=torch.bool)
    batch_count = int(x.shape[0])
    if batch_count <= 0:
        return state

    batch_count_per_dim = mask.to(dtype=torch.float64).sum(dim=0)
    plus_inf = torch.full_like(x, float("inf"))
    minus_inf = torch.full_like(x, float("-inf"))
    bmin = torch.where(mask, x, plus_inf).min(dim=0).values
    bmax = torch.where(mask, x, minus_inf).max(dim=0).values
    if state.min is None or state.max is None or state.count_per_dim is None or state.count <= 0:
        return MinMaxState(min=bmin, max=bmax, count_per_dim=batch_count_per_dim, count=batch_count)
    prev_valid = state.count_per_dim > 0
    batch_valid = batch_count_per_dim > 0
    out_min = state.min.clone()
    out_max = state.max.clone()
    both_valid = prev_valid & batch_valid
    out_min[both_valid] = torch.minimum(state.min[both_valid], bmin[both_valid])
    out_max[both_valid] = torch.maximum(state.max[both_valid], bmax[both_valid])
    new_only = (~prev_valid) & batch_valid
    out_min[new_only] = bmin[new_only]
    out_max[new_only] = bmax[new_only]
    return MinMaxState(
        min=out_min,
        max=out_max,
        count_per_dim=state.count_per_dim + batch_count_per_dim,
        count=int(state.count + batch_count),
    )


def _minmax_merge(a: MinMaxState, b: MinMaxState) -> MinMaxState:
    if b.count <= 0 or b.min is None or b.max is None or b.count_per_dim is None:
        return a
    if a.count <= 0 or a.min is None or a.max is None or a.count_per_dim is None:
        return b
    a_valid = a.count_per_dim > 0
    b_valid = b.count_per_dim > 0
    out_min = a.min.clone()
    out_max = a.max.clone()
    both_valid = a_valid & b_valid
    out_min[both_valid] = torch.minimum(a.min[both_valid], b.min[both_valid])
    out_max[both_valid] = torch.maximum(a.max[both_valid], b.max[both_valid])
    new_only = (~a_valid) & b_valid
    out_min[new_only] = b.min[new_only]
    out_max[new_only] = b.max[new_only]
    return MinMaxState(
        min=out_min,
        max=out_max,
        count_per_dim=a.count_per_dim + b.count_per_dim,
        count=int(a.count + b.count),
    )


def _finalize_minmax(state: MinMaxState) -> dict:
    """Finalize *real* min/max from MinMaxState (no derived center/scale)."""
    if state.min is None or state.max is None or state.count_per_dim is None or state.count < 1:
        return {"min": [], "max": [], "count": int(state.count)}
    mins = state.min.clone()
    maxs = state.max.clone()
    invalid = state.count_per_dim <= 0
    mins[invalid] = 0.0
    maxs[invalid] = 0.0
    return {
        "min": mins.to(torch.float32).tolist(),
        "max": maxs.to(torch.float32).tolist(),
        "count": int(state.count),
        "count_per_dim": state.count_per_dim.to(torch.int64).tolist(),
    }


def _finalize_full_stats(w_state: WelfordState, mm_state: MinMaxState) -> dict:
    """Finalize stats with consistent semantics: mean/std/min/max are all real statistics."""
    out = _finalize(w_state)
    mm = _finalize_minmax(mm_state)
    out["min"] = mm.get("min", [])
    out["max"] = mm.get("max", [])
    # Keep count consistent with mean/std (rows).
    out["count"] = int(out.get("count", 0) or 0)
    return out


def _welford_from_stats_dict(st: dict) -> WelfordState:
    """Reconstruct a WelfordState from finalized mean/std/count (std uses ddof=1)."""
    if not isinstance(st, dict):
        return WelfordState()
    n = int(st.get("count", 0) or 0)
    mean = st.get("mean", None)
    std = st.get("std", None)
    if n <= 0 or not isinstance(mean, list) or not mean:
        return WelfordState()
    mean_t = torch.as_tensor(mean, dtype=torch.float64)
    count_per_dim = st.get("count_per_dim", None)
    if isinstance(count_per_dim, list) and len(count_per_dim) == len(mean):
        count_t = torch.as_tensor(count_per_dim, dtype=torch.float64)
    else:
        count_t = torch.full_like(mean_t, float(n), dtype=torch.float64)
    sum_t = mean_t * count_t
    if n < 2 or not isinstance(std, list) or len(std) != len(mean):
        return WelfordState(sum=sum_t, sumsq=sum_t * mean_t, count_per_dim=count_t, count=n)
    std_t = torch.as_tensor(std, dtype=torch.float64)
    valid = count_t >= 2.0
    centered_ss = torch.zeros_like(mean_t)
    centered_ss[valid] = (std_t[valid] * std_t[valid]) * torch.clamp(count_t[valid] - 1.0, min=1.0)
    sumsq_t = centered_ss + (sum_t * sum_t) / torch.clamp(count_t, min=1.0)
    return WelfordState(sum=sum_t, sumsq=sumsq_t, count_per_dim=count_t, count=n)


def _minmax_from_stats_dict(st: dict) -> MinMaxState:
    if not isinstance(st, dict):
        return MinMaxState()
    n = int(st.get("count", 0) or 0)
    mn = st.get("min", None)
    mx = st.get("max", None)
    if n <= 0 or not isinstance(mn, list) or not isinstance(mx, list) or len(mn) != len(mx) or not mn:
        return MinMaxState()
    mn_t = torch.as_tensor(mn, dtype=torch.float64)
    mx_t = torch.as_tensor(mx, dtype=torch.float64)
    count_per_dim = st.get("count_per_dim", None)
    if isinstance(count_per_dim, list) and len(count_per_dim) == len(mn):
        count_t = torch.as_tensor(count_per_dim, dtype=torch.float64)
    else:
        count_t = torch.full_like(mn_t, float(n), dtype=torch.float64)
    return MinMaxState(min=mn_t, max=mx_t, count_per_dim=count_t, count=n)


def _merge_weighted_vector_stats(a: dict, b: dict, key: str) -> list | None:
    a_val = a.get(key)
    b_val = b.get(key)
    if not isinstance(a_val, list) or not a_val:
        return list(b_val) if isinstance(b_val, list) and b_val else None
    if not isinstance(b_val, list) or not b_val:
        return list(a_val)
    if len(a_val) != len(b_val):
        raise ValueError(f"Cannot merge key={key}: dim mismatch {len(a_val)} != {len(b_val)}")
    a_np = np.asarray(a_val, dtype=np.float64)
    b_np = np.asarray(b_val, dtype=np.float64)
    a_count_per_dim = a.get("count_per_dim")
    b_count_per_dim = b.get("count_per_dim")
    a_counts = (
        np.asarray(a_count_per_dim, dtype=np.float64)
        if isinstance(a_count_per_dim, list) and len(a_count_per_dim) == len(a_val)
        else np.full_like(a_np, float(int(a.get("count", 0) or 0)))
    )
    b_counts = (
        np.asarray(b_count_per_dim, dtype=np.float64)
        if isinstance(b_count_per_dim, list) and len(b_count_per_dim) == len(b_val)
        else np.full_like(b_np, float(int(b.get("count", 0) or 0)))
    )
    total_counts = a_counts + b_counts
    merged = np.divide(
        a_np * a_counts + b_np * b_counts,
        np.maximum(total_counts, 1.0),
        out=np.zeros_like(a_np),
        where=total_counts > 0,
    )
    return merged.astype(np.float32).tolist()


def _merge_stat_entry(a: dict, b: dict) -> dict:
    if not isinstance(a, dict) or not a:
        return dict(b or {})
    if not isinstance(b, dict) or not b:
        return dict(a or {})
    merged = _finalize_full_stats(
        _welford_merge(_welford_from_stats_dict(a), _welford_from_stats_dict(b)),
        _minmax_merge(_minmax_from_stats_dict(a), _minmax_from_stats_dict(b)),
    )
    q_low = _merge_weighted_vector_stats(a, b, "q_low")
    q_high = _merge_weighted_vector_stats(a, b, "q_high")
    if q_low is not None:
        merged["q_low"] = q_low
    if q_high is not None:
        merged["q_high"] = q_high
    return merged


def _safe_canonical_robot_key(name: str) -> str:
    try:
        return str(canonicalize_identity(raw_robot_name=str(name)))
    except Exception:
        return str(name)


def _merge_named_stats(base: dict | None, new: dict | None, *, key_normalizer=None) -> dict:
    grouped: dict[str, list[dict]] = {}
    for source in (base, new):
        if not isinstance(source, dict):
            continue
        for key, value in source.items():
            if not isinstance(value, dict):
                continue
            normalized_key = str(key)
            if key_normalizer is not None:
                normalized = key_normalizer(key)
                if normalized:
                    normalized_key = str(normalized)
            grouped.setdefault(normalized_key, []).append(dict(value))

    out: dict[str, dict] = {}
    for key, entries in grouped.items():
        if not entries:
            continue
        merged_entry = dict(entries[0])
        for entry in entries[1:]:
            merged_entry = _merge_stat_entry(merged_entry, entry)
        out[str(key)] = merged_entry
    return out


def _merge_meta(base_meta: dict | None, new_meta: dict | None, *, base_norm_path: str) -> dict:
    merged = {}
    if isinstance(base_meta, dict):
        merged.update(base_meta)
    if isinstance(new_meta, dict):
        merged.update(new_meta)
    # Preserve the base temporal contract and record source-local rates separately.
    delta_source_interface: dict[str, Any] = {}
    for key in ("target_action_fps", "chunk_size", "chunk_size_semantics"):
        if (
            isinstance(base_meta, dict)
            and key in base_meta
            and isinstance(new_meta, dict)
            and key in new_meta
        ):
            if new_meta[key] != base_meta[key]:
                delta_source_interface[key] = new_meta[key]
            merged[key] = base_meta[key]
    if delta_source_interface:
        if isinstance(new_meta, dict) and new_meta.get("manifest"):
            delta_source_interface["manifest"] = new_meta["manifest"]
        merged["delta_source_interface"] = delta_source_interface
    base_rel = _safe_relpath(base_norm_path)
    merged["base_norm"] = base_rel
    merged["merge_strategy"] = "base_norm_plus_manifest_delta"
    merged_from = []
    if isinstance(base_meta, dict) and isinstance(base_meta.get("merged_from"), list):
        merged_from.extend(str(x) for x in base_meta.get("merged_from", []))
    if base_rel not in merged_from:
        merged_from.append(base_rel)
    merged["merged_from"] = merged_from
    source_manifests: list[str] = []
    for meta in (base_meta, new_meta):
        if not isinstance(meta, dict):
            continue
        values = meta.get("source_manifests")
        if isinstance(values, list):
            candidates = values
        else:
            candidates = [meta.get("manifest")]
        for value in candidates:
            if value and str(value) not in source_manifests:
                source_manifests.append(str(value))
    if source_manifests:
        merged["source_manifests"] = source_manifests

    split_jsons: list[str] = []
    for meta in (base_meta, new_meta):
        if not isinstance(meta, dict):
            continue
        for value in meta.get("split_jsons", []) or []:
            if value and str(value) not in split_jsons:
                split_jsons.append(str(value))
    merged["split_jsons"] = split_jsons
    return merged


def _merge_norm_payload(base_payload: dict, new_payload: dict, *, base_norm_path: str) -> dict:
    merged = _merge_stat_entry(base_payload, new_payload)
    for key in (
        "action_layout",
        "joint_hand_representation",
        "joint_representation",
        "hand_representation",
    ):
        if key in new_payload:
            merged[key] = new_payload[key]
        elif key in base_payload:
            merged[key] = base_payload[key]

    base_by_robot = base_payload.get("by_robot") if isinstance(base_payload, dict) else None
    new_by_robot = new_payload.get("by_robot") if isinstance(new_payload, dict) else None
    merged_by_robot = _merge_named_stats(base_by_robot, new_by_robot, key_normalizer=_safe_canonical_robot_key)
    if merged_by_robot:
        merged["by_robot"] = merged_by_robot

    base_by_tag = base_payload.get("by_tag") if isinstance(base_payload, dict) else None
    new_by_tag = new_payload.get("by_tag") if isinstance(new_payload, dict) else None
    merged_by_tag = _merge_named_stats(base_by_tag, new_by_tag)
    if merged_by_tag:
        merged["by_tag"] = merged_by_tag

    per_source: dict[str, Any] = {}
    if isinstance(base_payload.get("per_source"), dict):
        per_source.update(base_payload.get("per_source", {}))
    if isinstance(new_payload.get("per_source"), dict):
        per_source.update(new_payload.get("per_source", {}))
    if per_source:
        merged["per_source"] = per_source

    merged["meta"] = _merge_meta(base_payload.get("meta"), new_payload.get("meta"), base_norm_path=base_norm_path)
    merged["meta"]["quantile_merge"] = "approximate_weighted_by_count_per_dim"
    return merged


def _add_args(parser: argparse.ArgumentParser, specs: list[tuple[tuple[str, ...], dict]]) -> None:
    for flags, kwargs in specs:
        parser.add_argument(*flags, **kwargs)


def _split_list(values: list[str] | None) -> list[str]:
    items: list[str] = []
    for v in values or []:
        if not isinstance(v, str):
            continue
        for part in v.split(","):
            part = part.strip()
            if part:
                items.append(part)
    return items


_TRAINING_CONFIG_SEMANTIC_OVERRIDE_FLAGS = frozenset(
    {
        "--manifest",
        "--split-json",
        "--split-jsons",
        "--split-apply-tags",
        "--chunk-size",
        "--action-dim",
        "--action-layout",
        "--add-joint-in-action",
        "--no-add-joint-in-action",
        "--target-action-fps",
        "--action-fraction",
        "--max-rows-per-source",
        "--task-fraction",
        "--max-tasks-per-source",
        "--task-strategy",
        "--index-strategy",
        "--index-stride",
        "--seed",
        "--include-sources",
        "--norm-quantile-low",
        "--norm-quantile-high",
        "--clean-split",
        "--base-norm",
    }
)


def _validate_training_config_cli_overrides(argv: list[str]) -> None:
    explicit_flags = {
        argument.split("=", 1)[0]
        for argument in argv
        if str(argument).startswith("--")
    }
    forbidden = sorted(
        explicit_flags & _TRAINING_CONFIG_SEMANTIC_OVERRIDE_FLAGS
    )
    if forbidden:
        raise SystemExit(
            "--training-config owns action, pool, and norm policy semantics; "
            "remove these overrides: "
            + ", ".join(forbidden)
        )


def _apply_exact_dataset_plan_norm_policy(
    args: Any,
    *,
    data_config: Any,
    source_count: int,
) -> None:
    statistics_fraction = getattr(args, "statistics_sample_fraction", None)
    statistics_fraction = 1.0 if statistics_fraction is None else float(statistics_fraction)
    if not math.isfinite(statistics_fraction) or not 0.0 < statistics_fraction <= 1.0:
        raise SystemExit("statistics sample fraction must be finite and within (0, 1]")
    if getattr(args, "statistics_out", None) and statistics_fraction != 1.0:
        raise SystemExit("Disjoint moment shards require the complete selected population")
    if not data_config.lazy_data:
        raise ValueError("LeRobot statistics require lazy loading")
    if data_config.norm_max_items is not None:
        raise SystemExit(
            "--training-config exact norm does not support data.norm.max_items; "
            "set it to null so the complete resolved train pool is measured"
        )
    args.chunk_size = int(data_config.future_action_steps)
    args.action_dim = int(data_config.max_action_dim)
    args.action_layout = str(data_config.action_layout)
    args.add_joint_in_action = bool(data_config.add_joint_in_action)
    args.target_action_fps = data_config.target_action_fps
    args.action_fraction = statistics_fraction
    args.task_fraction = 1.0
    args.max_rows_per_source = sys.maxsize
    args.max_tasks_per_source = max(int(source_count), 1)
    args.index_strategy = "first" if statistics_fraction == 1.0 else "random"
    args.index_stride = 0
    args.seed = int(data_config.seed)
    args.norm_quantile_low = float(data_config.norm_quantile_low)
    args.norm_quantile_high = float(data_config.norm_quantile_high)


def _sample_indices(
    n: int,
    *,
    action_fraction: float,
    index_strategy: str,
    index_stride: int,
    seed: int,
    chunk_size: int,
) -> tuple[list[int] | range, int]:
    if n <= 0:
        return [], 0
    frac = max(0.0, min(1.0, float(action_fraction)))
    stride = int(index_stride)
    if stride <= 0:
        stride = int(chunk_size)
    stride = max(1, stride)

    base_indices = range(0, int(n), stride)
    base_len = int(len(base_indices))
    if base_len <= 0:
        return [], 0

    max_items = max(1, int(math.ceil(base_len * frac)))
    max_items = min(max_items, base_len)

    strategy = str(index_strategy).lower().strip()
    if strategy == "first":
        indices = base_indices[:max_items]
    elif strategy == "random":
        rng = random.Random(int(seed))
        indices = base_indices if max_items >= base_len else rng.sample(base_indices, k=max_items)
    elif strategy == "strided_random_offset":
        if max_items >= base_len:
            indices = base_indices
        else:
            # Keep indices monotonic to preserve parquet/cache locality while
            # covering the full index range with a random global phase.
            spacing = float(base_len) / float(max_items)
            rng = random.Random(int(seed))
            offset = rng.random() * spacing
            chosen_pos: list[int] = []
            used_pos: set[int] = set()
            for k in range(max_items):
                pos = int(math.floor(offset + float(k) * spacing))
                pos = max(0, min(pos, base_len - 1))
                if pos in used_pos:
                    left = pos - 1
                    right = pos + 1
                    while True:
                        moved = False
                        if right < base_len and right not in used_pos:
                            pos = right
                            moved = True
                        elif left >= 0 and left not in used_pos:
                            pos = left
                            moved = True
                        if moved:
                            break
                        left -= 1
                        right += 1
                used_pos.add(pos)
                chosen_pos.append(pos)
            chosen_pos.sort()
            indices = [base_indices[pos] for pos in chosen_pos]
    else:
        raise ValueError(f"Unknown index_strategy: {index_strategy}")
    return indices, int(max_items)


class _EpisodeStrideIndices(Sequence[int]):
    """Compact global indices for episode-local non-overlapping windows."""

    def __init__(
        self,
        episode_spans: Sequence[tuple[int, int]],
        *,
        stride: int,
    ) -> None:
        self.stride = max(1, int(stride))
        self.episode_spans: tuple[tuple[int, int], ...] = tuple(
            (int(start), int(length))
            for start, length in episode_spans
            if int(length) > 0
        )
        prefix = [0]
        for _, length in self.episode_spans:
            prefix.append(
                prefix[-1] + int(math.ceil(int(length) / self.stride))
            )
        self.prefix: tuple[int, ...] = tuple(prefix)

    def __len__(self) -> int:
        return int(self.prefix[-1]) if self.prefix else 0

    def __getitem__(self, index: int | slice) -> int | list[int]:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return [int(self[pos]) for pos in range(start, stop, step)]
        pos = int(index)
        if pos < 0:
            pos += len(self)
        if pos < 0 or pos >= len(self):
            raise IndexError(pos)
        episode_pos = bisect.bisect_right(self.prefix, pos) - 1
        local_window = pos - int(self.prefix[episode_pos])
        episode_start, _ = self.episode_spans[episode_pos]
        return int(episode_start + local_window * self.stride)


def _wrapper_episode_spans(wrapper: Any) -> list[tuple[int, int]] | None:
    """Return episode spans in one loaded child dataset's local index space."""

    ranges = getattr(wrapper, "ranges", None)
    prefix = getattr(wrapper, "prefix", None)
    if isinstance(ranges, list) and isinstance(prefix, list):
        if len(prefix) != len(ranges) + 1:
            return None
        spans = [
            (int(prefix[pos]), int(prefix[pos + 1]) - int(prefix[pos]))
            for pos in range(len(ranges))
        ]
        if sum(length for _, length in spans) != int(len(wrapper)):
            return None
        return spans

    leaf = wrapper
    while hasattr(leaf, "dataset"):
        leaf = leaf.dataset
    lengths = getattr(leaf, "_episode_lengths", None)
    if not isinstance(lengths, list):
        return None
    spans: list[tuple[int, int]] = []
    start = 0
    for length in lengths:
        length = int(length)
        if length <= 0:
            continue
        spans.append((start, length))
        start += length
    if start != int(len(wrapper)):
        return None
    return spans


def _lerobot_episode_stride_indices(
    dataset: Any,
    *,
    stride: int,
) -> _EpisodeStrideIndices | None:
    """Build exact episode-local window anchors for a MultiLeRobotDataset."""

    wrappers = getattr(dataset, "_datasets", None)
    if not isinstance(wrappers, list) or not wrappers:
        return None
    episode_spans: list[tuple[int, int]] = []
    dataset_start = 0
    for wrapper in wrappers:
        local_spans = _wrapper_episode_spans(wrapper)
        if local_spans is None:
            return None
        episode_spans.extend(
            (dataset_start + int(start), int(length))
            for start, length in local_spans
        )
        dataset_start += int(len(wrapper))
    if dataset_start != int(len(dataset)):
        return None
    return _EpisodeStrideIndices(episode_spans, stride=int(stride))


def _extract_action_payload(out):
    action = None
    is_pad = None
    action_dim_mask = None
    robot_name = None
    repo_id = None
    if out is None:
        return None, None, None, None
    if isinstance(out, dict):
        action = out.get("action", None)
        is_pad = out.get("is_pad", None)
        action_dim_mask = out.get("action_dim_mask", None)
        robot_name = out.get("robot_name", None) or out.get("repo_id", None)
        repo_id = out.get("repo_id", None)
        if action is None:
            action = out.get("actions", None)
    elif isinstance(out, (tuple, list)) and len(out) >= 1:
        action = out[0]
        if len(out) >= 2:
            is_pad = out[1]
        if len(out) >= 3:
            action_dim_mask = out[2]
    else:
        action = out

    if action is None:
        return None, None, robot_name, repo_id

    action = _ensure_action_dim(action)
    mask = _normalize_action_dim_mask(action, action_dim_mask)
    if isinstance(out, dict) and out.get("action_component_mask") is not None:
        component = torch.as_tensor(out["action_component_mask"], dtype=torch.bool, device=action.device)
        if component.shape != action.shape:
            raise ValueError("action_component_mask must match action shape for norm statistics")
        mask = component if mask is None else mask & component

    if is_pad is not None:
        if not torch.is_tensor(is_pad):
            is_pad = torch.tensor(is_pad)
        is_pad = is_pad.to(action.device)
        if is_pad.dim() > 1:
            is_pad = is_pad.reshape(-1)
        keep = ~is_pad.bool()
        if keep.numel() == int(action.shape[0]):
            action = action[keep]
            if mask is not None:
                mask = mask[keep]

    if action.numel() == 0:
        return None, None, robot_name, repo_id
    return action, mask, robot_name, repo_id


def _ensure_action_dim(action: torch.Tensor, *, target_dim: int | None = None) -> torch.Tensor:
    if not torch.is_tensor(action):
        action = torch.tensor(action)
    action = action.detach().to(torch.float32)
    if action.dim() == 1:
        action = action.unsqueeze(0)
    elif action.dim() > 2:
        action = action.reshape(-1, action.shape[-1])
    if target_dim is None:
        return action
    d = int(action.shape[-1])
    if d == int(target_dim):
        return action
    if d > int(target_dim):
        return action[:, : int(target_dim)]
    pad = torch.zeros((int(action.shape[0]), int(target_dim) - d), dtype=action.dtype, device=action.device)
    return torch.cat([action, pad], dim=-1)


# ---------------------------------------------------------------------------
# DataLoader wrappers for parallel action loading
# ---------------------------------------------------------------------------

class _ActionOnlySubset(torch.utils.data.Dataset):
    """Read action windows and align their masks in DataLoader workers."""

    def __init__(
        self,
        ds: Any,
        indices: Sequence[int],
        need_meta: bool = False,
        target_rows: int | None = None,
        strict_errors: bool = False,
    ):
        self._ds = ds
        self._indices = indices
        self._need_meta = need_meta
        self._target_rows = int(target_rows) if target_rows is not None else None
        self._strict_errors = bool(strict_errors)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, local_idx: int):
        global_idx = int(self._indices[local_idx])
        try:
            if self._need_meta and hasattr(self._ds, "get_action_only_with_meta"):
                out = self._ds.get_action_only_with_meta(global_idx)
                action, action_dim_mask, robot_name, repo_id = _extract_action_payload(out)
            else:
                action, action_dim_mask, _, _ = _extract_action_payload(self._ds.get_action_only(global_idx))
                robot_name, repo_id = None, None
            if action is not None:
                action, action_dim_mask = _align_action_to_target_rows(
                    action, action_dim_mask, target_rows=self._target_rows,
                )
        except Exception as exc:
            if self._strict_errors:
                raise RuntimeError(
                    "Action-only norm loading failed for dataset index "
                    f"{global_idx}"
                ) from exc
            return None
        if action is None:
            return {"_empty_action_window": True}
        if self._need_meta:
            return {"action": action, "action_dim_mask": action_dim_mask, "robot_name": robot_name, "repo_id": repo_id}
        return {"action": action, "action_dim_mask": action_dim_mask}


def _filter_none_collate(batch: list) -> list:
    """Custom collate: filter None items, keep variable-length tensors as a list (no stacking)."""
    return [item for item in batch if item is not None]


def _make_action_loader(
    ds: Any,
    indices: list[int] | range,
    *,
    num_workers: int,
    prefetch_factor: int = 2,
    batch_size: int = 64,
    need_meta: bool = False,
    target_rows: int | None = None,
    strict_errors: bool = False,
) -> torch.utils.data.DataLoader | None:
    """Build a DataLoader for parallel action loading. Returns None when num_workers <= 0."""
    if num_workers <= 0:
        return None
    wrapper = _ActionOnlySubset(
        ds,
        indices,
        need_meta=need_meta,
        target_rows=target_rows,
        strict_errors=strict_errors,
    )
    kw: dict = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_filter_none_collate,
        shuffle=False,
        persistent_workers=False,
        pin_memory=False,
    )
    if num_workers > 0:
        kw["prefetch_factor"] = prefetch_factor
    return torch.utils.data.DataLoader(wrapper, **kw)


def _select_tasks(
    cfgs: list,
    *,
    task_fraction: float,
    max_tasks: int | None,
    strategy: str,
    seed: int,
    group_key: str,
) -> list:
    if not cfgs:
        return []
    frac = float(task_fraction)
    frac = max(0.0, min(1.0, frac))
    k = max(1, int(math.ceil(len(cfgs) * frac)))
    if max_tasks is not None:
        k = min(k, int(max_tasks))
    if k >= len(cfgs):
        return list(cfgs)

    strategy = str(strategy).lower().strip()
    if strategy == "first":
        return list(cfgs[:k])
    if strategy != "random":
        raise ValueError(f"Unknown task selection strategy: {strategy}")

    stable = int(hashlib.md5(str(group_key).encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(int(seed) + stable)
    return rng.sample(list(cfgs), k=k)


def _match_any_source(src_abs: str, patterns: list[str]) -> bool:
    if not patterns:
        return True
    rel = _safe_relpath(src_abs)
    base = os.path.basename(src_abs)
    for pat in patterns:
        if not pat:
            continue
        if "*" in pat or "?" in pat or "[" in pat:
            if fnmatch.fnmatch(src_abs, pat) or fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(base, pat):
                return True
        if pat in src_abs or pat in rel or pat == base:
            return True
    return False


def _extract_primary_tag(cfg) -> str | None:
    tag = getattr(cfg, "tag", None)
    if tag is None:
        tags = list(getattr(cfg, "tags", None) or [])
        tag = tags[0] if tags else None
    if tag is None:
        tag = getattr(cfg, "repo_id", None)
    if tag is None:
        return None
    return str(tag)


def _build_repo_id_to_tag(cfgs: list) -> dict[str, str]:
    repo_id_to_tag: dict[str, str] = {}
    for cfg in cfgs:
        repo_id = getattr(cfg, "repo_id", None)
        if repo_id is None:
            continue
        norm_repo_id = MultiLeRobotDataset._norm_repo_id(repo_id)
        if norm_repo_id is None:
            continue
        tag = _extract_primary_tag(cfg)
        if tag is None:
            tag = str(repo_id)
        repo_id_to_tag[str(norm_repo_id)] = str(tag)
    return repo_id_to_tag



def _columnwise_quantile(
    data: torch.Tensor,
    q_low: float,
    q_high: float,
    action_dim_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute NumPy quantiles while masking invalid action dimensions."""
    data_np = data.cpu().numpy()
    if action_dim_mask is None:
        qs = np.quantile(data_np, [float(q_low), float(q_high)], axis=0)
        ql = torch.from_numpy(qs[0].astype(np.float32))
        qh = torch.from_numpy(qs[1].astype(np.float32))
        return ql, qh

    mask = _normalize_action_dim_mask(data, action_dim_mask)
    if mask is None:
        qs = np.quantile(data_np, [float(q_low), float(q_high)], axis=0)
        ql = torch.from_numpy(qs[0].astype(np.float32))
        qh = torch.from_numpy(qs[1].astype(np.float32))
        return ql, qh

    mask_np = mask.cpu().numpy().astype(bool, copy=False)
    ql_np = np.zeros((data_np.shape[1],), dtype=np.float32)
    qh_np = np.zeros((data_np.shape[1],), dtype=np.float32)
    for dim in range(int(data_np.shape[1])):
        valid = mask_np[:, dim]
        if not np.any(valid):
            continue
        vals = data_np[valid, dim]
        ql_np[dim] = np.quantile(vals, float(q_low))
        qh_np[dim] = np.quantile(vals, float(q_high))
    ql = torch.from_numpy(ql_np)
    qh = torch.from_numpy(qh_np)
    return ql, qh


@torch.no_grad()
def compute_quantile_for_dataset(
    ds: MultiLeRobotDataset,
    *,
    action_fraction: float,
    max_rows: int,
    index_strategy: str,
    index_stride: int,
    seed: int,
    pbar_prefix: str,
    q_low: float,
    q_high: float,
    group_by_robot: bool = False,
    group_by_tag: bool = False,
    repo_id_to_tag: dict[str, str] | None = None,
    num_workers: int = 0,
    prefetch_factor: int = 2,
    batch_size: int = 64,
    strict_errors: bool = False,
    collect_quantiles: bool = True,
    include_moments: bool = False,
) -> dict:
    n = int(len(ds))
    index_stride_chunk = int(getattr(ds, "_norm_index_stride", getattr(ds, "chunk_size", 1)) or 1)
    episode_indices = getattr(ds, "_norm_episode_indices", None)
    if (
        isinstance(episode_indices, Sequence)
        and float(action_fraction) >= 1.0
        and str(index_strategy).strip().lower() == "first"
        and int(index_stride) <= 0
    ):
        indices = episode_indices
        max_items = int(len(episode_indices))
    else:
        indices, max_items = _sample_indices(
            n,
            action_fraction=action_fraction,
            index_strategy=index_strategy,
            index_stride=index_stride,
            seed=seed,
            chunk_size=index_stride_chunk,
        )
    if max_items <= 0:
        return {"mean": [], "std": [], "min": [], "max": [], "count": 0, "q_low": [], "q_high": []}

    w_state = WelfordState()
    mm_state = MinMaxState()
    buffers: list[torch.Tensor] = []
    buffer_masks: list[torch.Tensor | None] = []
    buffers_by_robot: dict[str, list[torch.Tensor]] = {}
    buffer_masks_by_robot: dict[str, list[torch.Tensor | None]] = {}
    counts_by_robot: dict[str, int] = {}
    buffers_by_tag: dict[str, list[torch.Tensor]] = {}
    buffer_masks_by_tag: dict[str, list[torch.Tensor | None]] = {}
    counts_by_tag: dict[str, int] = {}
    w_by_robot: dict[str, WelfordState] = {}
    mm_by_robot: dict[str, MinMaxState] = {}
    w_by_tag: dict[str, WelfordState] = {}
    mm_by_tag: dict[str, MinMaxState] = {}
    rows = 0
    from tqdm import tqdm

    need_meta = group_by_robot or group_by_tag
    target_rows = int(getattr(ds, "_norm_target_rows", 0) or 0) or None
    loader = _make_action_loader(
        ds, indices, num_workers=num_workers, prefetch_factor=prefetch_factor,
        batch_size=batch_size, need_meta=need_meta,
        target_rows=target_rows, strict_errors=strict_errors,
    )

    def _accumulate_item(action, action_dim_mask, robot_name, repo_id, rows_so_far):
        """Shared accumulation logic for both parallel and sequential paths."""
        if rows_so_far + int(action.shape[0]) > int(max_rows):
            keep_rows = max(0, int(max_rows) - int(rows_so_far))
            if keep_rows <= 0:
                return rows_so_far
            action = action[:keep_rows]
            if action_dim_mask is not None:
                action_dim_mask = _normalize_action_dim_mask(action, action_dim_mask)
        if action.numel() == 0:
            return rows_so_far
        nonlocal w_state, mm_state
        w_state = _welford_update_batch(w_state, action, action_dim_mask)
        mm_state = _minmax_update_batch(mm_state, action, action_dim_mask)
        if collect_quantiles:
            buffers.append(action)
            buffer_masks.append(action_dim_mask)
        if group_by_robot:
            key = str(robot_name) if robot_name is not None else "global"
            if collect_quantiles:
                buffers_by_robot.setdefault(key, []).append(action)
                buffer_masks_by_robot.setdefault(key, []).append(action_dim_mask)
            counts_by_robot[key] = int(counts_by_robot.get(key, 0)) + int(action.shape[0])
            w_by_robot[key] = _welford_update_batch(w_by_robot.get(key, WelfordState()), action, action_dim_mask)
            mm_by_robot[key] = _minmax_update_batch(mm_by_robot.get(key, MinMaxState()), action, action_dim_mask)
        if group_by_tag:
            tag = None
            if repo_id_to_tag and repo_id is not None:
                tag = repo_id_to_tag.get(str(repo_id))
            if tag is None:
                tag = str(repo_id) if repo_id is not None else "unknown"
            if collect_quantiles:
                buffers_by_tag.setdefault(tag, []).append(action)
                buffer_masks_by_tag.setdefault(tag, []).append(action_dim_mask)
            counts_by_tag[tag] = int(counts_by_tag.get(tag, 0)) + int(action.shape[0])
            w_by_tag[tag] = _welford_update_batch(w_by_tag.get(tag, WelfordState()), action, action_dim_mask)
            mm_by_tag[tag] = _minmax_update_batch(mm_by_tag.get(tag, MinMaxState()), action, action_dim_mask)
        return rows_so_far + int(action.shape[0])

    if loader is not None:
        # --- Parallel path via DataLoader ---
        pbar = tqdm(total=int(max_items), desc=pbar_prefix, unit="item")
        try:
            for batch_items in loader:
                if not collect_quantiles:
                    valid_items = [
                        item
                        for item in batch_items
                        if not item.get("_empty_action_window", False)
                    ]
                    batch_rows = sum(
                        int(item["action"].shape[0])
                        for item in valid_items
                    )
                    if (
                        valid_items
                        and rows + batch_rows <= int(max_rows)
                    ):
                        actions: list[torch.Tensor] = []
                        masks: list[torch.Tensor] = []
                        robot_groups: dict[str, list[int]] = {}
                        tag_groups: dict[str, list[int]] = {}
                        for item_pos, item in enumerate(valid_items):
                            action = item["action"]
                            dim_mask = _normalize_action_dim_mask(
                                action,
                                item.get("action_dim_mask"),
                            )
                            if dim_mask is None:
                                dim_mask = torch.ones_like(
                                    action,
                                    dtype=torch.bool,
                                )
                            actions.append(action)
                            masks.append(dim_mask)
                            if need_meta:
                                robot_name = item.get("robot_name")
                                repo_id = item.get("repo_id")
                                robot_key = (
                                    str(robot_name)
                                    if robot_name is not None
                                    else "global"
                                )
                                tag = (
                                    repo_id_to_tag.get(str(repo_id))
                                    if repo_id_to_tag
                                    and repo_id is not None
                                    else None
                                )
                                tag_key = (
                                    str(tag)
                                    if tag is not None
                                    else (
                                        str(repo_id)
                                        if repo_id is not None
                                        else "unknown"
                                    )
                                )
                                robot_groups.setdefault(
                                    robot_key,
                                    [],
                                ).append(item_pos)
                                tag_groups.setdefault(
                                    tag_key,
                                    [],
                                ).append(item_pos)

                        action_batch = torch.cat(actions, dim=0)
                        mask_batch = torch.cat(masks, dim=0)
                        w_state = _welford_update_batch(
                            w_state,
                            action_batch,
                            mask_batch,
                        )
                        mm_state = _minmax_update_batch(
                            mm_state,
                            action_batch,
                            mask_batch,
                        )
                        if group_by_robot:
                            for key, positions in robot_groups.items():
                                group_action = torch.cat(
                                    [actions[pos] for pos in positions],
                                    dim=0,
                                )
                                group_mask = torch.cat(
                                    [masks[pos] for pos in positions],
                                    dim=0,
                                )
                                counts_by_robot[key] = int(
                                    counts_by_robot.get(key, 0)
                                ) + int(group_action.shape[0])
                                w_by_robot[key] = _welford_update_batch(
                                    w_by_robot.get(key, WelfordState()),
                                    group_action,
                                    group_mask,
                                )
                                mm_by_robot[key] = _minmax_update_batch(
                                    mm_by_robot.get(key, MinMaxState()),
                                    group_action,
                                    group_mask,
                                )
                        if group_by_tag:
                            for key, positions in tag_groups.items():
                                group_action = torch.cat(
                                    [actions[pos] for pos in positions],
                                    dim=0,
                                )
                                group_mask = torch.cat(
                                    [masks[pos] for pos in positions],
                                    dim=0,
                                )
                                counts_by_tag[key] = int(
                                    counts_by_tag.get(key, 0)
                                ) + int(group_action.shape[0])
                                w_by_tag[key] = _welford_update_batch(
                                    w_by_tag.get(key, WelfordState()),
                                    group_action,
                                    group_mask,
                                )
                                mm_by_tag[key] = _minmax_update_batch(
                                    mm_by_tag.get(key, MinMaxState()),
                                    group_action,
                                    group_mask,
                                )
                        rows += int(action_batch.shape[0])
                        pbar.update(len(batch_items))
                        pbar.set_postfix(rows=rows)
                        continue

                processed_items = 0
                for item in batch_items:
                    if rows >= int(max_rows):
                        break
                    if item.get("_empty_action_window", False):
                        processed_items += 1
                        continue
                    if need_meta:
                        # clone() releases the DataLoader worker's shared-memory file descriptor.
                        # Quantile mode retains tensors in buffers and otherwise exhausts /dev/shm.
                        action = item["action"].clone()
                        action_dim_mask = item.get("action_dim_mask")
                        if torch.is_tensor(action_dim_mask):
                            action_dim_mask = action_dim_mask.clone()
                        robot_name = item.get("robot_name")
                        repo_id = item.get("repo_id")
                    else:
                        action = item["action"].clone()
                        action_dim_mask = item.get("action_dim_mask")
                        if torch.is_tensor(action_dim_mask):
                            action_dim_mask = action_dim_mask.clone()
                        robot_name = None
                        repo_id = None
                    rows = _accumulate_item(action, action_dim_mask, robot_name, repo_id, rows)
                    processed_items += 1
                if processed_items:
                    pbar.update(processed_items)
                    pbar.set_postfix(rows=rows)
                if rows >= int(max_rows):
                    break
        finally:
            pbar.close()
    else:
        # --- Original sequential path ---
        pbar = tqdm(total=int(max_items), desc=pbar_prefix, unit="item")
        try:
            for i in indices:
                if rows >= int(max_rows):
                    break
                if need_meta and hasattr(ds, "get_action_only_with_meta"):
                    out = ds.get_action_only_with_meta(int(i))
                    action, action_dim_mask, robot_name, repo_id = _extract_action_payload(out)
                    if action is not None:
                        action, action_dim_mask = _align_action_to_target_rows(
                            action,
                            action_dim_mask,
                            target_rows=target_rows,
                        )
                else:
                    action, action_dim_mask, _, _ = _extract_action_payload(ds.get_action_only(int(i)))
                    if action is not None:
                        action, action_dim_mask = _align_action_to_target_rows(
                            action,
                            action_dim_mask,
                            target_rows=target_rows,
                        )
                    robot_name = None
                    repo_id = None
                if action is None:
                    pbar.update(1)
                    continue
                rows = _accumulate_item(action, action_dim_mask, robot_name, repo_id, rows)
                pbar.update(1)
                pbar.set_postfix(rows=rows)
                if rows >= int(max_rows):
                    break
        finally:
            pbar.close()

    if rows <= 0:
        return {"mean": [], "std": [], "min": [], "max": [], "count": 0, "q_low": [], "q_high": []}

    out = _finalize_full_stats(w_state, mm_state)
    if include_moments:
        from tools.data.norm.moments import moment_payload

        out["moments"] = moment_payload(w_state.sum, w_state.sumsq, w_state.count_per_dim,
                                       w_state.count, mm_state.min, mm_state.max)
    if collect_quantiles:
        data = torch.cat(buffers, dim=0)
        mask = None
        if any(m is not None for m in buffer_masks):
            mask = torch.cat(
                [
                    _normalize_action_dim_mask(action_chunk, chunk_mask)
                    if chunk_mask is not None
                    else torch.ones_like(action_chunk, dtype=torch.bool)
                    for action_chunk, chunk_mask in zip(
                        buffers,
                        buffer_masks,
                    )
                ],
                dim=0,
            )
        buffers.clear()
        buffer_masks.clear()
        ql, qh = _columnwise_quantile(
            data,
            q_low,
            q_high,
            action_dim_mask=mask,
        )
        del data
        del mask
        out["q_low"] = ql.to(torch.float32).tolist()
        out["q_high"] = qh.to(torch.float32).tolist()
    if group_by_robot and w_by_robot:
        by_robot: dict[str, dict] = {}
        for key in w_by_robot:
            entry = _finalize_full_stats(w_by_robot.get(str(key), WelfordState()), mm_by_robot.get(str(key), MinMaxState()))
            if collect_quantiles:
                buf = buffers_by_robot.get(key, [])
                data_k = torch.cat(buf, dim=0)
                masks_k = buffer_masks_by_robot.get(key, [])
                mask_k = None
                if any(m is not None for m in masks_k):
                    mask_k = torch.cat([
                        _normalize_action_dim_mask(action_chunk, chunk_mask)
                        if chunk_mask is not None
                        else torch.ones_like(action_chunk, dtype=torch.bool)
                        for action_chunk, chunk_mask in zip(buf, masks_k)
                    ], dim=0)
                ql_k, qh_k = _columnwise_quantile(
                    data_k,
                    q_low,
                    q_high,
                    action_dim_mask=mask_k,
                )
                entry["q_low"] = ql_k.to(torch.float32).tolist()
                entry["q_high"] = qh_k.to(torch.float32).tolist()
            # Preserve the exact collected row count for this group when available.
            entry["count"] = int(counts_by_robot.get(key, int(entry.get("count", 0) or 0)))
            by_robot[str(key)] = entry
        if by_robot:
            out["by_robot"] = by_robot
    if group_by_tag and w_by_tag:
        by_tag: dict[str, dict] = {}
        for key in w_by_tag:
            entry = _finalize_full_stats(w_by_tag.get(str(key), WelfordState()), mm_by_tag.get(str(key), MinMaxState()))
            if collect_quantiles:
                buf = buffers_by_tag.get(key, [])
                data_k = torch.cat(buf, dim=0)
                masks_k = buffer_masks_by_tag.get(key, [])
                mask_k = None
                if any(m is not None for m in masks_k):
                    mask_k = torch.cat([
                        _normalize_action_dim_mask(action_chunk, chunk_mask)
                        if chunk_mask is not None
                        else torch.ones_like(action_chunk, dtype=torch.bool)
                        for action_chunk, chunk_mask in zip(buf, masks_k)
                    ], dim=0)
                ql_k, qh_k = _columnwise_quantile(
                    data_k,
                    q_low,
                    q_high,
                    action_dim_mask=mask_k,
                )
                entry["q_low"] = ql_k.to(torch.float32).tolist()
                entry["q_high"] = qh_k.to(torch.float32).tolist()
            entry["count"] = int(counts_by_tag.get(key, int(entry.get("count", 0) or 0)))
            by_tag[str(key)] = entry
        if by_tag:
            out["by_tag"] = by_tag
    return out


def _split_yaml_source_candidates(patterns: list[str]) -> list[str]:
    extra_sources: list[str] = []
    for pattern in patterns:
        p = os.path.expanduser(str(pattern).strip())
        if not p.endswith(".yaml"):
            continue
        p_abs = os.path.abspath(p)
        if os.path.isfile(p_abs):
            extra_sources.append(p_abs)
    return list(dict.fromkeys(extra_sources))


def _load_data_configs_from_manifest(manifest: str, *, extra_sources: list[str] | None = None):
    """
    Load full data configs from a manifest yaml and optional extra yaml sources.
    Applies lerobot_overrides + lerobot_policies (train split).
    """
    args = SimpleNamespace(
        data_paths=[manifest] + list(extra_sources or []),
        data_path=None,
        _lerobot_runtime_policies=[],
        _route_index_filter=None,
    )
    cfg = WanDatasetBase._load_data_configs(args)
    split_norm = WanDatasetBase._normalize_split("train")
    # NOTE: We intentionally do not apply split_jsons here; the caller may inject episodes for speed.

    WanDatasetBase._apply_lerobot_overrides(cfg)
    WanDatasetBase._apply_lerobot_policies(cfg, split=split_norm)
    return cfg


def _load_clean_sets(clean_split_path: str) -> dict[str, list[Any]]:
    with open(clean_split_path, "r", encoding="utf-8") as f:
        clean_data = json.load(f)
    clean_sets: dict[str, list[Any]] = {}
    for repo_id, value in clean_data.items():
        if isinstance(value, list):
            clean_sets[str(repo_id)] = list(value)
            continue
        if isinstance(value, dict):
            merged = list(value.get("ok", []) or []) + list(value.get("soft_fail", []) or [])
            clean_sets[str(repo_id)] = merged
    return clean_sets


def _apply_clean_split_to_lerobot_cfgs(lerobot_cfgs: list[Any], clean_sets: dict[str, list[Any]]) -> int:
    applied = 0
    for cfg in lerobot_cfgs:
        repo_id = getattr(cfg, "repo_id", None)
        if not repo_id or repo_id not in clean_sets:
            continue
        cfg.selection.episodes = sorted(int(value) for value in clean_sets[repo_id])
        applied += 1
    return applied


def _drop_empty_episode_lerobot_cfgs(lerobot_cfgs: list[Any], *, reason: str) -> list[Any]:
    kept: list[Any] = []
    skipped = 0
    for cfg in lerobot_cfgs:
        episodes = cfg.selection.episodes
        if episodes is not None and len(episodes) == 0:
            skipped += 1
            print(
                "[source] skip lerobot repo with empty episode selection "
                f"after {reason}: repo_id={getattr(cfg, 'repo_id', None)} tag={getattr(cfg, 'tag', None)}"
            )
            continue
        kept.append(cfg)
    if skipped:
        print(f"[source] skipped {skipped} lerobot configs with empty episode selection after {reason}")
    return kept


def _leaf_source_fps(leaf_ds: Any, *, fallback: float) -> float:
    if hasattr(leaf_ds, "fps"):
        try:
            return float(getattr(leaf_ds, "fps", fallback) or fallback)
        except Exception:
            pass
    meta = getattr(leaf_ds, "meta", None)
    try:
        return float(getattr(meta, "fps", fallback) or fallback)
    except Exception:
        return float(fallback)


def _leaf_norm_chunking_info(leaf_ds: Any, *, target_action_fps: float) -> dict[str, Any]:
    transform = getattr(leaf_ds, "action_transform", None)
    if transform is not None:
        return {
            "source_fps": _leaf_source_fps(leaf_ds, fallback=float(target_action_fps)),
            "target_fps": float(target_action_fps),
            "action_frame_offset": int(getattr(transform, "action_frame_offset", 1)),
            "resamples_to_target_fps": bool(getattr(transform, "resamples_to_target_fps", False)),
            "chunking_source": "action_transform",
            "post_transform_length": "transform_defined",
        }
    return {
        "source_fps": _leaf_source_fps(leaf_ds, fallback=float(target_action_fps)),
        "target_fps": float(target_action_fps),
        "action_frame_offset": 0,
        "resamples_to_target_fps": False,
        "chunking_source": "raw_action",
        "post_transform_length": "raw_sequence",
    }


def _target_chunk_to_source_query_steps(
    *,
    target_steps: int,
    source_fps: float,
    target_fps: float,
    action_frame_offset: int,
    resamples_to_target_fps: bool,
) -> int:
    if int(target_steps) <= 0:
        return max(1, int(action_frame_offset))
    if (not bool(resamples_to_target_fps)) or float(source_fps) <= 0 or float(target_fps) <= 0:
        source_steps = int(target_steps)
    else:
        source_steps = int(round(float(target_steps) * float(source_fps) / float(target_fps)))
    return max(1, int(source_steps) + max(0, int(action_frame_offset)))


def _resize_lerobot_leaf_chunks_for_target_action_steps(ds: Any, *, target_steps: int, target_action_fps: float) -> dict[str, Any]:
    """Make norm `--chunk-size` mean emitted target-action rows, matching WAN training."""
    leaf_wrappers = list(getattr(ds, "_datasets", []) or [])
    if not leaf_wrappers:
        leaf_wrappers = [ds]

    leaf_infos: list[dict[str, Any]] = []
    query_sizes: list[int] = []
    stride_sizes: list[int] = []
    for wrapper in leaf_wrappers:
        leaf = ds._unwrap_leaf_dataset(wrapper) if hasattr(ds, "_unwrap_leaf_dataset") else wrapper
        if not hasattr(leaf, "chunk_size"):
            continue
        info = _leaf_norm_chunking_info(leaf, target_action_fps=float(target_action_fps))
        offset = int(info["action_frame_offset"])
        resamples = bool(info["resamples_to_target_fps"])
        source_fps = float(info["source_fps"])
        target_fps = float(info["target_fps"])
        query_size = _target_chunk_to_source_query_steps(
            target_steps=int(target_steps),
            source_fps=float(source_fps),
            target_fps=float(target_fps),
            action_frame_offset=offset,
            resamples_to_target_fps=resamples,
        )
        leaf.chunk_size = int(query_size)
        query_sizes.append(int(query_size))
        stride_sizes.append(max(1, int(query_size) - max(0, int(offset))))
        leaf_infos.append(
            {
                "repo_id": str(getattr(leaf, "repo_id", "") or ""),
                "source_fps": float(source_fps),
                "target_action_fps": float(target_fps),
                "query_chunk_size": int(query_size),
                "action_frame_offset": int(offset),
                "resamples_to_target_fps": bool(resamples),
                "chunking_source": str(info["chunking_source"]),
                "post_transform_length": str(info["post_transform_length"]),
            }
        )

    if not query_sizes:
        return {
            "target_chunk_size": int(target_steps),
            "target_chunk_size_semantics": "emitted_target_action_rows",
            "target_action_fps": float(target_action_fps),
            "leaves": [],
        }

    # Keep index sampling non-overlapping in source time, while leaf.chunk_size stores source query length.
    stride = min(stride_sizes)
    setattr(ds, "_norm_index_stride", int(stride))
    setattr(ds, "_norm_target_rows", int(target_steps))
    episode_indices = _lerobot_episode_stride_indices(
        ds,
        stride=int(stride),
    )
    if episode_indices is not None:
        setattr(ds, "_norm_episode_indices", episode_indices)
    return {
        "target_chunk_size": int(target_steps),
        "target_chunk_size_semantics": "emitted_target_action_rows",
        "target_action_fps": float(target_action_fps),
        "target_row_alignment": "training_truncate_or_pad_after_transform",
        "index_stride": int(stride),
        "index_alignment": (
            "episode_local"
            if episode_indices is not None
            else "global_fallback"
        ),
        "query_chunk_sizes": sorted(set(query_sizes)),
        "source_stride_sizes": sorted(set(stride_sizes)),
        "leaves": leaf_infos,
    }


def _norm_chunk_meta(ds: Any) -> Any:
    meta = getattr(ds, "_norm_chunk_meta", None)
    if meta is not None:
        return meta
    child_meta = []
    for child in getattr(ds, "datasets", []) or []:
        cm = _norm_chunk_meta(child)
        if cm is not None:
            child_meta.append(cm)
    if child_meta:
        return {"children": child_meta}
    return None


def _norm_args_for_source_configs(args: Any, configs: list[Any]) -> Any:
    """Apply one DatasetPlan source runtime profile to an action-only norm build."""

    profiles = {
        (
            str(profile["source_id"]),
            float(profile["target_action_fps"]),
            int(profile["future_action_steps"]),
            profile.get("clip_anchor_stride"),
            tuple(profile["target_image_size"]) if profile.get("target_image_size") is not None else None,
        )
        for config in configs
        for profile in [getattr(config, "_norm_runtime_profile", None)]
        if isinstance(profile, dict)
    }
    if not profiles:
        return args
    if len(profiles) != 1:
        raise ValueError(
            "DATA_PLAN_NORM_SOURCE_PROFILE_MIXED: one norm source group resolved "
            f"multiple runtime profiles: {sorted(profiles, key=repr)}"
        )
    source_id, target_action_fps, future_action_steps, clip_anchor_stride, target_image_size = next(iter(profiles))
    resolved = copy.copy(args)
    resolved.target_action_fps = float(target_action_fps)
    resolved.chunk_size = int(future_action_steps)
    resolved._norm_source_id = str(source_id)
    resolved.target_image_size = target_image_size
    if clip_anchor_stride is not None:
        resolved._norm_clip_anchor_stride = int(clip_anchor_stride)
    return resolved


def _bind_exact_norm_anchors(dataset, *, stride, metadata):
    """Match the runtime source-global stride, independently of action horizon."""
    from tools.data.norm.moments import ACTION_ANCHOR_POLICY

    if int(stride) < 1:
        raise ValueError("Exact norm clip anchor stride must be positive")
    dataset._norm_episode_indices = range(0, len(dataset), int(stride))
    dataset._norm_index_stride = int(stride)
    metadata.update(index_stride=int(stride), index_alignment=ACTION_ANCHOR_POLICY)


def _build_source_dataset(entry: dict[str, list[Any]], *, args) -> tuple[Any | None, dict[str, str]]:
    lerobot_cfgs = list(entry.get("lerobot", []) or [])
    if not lerobot_cfgs:
        return None, {}
    lerobot_ds = MultiLeRobotDataset(
        data_configs=lerobot_cfgs,
        state_mode="MEAN_STD",
        image_transforms=None,
        target_image_size=getattr(args, "target_image_size", None),
        download_videos=False,
        video_backend=None,
        chunk_size=int(args.chunk_size),
        split="train",
        lazy=True,
        add_joint_in_action=bool(args.add_joint_in_action),
        target_action_fps=getattr(args, "target_action_fps", None),
        action_dim=int(getattr(args, "action_dim", 162) or 162),
        action_layout=str(getattr(args, "action_layout", "extended_hand_162") or "extended_hand_162"),
    )
    norm_chunk_meta = _resize_lerobot_leaf_chunks_for_target_action_steps(
        lerobot_ds,
        target_steps=int(args.chunk_size),
        target_action_fps=float(getattr(args, "target_action_fps", 30.0) or 30.0),
    )
    if hasattr(args, "_norm_clip_anchor_stride"):
        _bind_exact_norm_anchors(lerobot_ds, stride=args._norm_clip_anchor_stride, metadata=norm_chunk_meta)
    if norm_chunk_meta:
        setattr(lerobot_ds, "_norm_chunk_meta", norm_chunk_meta)
    return lerobot_ds, _build_repo_id_to_tag(lerobot_cfgs)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute action norm stats (real mean/std/min/max + optional q_low/q_high) from a sampling manifest yaml."
    )
    _add_args(
        parser,
        [
            (("--training-config",), dict(
                type=str,
                default=None,
                help=(
                    "Canonical training YAML whose DatasetPlan owns exact source-scoped "
                    "train membership and norm compatibility metadata. When set, it "
                    "overrides manifest/split/source-selection inputs."
                ),
            )),
            (("--manifest",), dict(type=str, default=None, help="Path to sampling manifest yaml (with data_paths/lerobot_policies).")),
            (("--split-json",), dict(type=str, default=None, help="Optional split json applied before norm computation (train split).")),
            (("--split-jsons",), dict(type=str, nargs="*", default=[], help="Optional additional split jsons applied before norm computation.")),
            (("--split-apply-tags",), dict(type=str, nargs="*", default=[], help="Only apply split jsons to these lerobot tags. Empty means apply to all.")),
            (
                ("--chunk-size",),
                dict(
                    type=int,
                    default=60,
                    help="Final emitted target-action rows per sampled window, matching training chunk_size.",
                ),
            ),
            (("--action-dim",), dict(type=int, default=162, help="Target unified action dim for norm computation.")),
            (("--action-layout",), dict(type=str, default="extended_hand_162", help="Target unified action layout for norm computation.")),
            (
                ("--add-joint-in-action",),
                dict(
                    action=argparse.BooleanOptionalAction,
                    default=True,
                    help=(
                        "Whether to inject raw arm joint dimensions into the unified action tensor during norm computation. "
                        "Enabled by default; use --no-add-joint-in-action to disable."
                    ),
                ),
            ),
            (
                ("--target-action-fps",),
                dict(
                    type=float,
                    default=None,
                    help=(
                        "Optional target action FPS passed into MultiLeRobotDataset so action transforms "
                        "(for example AgiBot lazy unified action assembly) match training-time resampling."
                    ),
                ),
            ),
            (("--action-fraction",), dict(type=float, default=1.0, help="Fraction of dataset indices to use per source (default: 1.0 = all selected indices).")),
            (("--statistics-sample-fraction",), dict(type=float, default=None,
                help="With --training-config, sample this fraction of action anchors for statistics while retaining the complete train-pool identity. Uses the training seed; does not change train membership.")),
            (("--max-rows-per-source",), dict(type=int, default=1_000_000_000, help="Hard cap on action rows per source (after flattening time).")),
            (("--task-fraction",), dict(type=float, default=1.0, help="Fraction of repo/tasks to load per source yaml (default: 1.0 = all repo/tasks).")),
            (("--max-tasks-per-source",), dict(type=int, default=500, help="Hard cap on number of repo/tasks to load per source yaml.")),
            (("--task-strategy",), dict(type=str, default="random", choices=["first", "random"])),
            (("--index-strategy",), dict(type=str, default="random", choices=["first", "random", "strided_random_offset"])),
            (("--index-stride",), dict(type=int, default=0, help="Stride on dataset indices when sampling windows. 0 means use chunk_size (non-overlapping action chunks).")),
            (("--seed",), dict(type=int, default=42, help="Seed for random selection strategies.")),
            (("--out",), dict(type=str, required=True, help="Output json path.")),
            (("--include-sources",), dict(type=str, action="append", default=[], help="Only process source data-yaml paths matching these patterns (comma-separated or repeatable). Matches basename/relative/absolute path; supports glob.")),
            (("--norm-quantile-low",), dict(type=float, default=0.01, help="Lower quantile (default: 0.01).")),
            (("--norm-quantile-high",), dict(type=float, default=0.99, help="Upper quantile (default: 0.99).")),
            (("--num-workers",), dict(type=int, default=8, help="Number of DataLoader worker processes for parallel action loading. 0 = sequential (original behavior). Recommended: 4-8.")),
            (("--prefetch-factor",), dict(type=int, default=2, help="Number of batches prefetched per worker. Only effective when --num-workers > 0.")),
            (("--loader-batch-size",), dict(type=int, default=1024, help="DataLoader batch size for parallel loading. Only effective when --num-workers > 0.")),
            (("--clean-split",), dict(type=str, default=None,
                help="Path to clean.py split.json (format: {repo_id: [ep_ids]}). "
                     "Only these episodes will be included in norm computation. "
                     "Also accepts split_with_status.json (ok+soft episodes are merged).")),
            (("--base-norm",), dict(type=str, default=None,
                help="Optional existing norm json to merge with the newly computed stats. "
                     "Useful when adding new robot/source stats into an existing merged norm file.")),
            (("--statistics-out",), dict(type=str, default=None,
                help="Write float64 sufficient-statistics sidecar for disjoint mean/std train-pool shards.")),
        ],
    )

    args = parser.parse_args()

    split = "train"
    dataset_plan_inputs = None
    training_config_path = str(getattr(args, "training_config", "") or "").strip()
    if not training_config_path and not args.manifest:
        parser.error("provide --manifest or --training-config")
    if not training_config_path and args.statistics_sample_fraction is not None:
        raise SystemExit("--statistics-sample-fraction requires --training-config; manifest mode uses --action-fraction")
    if training_config_path:
        _validate_training_config_cli_overrides(sys.argv[1:])
        if getattr(args, "base_norm", None) or getattr(args, "clean_split", None):
            raise SystemExit(
                "--training-config computes the complete resolved train pool and "
                "cannot be combined with --base-norm or --clean-split"
            )
        if (
            getattr(args, "split_json", None)
            or list(getattr(args, "split_jsons", None) or [])
            or list(getattr(args, "split_apply_tags", None) or [])
            or list(getattr(args, "include_sources", None) or [])
        ):
            raise SystemExit(
                "--training-config owns sources and source-scoped splits; do not "
                "combine it with split/include-source overrides"
            )
        training_config_path = os.path.abspath(
            os.path.expanduser(training_config_path)
        )
        dataset_plan_inputs = _prepare_dataset_plan_norm_inputs(
            training_config_path
        )
        data_config = dataset_plan_inputs.data_config
        _apply_exact_dataset_plan_norm_policy(
            args,
            data_config=data_config,
            source_count=len(dataset_plan_inputs.lerobot_configs),
        )
        manifest = training_config_path
        include_sources = []
        lerobot_cfgs = list(dataset_plan_inputs.lerobot_configs)
        print(
            "[dataset-plan] exact train pool: "
            f"config={_safe_relpath(training_config_path)} "
            f"digest={dataset_plan_inputs.train_pool_identity['digest']} "
            f"sources={len(data_config.dataset_plan.enabled_sources)}",
            flush=True,
        )
    else:
        manifest = os.path.abspath(os.path.expanduser(args.manifest))
        include_sources = _split_list(getattr(args, "include_sources", None))
        extra_yaml_sources = _split_yaml_source_candidates(include_sources)
        data_cfgs = _load_data_configs_from_manifest(
            manifest,
            extra_sources=extra_yaml_sources,
        )
        lerobot_cfgs = list(
            getattr(data_cfgs, "lerobot_datasets", None) or []
        )

    if not lerobot_cfgs:
        raise SystemExit(f"No datasets found in manifest or extra sources: {manifest}")

    split_json_paths = WanDatasetBase._collect_split_json_paths(args)
    if split_json_paths and lerobot_cfgs:
        split_info = _load_and_merge_lerobot_splits(split_json_paths)
        apply_tags = list(getattr(args, "split_apply_tags", None) or [])
        split_cfg = SourceManifest(lerobot_datasets=lerobot_cfgs)
        _apply_lerobot_split_to_configs(
            split_cfg,
            split_info=split_info,
            split=WanDatasetBase._normalize_split(split),
            apply_tags=apply_tags or None,
        )
        lerobot_cfgs = list(split_cfg.lerobot_datasets)
        lerobot_cfgs = _drop_empty_episode_lerobot_cfgs(lerobot_cfgs, reason="split_json")

    # Apply clean split filter: only include episodes that passed cleaning.
    clean_split_path = getattr(args, "clean_split", None)
    if clean_split_path:
        clean_split_path = os.path.abspath(os.path.expanduser(clean_split_path))
        clean_sets = _load_clean_sets(clean_split_path)
        applied_lerobot = _apply_clean_split_to_lerobot_cfgs(lerobot_cfgs, clean_sets)
        print(
            f"[clean-split] Applied {clean_split_path}: "
            f"lerobot={applied_lerobot}/{len(lerobot_cfgs)}"
        )
        lerobot_cfgs = _drop_empty_episode_lerobot_cfgs(lerobot_cfgs, reason="clean_split")


    # Group by source yaml (the data-*.yaml that introduced each dataset entry).
    by_source: dict[str, dict[str, list[Any]]] = {}
    for c in lerobot_cfgs:
        src = getattr(c, "_source_yaml", None) or "__unknown__"
        src = os.path.abspath(str(src))
        by_source.setdefault(src, {"lerobot": []})["lerobot"].append(c)

    if include_sources:
        by_source = {src: cfgs for src, cfgs in by_source.items() if _match_any_source(src, include_sources)}
        if not by_source:
            raise SystemExit(f"No sources matched --include-sources={include_sources}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Global real stats accumulators (merged across sources).
    global_state = WelfordState()
    global_mm_state = MinMaxState()
    per_source: dict[str, dict] = {}

    sources_sorted = sorted(by_source.keys())
    q_low = float(getattr(args, "norm_quantile_low", 0.01))
    q_high = float(getattr(args, "norm_quantile_high", 0.99))
    if not (0.0 <= q_low < q_high <= 1.0):
        raise SystemExit(f"Invalid quantile range: {q_low}, {q_high}")
    collect_quantiles = (
        dataset_plan_inputs is None
        or str(dataset_plan_inputs.data_config.norm_method)
        .strip()
        .lower()
        in {"q01q99", "q01_q99", "quantile", "percentile"}
    )
    if args.statistics_out and (dataset_plan_inputs is None or collect_quantiles):
        raise ValueError("Statistics export requires an exact training-config mean/std norm pool")
    if args.statistics_out and Path(args.statistics_out).resolve() == out_path.resolve():
        raise ValueError("Statistics sidecar and runtime norm must use different output paths")

    sum_q_low = None
    sum_q_high = None
    sum_count_per_dim = None
    sum_q_low_by_robot: dict[str, np.ndarray] = {}
    sum_q_high_by_robot: dict[str, np.ndarray] = {}
    sum_count_by_robot: dict[str, np.ndarray] = {}
    sum_q_low_by_tag: dict[str, np.ndarray] = {}
    sum_q_high_by_tag: dict[str, np.ndarray] = {}
    sum_count_by_tag: dict[str, np.ndarray] = {}
    # Merge real min/max + mean/std per robot/tag across sources.
    w_by_robot: dict[str, WelfordState] = {}
    mm_by_robot: dict[str, MinMaxState] = {}
    w_by_tag: dict[str, WelfordState] = {}
    mm_by_tag: dict[str, MinMaxState] = {}
    for src_abs in sources_sorted:
        entry = by_source[src_abs]
        lerobot_all = list(entry.get("lerobot", []) or [])
        chosen_lerobot = _select_tasks(
            lerobot_all,
            task_fraction=float(args.task_fraction),
            max_tasks=int(args.max_tasks_per_source) if args.max_tasks_per_source is not None else None,
            strategy=str(args.task_strategy),
            seed=int(args.seed),
            group_key=str(src_abs),
        )
        src_disp = _safe_relpath(src_abs)
        print(
            f"[source] {src_disp}: lerobot {len(lerobot_all)} -> {len(chosen_lerobot)}"
        )

        source_args = _norm_args_for_source_configs(
            args,
            chosen_lerobot,
        )
        ds, repo_id_to_tag = _build_source_dataset(
            {"lerobot": chosen_lerobot},
            args=source_args,
        )
        if ds is None or int(len(ds)) <= 0:
            print(f"[source] skip empty dataset after selection: {src_disp}")
            continue

        st = compute_quantile_for_dataset(
            ds,
            action_fraction=float(args.action_fraction),
            max_rows=int(args.max_rows_per_source),
            index_strategy=str(args.index_strategy),
            index_stride=int(args.index_stride),
            seed=int(args.seed),
            pbar_prefix=f"Norm {Path(src_abs).name}",
            q_low=q_low,
            q_high=q_high,
            group_by_robot=True,
            group_by_tag=True,
            repo_id_to_tag=repo_id_to_tag,
            num_workers=int(args.num_workers),
            prefetch_factor=int(args.prefetch_factor),
            batch_size=int(args.loader_batch_size),
            strict_errors=dataset_plan_inputs is not None,
            collect_quantiles=collect_quantiles,
        )
        per_source[src_disp] = {
            **st,
            "num_lerobot_total": int(len(lerobot_all)),
            "num_lerobot_used": int(len(chosen_lerobot)),
            "norm_chunking": _norm_chunk_meta(ds),
        }
        # Merge real mean/std/min/max across sources.
        global_state = _welford_merge(global_state, _welford_from_stats_dict(st))
        global_mm_state = _minmax_merge(global_mm_state, _minmax_from_stats_dict(st))
        count = int(st.get("count", 0) or 0)
        count_per_dim = st.get("count_per_dim", None)
        if count > 0 and st.get("q_low") and st.get("q_high"):
            ql = np.asarray(st["q_low"], dtype=np.float64)
            qh = np.asarray(st["q_high"], dtype=np.float64)
            if isinstance(count_per_dim, list) and len(count_per_dim) == len(ql):
                cpd = np.asarray(count_per_dim, dtype=np.float64)
            else:
                cpd = np.full_like(ql, float(count), dtype=np.float64)
            sum_q_low = (ql * cpd) if sum_q_low is None else (sum_q_low + ql * cpd)
            sum_q_high = (qh * cpd) if sum_q_high is None else (sum_q_high + qh * cpd)
            sum_count_per_dim = cpd if sum_count_per_dim is None else (sum_count_per_dim + cpd)
        by_robot = st.get("by_robot", None)
        if isinstance(by_robot, dict):
            for robot_name, rst in by_robot.items():
                if not isinstance(rst, dict):
                    continue
                # Merge real stats per robot.
                w_by_robot[str(robot_name)] = _welford_merge(
                    w_by_robot.get(str(robot_name), WelfordState()),
                    _welford_from_stats_dict(rst),
                )
                mm_by_robot[str(robot_name)] = _minmax_merge(
                    mm_by_robot.get(str(robot_name), MinMaxState()),
                    _minmax_from_stats_dict(rst),
                )
                r_count = int(rst.get("count", 0) or 0)
                if r_count <= 0 or not rst.get("q_low") or not rst.get("q_high"):
                    continue
                r_ql = np.asarray(rst["q_low"], dtype=np.float64)
                r_qh = np.asarray(rst["q_high"], dtype=np.float64)
                r_count_per_dim = rst.get("count_per_dim", None)
                if isinstance(r_count_per_dim, list) and len(r_count_per_dim) == len(r_ql):
                    r_cpd = np.asarray(r_count_per_dim, dtype=np.float64)
                else:
                    r_cpd = np.full_like(r_ql, float(r_count), dtype=np.float64)
                sum_q_low_by_robot[str(robot_name)] = (
                    r_ql * r_cpd
                    if str(robot_name) not in sum_q_low_by_robot
                    else (sum_q_low_by_robot[str(robot_name)] + r_ql * r_cpd)
                )
                sum_q_high_by_robot[str(robot_name)] = (
                    r_qh * r_cpd
                    if str(robot_name) not in sum_q_high_by_robot
                    else (sum_q_high_by_robot[str(robot_name)] + r_qh * r_cpd)
                )
                sum_count_by_robot[str(robot_name)] = (
                    r_cpd
                    if str(robot_name) not in sum_count_by_robot
                    else (sum_count_by_robot[str(robot_name)] + r_cpd)
                )
        by_tag = st.get("by_tag", None)
        if isinstance(by_tag, dict):
            for tag_name, rst in by_tag.items():
                if not isinstance(rst, dict):
                    continue
                w_by_tag[str(tag_name)] = _welford_merge(
                    w_by_tag.get(str(tag_name), WelfordState()),
                    _welford_from_stats_dict(rst),
                )
                mm_by_tag[str(tag_name)] = _minmax_merge(
                    mm_by_tag.get(str(tag_name), MinMaxState()),
                    _minmax_from_stats_dict(rst),
                )
                t_count = int(rst.get("count", 0) or 0)
                if t_count <= 0 or not rst.get("q_low") or not rst.get("q_high"):
                    continue
                t_ql = np.asarray(rst["q_low"], dtype=np.float64)
                t_qh = np.asarray(rst["q_high"], dtype=np.float64)
                t_count_per_dim = rst.get("count_per_dim", None)
                if isinstance(t_count_per_dim, list) and len(t_count_per_dim) == len(t_ql):
                    t_cpd = np.asarray(t_count_per_dim, dtype=np.float64)
                else:
                    t_cpd = np.full_like(t_ql, float(t_count), dtype=np.float64)
                sum_q_low_by_tag[str(tag_name)] = (
                    t_ql * t_cpd
                    if str(tag_name) not in sum_q_low_by_tag
                    else (sum_q_low_by_tag[str(tag_name)] + t_ql * t_cpd)
                )
                sum_q_high_by_tag[str(tag_name)] = (
                    t_qh * t_cpd
                    if str(tag_name) not in sum_q_high_by_tag
                    else (sum_q_high_by_tag[str(tag_name)] + t_qh * t_cpd)
                )
                sum_count_by_tag[str(tag_name)] = (
                    t_cpd
                    if str(tag_name) not in sum_count_by_tag
                    else (sum_count_by_tag[str(tag_name)] + t_cpd)
                )

    ql = None
    qh = None
    if collect_quantiles:
        if (
            sum_count_per_dim is None
            or not np.any(sum_count_per_dim > 0)
            or sum_q_low is None
            or sum_q_high is None
        ):
            raise SystemExit("No rows collected for quantile norm.")
        ql = np.divide(
            sum_q_low,
            np.maximum(sum_count_per_dim, 1.0),
            out=np.zeros_like(sum_q_low),
            where=sum_count_per_dim > 0,
        ).astype(np.float32)
        qh = np.divide(
            sum_q_high,
            np.maximum(sum_count_per_dim, 1.0),
            out=np.zeros_like(sum_q_high),
            where=sum_count_per_dim > 0,
        ).astype(np.float32)
    if global_state.count <= 0:
        raise SystemExit("No rows collected for real mean/std.")
    if global_mm_state.count <= 0 or global_mm_state.min is None or global_mm_state.max is None:
        raise SystemExit("No rows collected for real min/max.")
    by_robot_out = {}
    for robot_name in w_by_robot:
        entry = _finalize_full_stats(w_by_robot.get(str(robot_name), WelfordState()), mm_by_robot.get(str(robot_name), MinMaxState()))
        entry["count"] = int(entry.get("count", 0) or 0)
        if collect_quantiles:
            sum_ql = sum_q_low_by_robot.get(robot_name)
            r_count_per_dim = sum_count_by_robot.get(robot_name)
            if (
                sum_ql is None
                or r_count_per_dim is None
                or robot_name not in sum_q_high_by_robot
                or not np.any(r_count_per_dim > 0)
            ):
                continue
            r_ql = np.divide(sum_ql, np.maximum(r_count_per_dim, 1.0), out=np.zeros_like(sum_ql), where=r_count_per_dim > 0).astype(np.float32)
            r_qh = np.divide(sum_q_high_by_robot[robot_name], np.maximum(r_count_per_dim, 1.0), out=np.zeros_like(sum_ql), where=r_count_per_dim > 0).astype(np.float32)
            entry["q_low"] = r_ql.tolist()
            entry["q_high"] = r_qh.tolist()
        by_robot_out[str(robot_name)] = entry
    by_tag_out = {}
    for tag_name in w_by_tag:
        entry = _finalize_full_stats(w_by_tag.get(str(tag_name), WelfordState()), mm_by_tag.get(str(tag_name), MinMaxState()))
        entry["count"] = int(entry.get("count", 0) or 0)
        if collect_quantiles:
            sum_ql = sum_q_low_by_tag.get(tag_name)
            t_count_per_dim = sum_count_by_tag.get(tag_name)
            if (
                sum_ql is None
                or t_count_per_dim is None
                or tag_name not in sum_q_high_by_tag
                or not np.any(t_count_per_dim > 0)
            ):
                continue
            t_ql = np.divide(sum_ql, np.maximum(t_count_per_dim, 1.0), out=np.zeros_like(sum_ql), where=t_count_per_dim > 0).astype(np.float32)
            t_qh = np.divide(sum_q_high_by_tag[tag_name], np.maximum(t_count_per_dim, 1.0), out=np.zeros_like(sum_ql), where=t_count_per_dim > 0).astype(np.float32)
            entry["q_low"] = t_ql.tolist()
            entry["q_high"] = t_qh.tolist()
        by_tag_out[str(tag_name)] = entry
    result = {
        **_finalize_full_stats(global_state, global_mm_state),
        "action_layout": str(getattr(args, "action_layout", "extended_hand_162") or "extended_hand_162"),
        "joint_hand_representation": "relative_to_first",
        "joint_representation": "relative_to_first",
        "hand_representation": "relative_to_first",
        "meta": {
            "method": (
                "all"
                if dataset_plan_inputs is None
                else str(dataset_plan_inputs.data_config.norm_method)
            ),
            "manifest": _safe_relpath(manifest),
            "split": split,
            "chunk_size": int(args.chunk_size),
            "chunk_size_semantics": "emitted_target_action_rows",
            "clean_split": _safe_relpath(clean_split_path) if clean_split_path else None,
            "target_action_fps": None
            if getattr(args, "target_action_fps", None) is None
            else float(getattr(args, "target_action_fps")),
            "action_fraction": float(args.action_fraction),
            "statistics_sample_fraction": float(args.action_fraction),
            "max_rows_per_source": int(args.max_rows_per_source),
            "task_fraction": float(args.task_fraction),
            "max_tasks_per_source": int(args.max_tasks_per_source),
            "task_strategy": str(args.task_strategy),
            "index_strategy": str(args.index_strategy),
            "seed": int(args.seed),
            "num_workers": int(args.num_workers),
            "lazy": True,
            "action_layout": str(getattr(args, "action_layout", "extended_hand_162") or "extended_hand_162"),
            "joint_hand_representation": "relative_to_first",
            "joint_representation": "relative_to_first",
            "hand_representation": "relative_to_first",
            "action_reference_scope": "training_window_first",
            "rotation_representation": "rotvec",
            "split_jsons": [_safe_relpath(str(p)) for p in WanDatasetBase._collect_split_json_paths(args)],
        },
        "per_source": per_source,
        "by_robot": by_robot_out,
        "by_tag": by_tag_out,
    }
    if collect_quantiles:
        assert ql is not None and qh is not None
        result["q_low"] = ql.tolist()
        result["q_high"] = qh.tolist()
        result["meta"]["q_low"] = float(q_low)
        result["meta"]["q_high"] = float(q_high)

    base_norm_path = getattr(args, "base_norm", None)
    if base_norm_path:
        base_norm_path = os.path.abspath(os.path.expanduser(base_norm_path))
        with open(base_norm_path, "r", encoding="utf-8") as f:
            base_payload = json.load(f)
        result = _merge_norm_payload(base_payload, result, base_norm_path=base_norm_path)

    if dataset_plan_inputs is not None:
        from tools.data.norm.moments import ACTION_ANCHOR_POLICY

        result["meta"]["norm_anchor_sampling"] = {
            "policy": ACTION_ANCHOR_POLICY,
            "clip_anchor_stride": int(dataset_plan_inputs.data_config.clip_anchor_stride),
        }
        result = bind_dataset_plan_norm_artifact(
            result,
            args=dataset_plan_inputs.data_config,
            train_pool_identity=dataset_plan_inputs.train_pool_identity,
        )
        _validate_norm_artifact_for_runtime(
            result,
            args=dataset_plan_inputs.data_config,
            train_pool_identity=dataset_plan_inputs.train_pool_identity,
        )
    if args.statistics_out:
        from tools.data.norm.moments import moment_payload, write_statistics

        def raw_moments(state, extrema):
            return moment_payload(state.sum, state.sumsq, state.count_per_dim, state.count, extrema.min, extrema.max)

        from tools.data.norm.merge_statistics import action_sources

        sources = action_sources(dataset_plan_inputs)
        write_statistics(args.statistics_out, {
            "schema": "humaniom.norm_moments.v1", "kind": "action", "sources": sources,
            "interface": {
                **{key: result[key] for key in ("action_layout", "joint_hand_representation", "joint_representation", "hand_representation")},
                "future_action_steps": int(args.chunk_size),
                "target_action_fps": args.target_action_fps,
                "clip_anchor_stride": int(dataset_plan_inputs.data_config.clip_anchor_stride),
                "norm_policy": result["meta"]["norm_policy"]["canonical_payload"],
            },
            "meta": result["meta"], "moments": raw_moments(global_state, global_mm_state),
            "by_robot": {key: raw_moments(value, mm_by_robot[key]) for key, value in w_by_robot.items()},
            "by_tag": {key: raw_moments(value, mm_by_tag[key]) for key, value in w_by_tag.items()}})
    result = action_norm_runtime_artifact(result)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"[ok] wrote norm json: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
