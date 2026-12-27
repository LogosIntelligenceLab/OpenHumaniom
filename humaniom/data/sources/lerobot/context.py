"""Resolved build context and shared helpers for LeRobot source plugins."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lerobot.constants import HF_LEROBOT_HOME

from humaniom.data.config.source import LeRobotSourceConfig
from humaniom.data.path_aliases import resolve_portable_path
from humaniom.data.storage.keep_steps import resolve_keep_steps_path


@dataclass(frozen=True)
class SourceBuildContext:
    """Resolved, user-facing inputs shared by all LeRobot loader branches."""

    data_config: LeRobotSourceConfig
    dataset_root: Path
    data_path: Path
    rank_prefix: str
    image_transforms: Callable | None
    download_videos: bool
    video_backend: str | None
    chunk_size: int
    split: str | None
    lazy: bool
    target_image_size: int | tuple[int, int] | None
    add_joint_in_action: bool
    action_fps: float
    action_dim: int | None
    action_layout: str | None
    keep_steps_path: str | Path | None


def build_source_context(
    *,
    data_config: LeRobotSourceConfig,
    image_transforms: Callable | None,
    download_videos: bool,
    video_backend: str | None,
    chunk_size: int,
    split: str | None,
    lazy: bool,
    target_image_size: int | tuple[int, int] | dict[str, Any] | None,
    add_joint_in_action: bool,
    target_action_fps: float | None,
    action_dim: int | None,
    action_layout: str | None,
) -> SourceBuildContext:
    dataset_root = Path(
        resolve_portable_path(
            data_config.root or HF_LEROBOT_HOME,
            log_prefix="[lerobot][root_alias]",
        )
        or (data_config.root or HF_LEROBOT_HOME)
    )
    data_path = dataset_root / data_config.repo_id
    from humaniom.data.sources.lerobot.loaders.registry import validate_source_root
    from humaniom.data.vision.transforms import source_transforms

    validate_source_root(data_path)
    rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or os.environ.get("SLURM_PROCID")
    rank_prefix = f"[rank{rank}] " if rank is not None else ""
    resolved_target_image_size = resolve_target_image_size(target_image_size, data_config)
    keep_steps_path = resolve_keep_steps_path(
        getattr(data_config, "keep_steps_path", None),
        source_yaml=getattr(data_config, "_source_yaml", None),
        data_root=dataset_root,
    )
    return SourceBuildContext(
        data_config=data_config,
        dataset_root=dataset_root,
        data_path=data_path,
        rank_prefix=rank_prefix,
        image_transforms=source_transforms(image_transforms, getattr(data_config, "meta", None)),
        download_videos=download_videos,
        video_backend=video_backend,
        chunk_size=int(chunk_size),
        split=split,
        lazy=bool(lazy),
        target_image_size=resolved_target_image_size,
        add_joint_in_action=bool(add_joint_in_action),
        action_fps=float(target_action_fps) if target_action_fps is not None else 30.0,
        action_dim=action_dim,
        action_layout=action_layout,
        keep_steps_path=keep_steps_path,
    )


def resolve_target_image_size(
    target_image_size: int | tuple[int, int] | dict[str, Any] | None,
    data_config: LeRobotSourceConfig,
) -> int | tuple[int, int] | None:
    if not isinstance(target_image_size, dict):
        return target_image_size

    resolved_target_image_size = None
    source_yaml = getattr(data_config, "_source_yaml", None)
    if source_yaml:
        source_abs = os.path.abspath(os.path.expanduser(str(source_yaml)))
        resolved_target_image_size = target_image_size.get(source_abs, None)
    if resolved_target_image_size is None:
        resolved_target_image_size = target_image_size.get("__default__", None)
    return resolved_target_image_size


def finalize_source_dataset(dataset: Any, ctx: SourceBuildContext) -> Any:
    """Attach dataset metadata expected by downstream training and evaluation code."""
    data_config = ctx.data_config
    if dataset is not None:
        setattr(dataset, "_dataset_tag", getattr(data_config, "tag", None))
        setattr(dataset, "_source_yaml", getattr(data_config, "_source_yaml", None))
        setattr(dataset, "task_override", getattr(data_config, "task_override", None))
    print(f"[finish load] repo_id={data_config.repo_id} tag={data_config.tag} root={ctx.dataset_root}")
    try:
        dataset.config = data_config
    except Exception:
        pass
    return dataset
