# Copyright 2025 Humaniom Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Single LeRobot dataset loader dispatch."""

from __future__ import annotations

from collections.abc import Callable

from humaniom.data.config.source import LeRobotSourceConfig
from .context import build_source_context, finalize_source_dataset
from .loaders.registry import dispatch_lerobot_loader


def _load_single_lerobot_dataset(
    idx,
    data_configs: list[LeRobotSourceConfig],
    image_transforms: Callable | None = None,
    download_videos: bool = True,
    video_backend: str | None = None,
    chunk_size: int = 32,
    split: str | None = None,
    lazy: bool = True,
    target_image_size: int | tuple[int, int] | None = None,
    add_joint_in_action: bool = True,
    target_action_fps: float | None = 30.0,
    action_dim: int | None = None,
    action_layout: str | None = None,
):
    """Build one source through its registered lazy adapter."""
    ctx = build_source_context(
        data_config=data_configs[idx],
        image_transforms=image_transforms,
        download_videos=download_videos,
        video_backend=video_backend,
        chunk_size=chunk_size,
        split=split,
        lazy=lazy,
        target_image_size=target_image_size,
        add_joint_in_action=add_joint_in_action,
        target_action_fps=target_action_fps,
        action_dim=action_dim,
        action_layout=action_layout,
    )
    data_config = ctx.data_config
    dataset_root = ctx.dataset_root
    _rank_prefix = ctx.rank_prefix
    print(f"{_rank_prefix}[load] repo_id={data_config.repo_id} tag={data_config.tag} root={dataset_root}")

    dataset = dispatch_lerobot_loader(ctx)
    if dataset is None:
        return None
    return finalize_source_dataset(dataset, ctx)
