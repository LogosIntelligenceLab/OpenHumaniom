"""Clip assembly helpers for Wan video-action samples.

The functions in this module keep the LeRobot video clip path readable without
owning dataset state.  They receive the dataset instance as ``ctx`` and call the
same low-level helpers as the original class methods.
"""

from __future__ import annotations

import random
import time as _time

import torch

from humaniom.data.vision.rendered_frame_cache import query_rendered_frames
from humaniom.utils.env import get_project_env

from humaniom.data.video_action.layout_assembly import (
    assemble_current_observation_tensors,
    assemble_video_tensors,
    transform_layout_chunks,
)
from humaniom.data.video_action.temporal_sampling import (
    sampled_video_fps,
    video_sampling_step,
)


def ordered_video_specs(
    ctx,
    video_keys: list[str],
    *,
    source_yaml: str | None = None,
    leaf_ds=None,
    episode_index: int | None = None,
) -> tuple[str, list[tuple[str, int]]]:
    """Resolve multiview layout and ordered ``(video_key, view_id)`` specs."""

    if leaf_ds is not None and episode_index is not None and hasattr(leaf_ds, "get_view_id"):
        view_ids = [int(leaf_ds.get_view_id(int(episode_index), str(key))) for key in video_keys]
    else:
        view_ids = ctx._infer_view_ids(video_keys, source_yaml=source_yaml)
    specs = list(zip(video_keys, view_ids, strict=False))
    multiview_layout = str(getattr(ctx, "multiview_layout", "time") or "time").strip().lower()
    if multiview_layout in {"tile", "tile_horizontal"}:
        multiview_layout = "tile_horizontal"
    if multiview_layout not in {"time", "tile_horizontal"}:
        raise ValueError(f"Unsupported multiview_layout={multiview_layout!r}")
    if (
        multiview_layout == "time"
        and bool(getattr(ctx, "shuffle_multiview_order", False))
        and bool(getattr(ctx, "is_train_split", False))
        and len(specs) > 1
    ):
        random.shuffle(specs)
    return multiview_layout, specs


def query_union_video_frames(
    ctx,
    *,
    leaf_ds,
    episode_index: int,
    video_keys: list[str],
    union_effective_indices: list[int],
) -> dict[str, torch.Tensor]:
    """Query source video frames for a shared set of effective indices."""

    if not union_effective_indices:
        raise ValueError("union_effective_indices must be non-empty when querying video frames.")

    timestamp_values = ctx._get_hf_column_values(leaf_ds, union_effective_indices, "timestamp")
    timestamp_by_index: dict[int, float] = {}
    for index, value in zip(union_effective_indices, timestamp_values, strict=False):
        timestamp = ctx._to_float_meta(value)
        if timestamp is None:
            raise ValueError(f"Invalid timestamp at index={index}")
        timestamp_by_index[int(index)] = timestamp
    query_timestamps = {
        key: [timestamp_by_index[int(index)] for index in union_effective_indices]
        for key in video_keys
    }
    if not hasattr(leaf_ds, "_query_videos"):
        raise AttributeError(f"{type(leaf_ds).__name__} does not implement _query_videos")
    return leaf_ds._query_videos(query_timestamps, int(episode_index))


def _resolve_main_clip_indices(ctx, item: dict, leaf_ds, source_video_fps: float):
    main_stride = video_sampling_step(
        float(source_video_fps),
        float(ctx.target_video_fps),
        allow_upsampling=bool(getattr(leaf_ds, "allow_video_upsampling", False)),
    )
    episode_index, main_effective_indices, main_frame_is_pad = ctx._resolve_episode_indices(
        item,
        leaf_ds,
        num_frames=int(ctx.video_num_frames),
        stride=main_stride,
    )
    tail_stopping_supervision = bool(getattr(leaf_ds, "tail_stopping_supervision", False))
    if tail_stopping_supervision and hasattr(leaf_ds, "resolve_tail_stopping_frame_index"):
        base_index = ctx._to_int_meta(item.get("base_index", None))
        if base_index is None:
            base_index = ctx._to_int_meta(item.get("_dataset_index", None))
        rollout_start_frame = ctx._to_int_meta(item.get("rollout_start_frame_index", None))
        if base_index is not None and rollout_start_frame is not None:
            held_effective_indices: list[int] = []
            held_frame_is_pad: list[bool] = []
            for effective_index in main_effective_indices:
                frame_delta = int(effective_index) - int(base_index)
                raw_frame_index = int(rollout_start_frame) + int(frame_delta)
                held_frame_index = int(
                    leaf_ds.resolve_tail_stopping_frame_index(
                        int(episode_index),
                        int(raw_frame_index),
                    )
                )
                held_effective_indices.append(int(base_index) + int(held_frame_index) - int(rollout_start_frame))
                held_frame_is_pad.append(False)
            main_effective_indices = held_effective_indices
            main_frame_is_pad = held_frame_is_pad
    return main_stride, episode_index, main_effective_indices, main_frame_is_pad


def _resolve_sparse_history_indices(
    ctx,
    item: dict,
    leaf_ds,
    *,
    episode_index: int,
    source_video_fps: float,
    sparse_history_steps: int,
) -> tuple[list[int], list[bool]]:
    if sparse_history_steps <= 0:
        return [], []
    sparse_history_stride = max(1, int(round(float(source_video_fps) / max(float(ctx.sparse_history_fps), 1e-6))))
    history_episode_index, sparse_history_effective_indices, sparse_history_frame_is_pad = ctx._resolve_history_episode_indices(
        item,
        leaf_ds,
        num_frames=sparse_history_steps,
        stride=sparse_history_stride,
    )
    if int(history_episode_index) != int(episode_index):
        raise ValueError(
            f"Mismatched episode index between main clip ({episode_index}) and sparse history ({history_episode_index})."
        )
    return ctx._maybe_simulate_short_sparse_history(
        sparse_history_effective_indices,
        sparse_history_frame_is_pad,
    )


def _build_video_query_plan(
    ctx,
    leaf_ds,
    *,
    source_yaml: str | None,
    video_keys: list[str],
    episode_index: int,
    current_steps: int,
    joint_effective_indices: list[int],
    sparse_history_effective_indices: list[int],
    main_effective_indices: list[int],
    include_future_video: bool = True,
):
    context_video_keys = list(video_keys)
    target_video_keys = (
        list(getattr(leaf_ds, "target_video_keys", None) or context_video_keys)
        if include_future_video
        else []
    )
    context_key_set = {str(key) for key in context_video_keys}
    missing_target_keys = [str(key) for key in target_video_keys if str(key) not in context_key_set]
    if missing_target_keys:
        raise ValueError(
            "target_video_keys must be a subset of context/select_video_keys; "
            f"missing={missing_target_keys}"
        )
    if include_future_video and not target_video_keys:
        raise ValueError("target_video_keys resolved to empty.")

    multiview_layout, context_specs = ctx._ordered_video_specs(
        context_video_keys,
        source_yaml=source_yaml,
        leaf_ds=leaf_ds,
        episode_index=int(episode_index),
    )
    target_key_set = {str(key) for key in target_video_keys}
    target_specs = [(key, view_id) for key, view_id in context_specs if str(key) in target_key_set]
    if len(target_specs) != len(target_video_keys):
        found = {str(key) for key, _ in target_specs}
        missing = [str(key) for key in target_video_keys if str(key) not in found]
        raise ValueError(f"target_video_keys missing from context specs: {missing}")
    context_spec_key_set = {str(key) for key, _ in context_specs}
    target_spec_key_set = {str(key) for key, _ in target_specs}
    if (
        include_future_video
        and multiview_layout != "time"
        and target_spec_key_set != context_spec_key_set
    ):
        raise ValueError(
            "target_video_keys subsets require multiview_layout='time'. "
            f"Got multiview_layout={multiview_layout!r}, context_views={len(context_specs)}, target_views={len(target_specs)}."
        )

    query_by_key_indices: dict[str, list[int]] = {}
    context_effective_indices = list(sparse_history_effective_indices) + list(main_effective_indices[:current_steps])
    for key, _ in context_specs:
        key_s = str(key)
        if key_s in target_spec_key_set:
            query_by_key_indices[key_s] = list(joint_effective_indices)
        else:
            query_by_key_indices[key_s] = list(context_effective_indices)

    return {
        "context_video_keys": context_video_keys,
        "multiview_layout": multiview_layout,
        "context_specs": context_specs,
        "target_specs": target_specs,
        "query_by_key_indices": query_by_key_indices,
        "context_effective_indices": context_effective_indices,
        "target_spec_key_set": target_spec_key_set,
    }


def _query_video_frames_for_plan(ctx, leaf_ds, *, episode_index: int, query_plan: dict) -> dict[str, torch.Tensor]:
    video_frames: dict[str, torch.Tensor] = {}
    use_rendered_cache = bool(get_project_env("RENDERED_FRAME_CACHE"))
    if use_rendered_cache:
        if getattr(ctx, "reasoner_image_config", None) is not None:
            raise ValueError("Rendered video cache cannot replace native Reasoner current images")
    rendered_keys = []
    for key, indices in query_plan["query_by_key_indices"].items():
        if use_rendered_cache:
            values = ctx._get_hf_column_values(leaf_ds, indices, "timestamp")
            timestamps = [ctx._to_float_meta(value) for value in values]
            if len(timestamps) != len(indices) or any(value is None for value in timestamps):
                raise ValueError("Invalid exact timestamps for rendered video cache")
            rendered = query_rendered_frames(
                leaf_ds, int(episode_index), timestamps, [key],
                ctx._resolve_video_size_for_source(getattr(leaf_ds, "_source_yaml", None)),
            )
            if rendered is not None:
                video_frames.update(rendered)
                rendered_keys.append(str(key))
                continue
        video_frames.update(
            ctx._query_union_video_frames(
                leaf_ds=leaf_ds,
                episode_index=int(episode_index),
                video_keys=[key],
                union_effective_indices=indices,
            )
        )
    query_plan["rendered_keys"] = rendered_keys
    return video_frames


def _build_main_video_masks(
    *,
    main_frame_is_pad: list[bool],
    current_steps: int,
):
    main_pad_tensor = torch.tensor(main_frame_is_pad, dtype=torch.bool)
    main_loss_mask_tensor = (~main_pad_tensor).clone()
    if int(main_loss_mask_tensor.numel()) > 0:
        main_loss_mask_tensor[:current_steps] = False
    return main_pad_tensor, main_loss_mask_tensor


def build_joint_video_item(
    ctx,
    item: dict,
    i: int,
    *,
    video_keys: list[str],
) -> dict[str, torch.Tensor]:
    """Build the video portion of a Wan video-action sample."""

    item_start = _time.perf_counter()
    timer_start = _time.perf_counter()
    current_observation_only = bool(
        getattr(ctx, "current_observation_only_video_decode", False)
    )

    _, leaf_ds = ctx._get_lerobot_dataset_and_leaf(i)
    source_yaml = getattr(leaf_ds, "_source_yaml", None)
    target_size = ctx._resolve_video_size_for_source(source_yaml)
    source_video_fps = ctx._get_source_video_fps(leaf_ds)
    main_stride, episode_index, main_effective_indices, main_frame_is_pad = _resolve_main_clip_indices(
        ctx,
        item,
        leaf_ds,
        source_video_fps,
    )
    sparse_history_steps = (
        0
        if current_observation_only
        else int(ctx.sparse_history_video_num_frames)
    )
    sparse_history_effective_indices, sparse_history_frame_is_pad = _resolve_sparse_history_indices(
        ctx,
        item,
        leaf_ds,
        episode_index=int(episode_index),
        source_video_fps=source_video_fps,
        sparse_history_steps=sparse_history_steps,
    )
    ctx._bvt_tick("meta", _time.perf_counter() - timer_start)

    joint_effective_indices = list(sparse_history_effective_indices) + list(main_effective_indices)
    current_steps = int(ctx.current_video_num_frames)
    query_plan = _build_video_query_plan(
        ctx,
        leaf_ds,
        source_yaml=source_yaml,
        video_keys=video_keys,
        episode_index=int(episode_index),
        current_steps=current_steps,
        joint_effective_indices=joint_effective_indices,
        sparse_history_effective_indices=sparse_history_effective_indices,
        main_effective_indices=main_effective_indices,
        include_future_video=not current_observation_only,
    )

    timer_start = _time.perf_counter()
    video_frames = _query_video_frames_for_plan(
        ctx,
        leaf_ds,
        episode_index=int(episode_index),
        query_plan=query_plan,
    )
    ctx._bvt_tick("decode_total", _time.perf_counter() - timer_start)

    future_steps = int(ctx.future_video_num_frames)
    main_steps = int(current_steps + future_steps)
    if int(len(main_effective_indices)) != main_steps:
        raise ValueError(f"Main clip length mismatch: got {len(main_effective_indices)}, expected {main_steps}.")

    sparse_history_pad_tensor = torch.tensor(sparse_history_frame_is_pad, dtype=torch.bool)
    if current_observation_only:
        main_pad_tensor = torch.tensor(
            main_frame_is_pad[:current_steps], dtype=torch.bool
        )
        main_loss_mask_tensor = torch.zeros_like(main_pad_tensor)
    else:
        main_pad_tensor, main_loss_mask_tensor = _build_main_video_masks(
            main_frame_is_pad=main_frame_is_pad,
            current_steps=current_steps,
        )

    timer_start = _time.perf_counter()
    chunks = transform_layout_chunks(
        ctx,
        leaf_ds,
        video_frames=video_frames,
        query_plan=query_plan,
        joint_effective_indices=joint_effective_indices,
        sparse_history_steps=sparse_history_steps,
        current_steps=current_steps,
        future_steps=0 if current_observation_only else future_steps,
        sparse_history_pad_tensor=sparse_history_pad_tensor,
        main_pad_tensor=main_pad_tensor,
        main_loss_mask_tensor=main_loss_mask_tensor,
        target_size=target_size,
    )
    ctx._bvt_tick("transform", _time.perf_counter() - timer_start)

    timer_start = _time.perf_counter()
    if current_observation_only:
        out = assemble_current_observation_tensors(
            chunks=chunks,
            multiview_layout=query_plan["multiview_layout"],
            current_steps=current_steps,
            main_pad_tensor=main_pad_tensor,
        )
    else:
        out = assemble_video_tensors(
            chunks=chunks,
            multiview_layout=query_plan["multiview_layout"],
            target_size=target_size,
            sparse_history_steps=sparse_history_steps,
            current_steps=current_steps,
            future_steps=future_steps,
            sparse_history_pad_tensor=sparse_history_pad_tensor,
            main_pad_tensor=main_pad_tensor,
            main_loss_mask_tensor=main_loss_mask_tensor,
        )
    if chunks.get("reasoner_current_images"):
        out["_reasoner_current_images"] = chunks["reasoner_current_images"]
    ctx._bvt_tick("assemble", _time.perf_counter() - timer_start)
    ctx._bvt_tick("item_total", _time.perf_counter() - item_start)
    ctx._bvt_step()

    out.update(
        {
            "video_fps": torch.tensor(
                [
                    sampled_video_fps(
                        source_fps=source_video_fps,
                        target_fps=float(ctx.target_video_fps),
                        intervals=max(int(ctx.video_num_frames) - 1, 1),
                        allow_upsampling=bool(getattr(leaf_ds, "allow_video_upsampling", False)),
                    )
                ],
                dtype=torch.float32,
            ),
            "_main_effective_indices": torch.tensor(main_effective_indices, dtype=torch.long),
            "_main_frame_is_pad": (
                torch.tensor(main_frame_is_pad, dtype=torch.bool)
                if current_observation_only
                else main_pad_tensor.clone()
            ),
            "_sparse_history_effective_indices": torch.tensor(sparse_history_effective_indices, dtype=torch.long),
            "_sparse_history_frame_is_pad": sparse_history_pad_tensor.clone(),
        }
    )
    geometry = getattr(leaf_ds, "image_geometry", None)
    if geometry is not None:
        out["_image_geometry"] = geometry
    video_clip_transform = getattr(leaf_ds, "video_clip_transform", None)
    if video_clip_transform is not None:
        out = video_clip_transform(
            out,
            episode_index=int(episode_index),
            frame_index=int(ctx._to_int_meta(item.get("frame_index"))),
            frame_span=max(main_effective_indices) - min(main_effective_indices) + 1,
            history_frame_indices=[
                int(ctx._to_int_meta(item.get("frame_index"))) + int(index) - int(main_effective_indices[0])
                for index, padded in zip(sparse_history_effective_indices, sparse_history_frame_is_pad)
                if not bool(padded)
            ],
        )
    return out
