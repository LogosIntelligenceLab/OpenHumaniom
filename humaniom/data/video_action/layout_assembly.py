"""Layout-specific video tensor assembly for Wan video-action clips."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def transform_layout_chunks(
    ctx,
    leaf_ds,
    *,
    video_frames: dict[str, torch.Tensor],
    query_plan: dict,
    joint_effective_indices: list[int],
    sparse_history_steps: int,
    current_steps: int,
    future_steps: int,
    sparse_history_pad_tensor: torch.Tensor,
    main_pad_tensor: torch.Tensor,
    main_loss_mask_tensor: torch.Tensor,
    target_size: tuple[int, int],
) -> dict[str, list[Any]]:
    """Transform frames per view and collect chunks for time/tile layouts."""

    multiview_layout = query_plan["multiview_layout"]
    context_specs = query_plan["context_specs"]
    target_specs = query_plan["target_specs"]
    query_by_key_indices = query_plan["query_by_key_indices"]
    context_effective_indices = query_plan["context_effective_indices"]
    target_spec_key_set = query_plan["target_spec_key_set"]
    preserve_raw_current = getattr(ctx, "reasoner_image_config", None) is not None
    chunks: dict[str, list[Any]] = {
        "sparse_history_video": [],
        "sparse_history_view": [],
        "sparse_history_pad": [],
        "current_video": [],
        "current_view": [],
        "current_pad": [],
        "future_video": [],
        "future_view": [],
        "future_pad": [],
        "future_loss": [],
        "sparse_history_tiled": [],
        "current_tiled": [],
        "future_tiled": [],
        "reasoner_current_images": [],
    }

    transformed_by_key: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for cam_key, view_id in context_specs:
        decoded_frames = video_frames[cam_key]
        key_s = str(cam_key)
        key_effective_indices = query_by_key_indices[key_s]
        if int(decoded_frames.shape[0]) != int(len(key_effective_indices)):
            raise ValueError(
                f"Decoded frame count mismatch for {cam_key}: got {int(decoded_frames.shape[0])}, expected {len(key_effective_indices)}."
            )
        decoded_by_index = {
            int(index): decoded_frames[pos]
            for pos, index in enumerate(key_effective_indices)
        }
        key_is_target = key_s in target_spec_key_set
        key_joint_effective_indices = joint_effective_indices if key_is_target else context_effective_indices
        joint_frames = torch.stack([decoded_by_index[int(index)] for index in key_joint_effective_indices], dim=0)
        if preserve_raw_current and joint_frames.dtype == torch.uint8:
            joint_frames = joint_frames.float().div(255.0)
        if key_s in query_plan.get("rendered_keys", ()):
            if preserve_raw_current or tuple(joint_frames.shape[-2:]) != tuple(target_size):
                raise ValueError("Rendered video cache does not match the clip image contract")
            transformed_joint = joint_frames
        else:
            transformed_joint = ctx._apply_video_transforms(
                joint_frames,
                effective_indices=key_joint_effective_indices,
                key=cam_key,
                leaf_ds=leaf_ds,
                target_size=tuple(joint_frames.shape[-2:]) if preserve_raw_current else target_size,
            )
        transformed_joint = transformed_joint.to(dtype=torch.float32).clamp(0.0, 1.0)
        if preserve_raw_current:
            # Branch after one shared native-resolution augmentation, before LTX resizing.
            for step in range(current_steps):
                pixels = transformed_joint[sparse_history_steps + step]
                chunks["reasoner_current_images"].append({
                    "pixels": pixels.mul(255).round().clamp(0, 255).to(torch.uint8),
                    "view_id": int(view_id),
                    "is_pad": bool(main_pad_tensor[step]),
                    "camera_key": str(cam_key),
                })
            if tuple(transformed_joint.shape[-2:]) != tuple(target_size):
                transformed_joint = F.interpolate(
                    transformed_joint, size=target_size, mode="bilinear", align_corners=False,
                )
        sparse_history_frames = transformed_joint[:sparse_history_steps]
        current_frames = transformed_joint[sparse_history_steps : sparse_history_steps + current_steps]
        if key_is_target:
            future_frames = transformed_joint[sparse_history_steps + current_steps :]
        else:
            future_frames = transformed_joint.new_empty(
                (0, int(transformed_joint.shape[1]), int(transformed_joint.shape[2]), int(transformed_joint.shape[3]))
            )
        expected_future_steps = future_steps if key_is_target else 0
        if int(current_frames.shape[0]) != current_steps or int(future_frames.shape[0]) != expected_future_steps:
            raise ValueError(
                f"Unexpected joint clip split for {cam_key}: current={int(current_frames.shape[0])}, future={int(future_frames.shape[0])}."
            )
        transformed_by_key[str(cam_key)] = (sparse_history_frames, current_frames, future_frames)

        if multiview_layout == "time":
            if sparse_history_steps > 0:
                chunks["sparse_history_video"].append(sparse_history_frames.permute(1, 0, 2, 3))
                chunks["sparse_history_view"].append(torch.full((sparse_history_steps,), int(view_id), dtype=torch.long))
                chunks["sparse_history_pad"].append(sparse_history_pad_tensor.clone())
            chunks["current_video"].append(current_frames.permute(1, 0, 2, 3))
            chunks["current_view"].append(torch.full((current_steps,), int(view_id), dtype=torch.long))
            chunks["current_pad"].append(main_pad_tensor[:current_steps].clone())
        else:
            if sparse_history_steps > 0:
                chunks["sparse_history_tiled"].append(sparse_history_frames)
            chunks["current_tiled"].append(current_frames)

    for cam_key, view_id in target_specs:
        transformed = transformed_by_key.get(str(cam_key))
        if transformed is None:
            raise ValueError(f"Missing transformed target video key: {cam_key}")
        _, _, future_frames = transformed
        if multiview_layout == "time":
            chunks["future_video"].append(future_frames.permute(1, 0, 2, 3))
            chunks["future_view"].append(torch.full((future_steps,), int(view_id), dtype=torch.long))
            chunks["future_pad"].append(main_pad_tensor[current_steps:].clone())
            chunks["future_loss"].append(main_loss_mask_tensor[current_steps:].clone())
        else:
            chunks["future_tiled"].append(future_frames)
    return chunks


def assemble_video_tensors(
    *,
    chunks: dict[str, list[Any]],
    multiview_layout: str,
    target_size: tuple[int, int],
    sparse_history_steps: int,
    current_steps: int,
    future_steps: int,
    sparse_history_pad_tensor: torch.Tensor,
    main_pad_tensor: torch.Tensor,
    main_loss_mask_tensor: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Assemble transformed chunks into the existing dataset output schema."""

    empty_video = torch.zeros((3, 0, int(target_size[0]), int(target_size[1])), dtype=torch.float32)
    if multiview_layout == "time":
        return {
            "current_video": torch.cat(chunks["current_video"], dim=1) * 2.0 - 1.0,
            "current_view_indices": torch.cat(chunks["current_view"], dim=0),
            "current_video_is_pad": torch.cat(chunks["current_pad"], dim=0),
            "sparse_history_video": (
                torch.cat(chunks["sparse_history_video"], dim=1) * 2.0 - 1.0
                if chunks["sparse_history_video"]
                else empty_video
            ),
            "sparse_history_view_indices": (
                torch.cat(chunks["sparse_history_view"], dim=0)
                if chunks["sparse_history_view"]
                else torch.zeros((0,), dtype=torch.long)
            ),
            "sparse_history_video_is_pad": (
                torch.cat(chunks["sparse_history_pad"], dim=0)
                if chunks["sparse_history_pad"]
                else torch.zeros((0,), dtype=torch.bool)
            ),
            "future_video": torch.cat(chunks["future_video"], dim=1) * 2.0 - 1.0,
            "future_view_indices": torch.cat(chunks["future_view"], dim=0),
            "future_video_is_pad": torch.cat(chunks["future_pad"], dim=0),
            "future_video_loss_mask": torch.cat(chunks["future_loss"], dim=0),
        }

    return {
        "current_video": torch.cat(chunks["current_tiled"], dim=3).permute(1, 0, 2, 3) * 2.0 - 1.0,
        "current_view_indices": torch.zeros((current_steps,), dtype=torch.long),
        "current_video_is_pad": main_pad_tensor[:current_steps].clone(),
        "sparse_history_video": (
            torch.cat(chunks["sparse_history_tiled"], dim=3).permute(1, 0, 2, 3) * 2.0 - 1.0
            if chunks["sparse_history_tiled"]
            else empty_video
        ),
        "sparse_history_view_indices": torch.zeros((sparse_history_steps,), dtype=torch.long),
        "sparse_history_video_is_pad": sparse_history_pad_tensor.clone(),
        "future_video": torch.cat(chunks["future_tiled"], dim=3).permute(1, 0, 2, 3) * 2.0 - 1.0,
        "future_view_indices": torch.zeros((future_steps,), dtype=torch.long),
        "future_video_is_pad": main_pad_tensor[current_steps:].clone(),
        "future_video_loss_mask": main_loss_mask_tensor[current_steps:].clone(),
    }


def assemble_current_observation_tensors(
    *,
    chunks: dict[str, list[Any]],
    multiview_layout: str,
    current_steps: int,
    main_pad_tensor: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Assemble only the observation tensors used by current-image VLA."""

    if multiview_layout == "time":
        return {
            "current_video": torch.cat(chunks["current_video"], dim=1) * 2.0 - 1.0,
            "current_view_indices": torch.cat(chunks["current_view"], dim=0),
            "current_video_is_pad": torch.cat(chunks["current_pad"], dim=0),
        }
    return {
        "current_video": torch.cat(chunks["current_tiled"], dim=3).permute(1, 0, 2, 3) * 2.0 - 1.0,
        "current_view_indices": torch.zeros((current_steps,), dtype=torch.long),
        "current_video_is_pad": main_pad_tensor[:current_steps].clone(),
    }
