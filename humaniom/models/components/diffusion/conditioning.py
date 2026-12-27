"""Shared video-conditioning tensor semantics for training and inference."""

from __future__ import annotations

import torch


def split_view_blocks(view_indices: torch.Tensor) -> list[tuple[int, int, int]]:
    """Return contiguous ``(view_id, start, end)`` blocks for one sample."""

    indices = view_indices.detach().cpu().tolist()
    if not indices:
        return []
    blocks: list[tuple[int, int, int]] = []
    start = 0
    for index in range(1, len(indices)):
        if indices[index] != indices[index - 1]:
            blocks.append((int(indices[start]), start, index))
            start = index
    blocks.append((int(indices[start]), start, len(indices)))
    return blocks


def build_condition_mask(
    view_indices: torch.Tensor | None,
    num_frames: int,
    *,
    num_conditional_frames: int,
    device: torch.device,
    batch_size: int | None = None,
) -> torch.Tensor | None:
    """Mark the leading conditional frames in each contiguous camera block."""

    if int(num_conditional_frames) <= 0 or int(num_frames) <= 0:
        return None
    if view_indices is None:
        size = int(batch_size) if batch_size is not None else 1
        mask = torch.zeros((size, int(num_frames)), dtype=torch.bool, device=device)
        mask[:, : int(num_conditional_frames)] = True
        return mask
    if view_indices.ndim != 2:
        raise ValueError(f"view_indices must be [B, T], got {tuple(view_indices.shape)}")
    resolved_batch_size = int(view_indices.shape[0])
    mask = torch.zeros((resolved_batch_size, int(num_frames)), dtype=torch.bool, device=device)
    for batch_index in range(resolved_batch_size):
        indices = view_indices[batch_index].detach().cpu().tolist()
        if not indices:
            continue
        start = 0
        for index in range(1, len(indices) + 1):
            if index == len(indices) or indices[index] != indices[index - 1]:
                end = index
                conditional_end = min(end, start + int(num_conditional_frames))
                if conditional_end > start:
                    mask[batch_index, start:conditional_end] = True
                start = end
    return mask
