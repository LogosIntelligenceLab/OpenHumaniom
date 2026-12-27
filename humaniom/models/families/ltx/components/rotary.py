"""Shared LTX time frequencies for state and action Q/K."""

from __future__ import annotations

import torch

from humaniom.models.families.ltx.components.transformer import LTXVideoRotaryPosEmbed


def normalize_sample_fps(value, *, batch_size: int, device: torch.device, name: str) -> torch.Tensor:
    """Validate effective rates once at the public forward boundary."""

    fps = torch.as_tensor(value, device=device, dtype=torch.float32)
    if fps.ndim == 0 or (fps.ndim == 1 and fps.numel() == 1):
        fps = fps.reshape(1).expand(batch_size)
    if fps.shape != (batch_size,):
        raise ValueError(f"{name} must be a scalar or [B]")
    if not (torch.isfinite(fps) & (fps > 0)).all():
        raise ValueError(f"{name} must be finite and positive")
    return fps


def build_action_rotary_embedding(
    rope: LTXVideoRotaryPosEmbed,
    tokens: torch.Tensor,
    *,
    action_fps: float | torch.Tensor,
    state_prefix_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use future nominal times and identity rotations on spatial axes.

    The LTX axis order, full-width frequencies, pair layout and leading
    remainder are shared with video. Half-base spatial coordinates produce
    exactly zero phase under LTX's affine coordinate normalization.
    """

    length = int(tokens.shape[1])
    fps = torch.as_tensor(action_fps, device=tokens.device, dtype=torch.float32).reshape(-1)
    times = torch.arange(
        1, length - state_prefix_length + 1, device=tokens.device, dtype=torch.float32
    )[None] / fps[:, None]
    if state_prefix_length:
        times = torch.cat([times.new_zeros(times.shape[0], state_prefix_length), times], dim=1)
    coordinates = torch.stack([
        times,
        torch.full_like(times, float(rope.base_height) / 2),
        torch.full_like(times, float(rope.base_width) / 2),
    ], dim=1).expand(int(tokens.shape[0]), -1, -1)
    return rope(tokens, video_coords=coordinates)
