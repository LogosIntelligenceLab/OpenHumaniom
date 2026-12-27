"""LTX latent tensor normalization and token packing."""

from __future__ import annotations

import torch


def latent_frames_for_video_frames(
    num_frames: int,
    *,
    temporal_compression_ratio: int = 8,
) -> int:
    """Return the causal LTX latent-frame count for raw video frames."""

    if int(num_frames) <= 0:
        raise ValueError("num_frames must be positive")
    return (int(num_frames) - 1) // int(temporal_compression_ratio) + 1


def pack_latents(
    latents: torch.Tensor,
    *,
    patch_size: int = 1,
    patch_size_t: int = 1,
) -> torch.Tensor:
    """Pack ``[B,C,T,H,W]`` latents into LTX ``[B,S,D]`` tokens."""

    if latents.ndim != 5:
        raise ValueError(
            f"latents must be [B,C,T,H,W], got {tuple(latents.shape)}"
        )
    batch_size, _, num_frames, height, width = latents.shape
    if (
        num_frames % int(patch_size_t)
        or height % int(patch_size)
        or width % int(patch_size)
    ):
        raise ValueError("latent grid is not divisible by transformer patch size")
    packed = latents.reshape(
        batch_size,
        -1,
        num_frames // int(patch_size_t),
        int(patch_size_t),
        height // int(patch_size),
        int(patch_size),
        width // int(patch_size),
        int(patch_size),
    )
    return (
        packed.permute(0, 2, 4, 6, 1, 3, 5, 7)
        .flatten(4, 7)
        .flatten(1, 3)
    )


def unpack_latents(
    tokens: torch.Tensor,
    *,
    num_frames: int,
    height: int,
    width: int,
    patch_size: int = 1,
    patch_size_t: int = 1,
) -> torch.Tensor:
    """Invert :func:`pack_latents`."""

    if tokens.ndim != 3:
        raise ValueError(f"tokens must be [B,S,D], got {tuple(tokens.shape)}")
    batch_size = int(tokens.shape[0])
    latents = tokens.reshape(
        batch_size,
        int(num_frames),
        int(height),
        int(width),
        -1,
        int(patch_size_t),
        int(patch_size),
        int(patch_size),
    )
    return (
        latents.permute(0, 4, 1, 5, 2, 6, 3, 7)
        .flatten(6, 7)
        .flatten(4, 5)
        .flatten(2, 3)
    )


def normalize_latents(
    latents: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Apply the channel statistics packaged in the LTX VAE."""

    mean = mean.reshape(1, -1, 1, 1, 1).to(latents)
    std = std.reshape(1, -1, 1, 1, 1).to(latents)
    return (latents - mean) * float(scaling_factor) / std


def denormalize_latents(
    latents: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Invert :func:`normalize_latents`."""

    mean = mean.reshape(1, -1, 1, 1, 1).to(latents)
    std = std.reshape(1, -1, 1, 1, 1).to(latents)
    return latents * std / float(scaling_factor) + mean
