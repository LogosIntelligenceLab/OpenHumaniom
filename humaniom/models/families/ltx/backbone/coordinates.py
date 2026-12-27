"""Multiview LTX token coordinates."""

from __future__ import annotations

import torch

from humaniom.models.families.ltx.configuration_ltx_video_action import SUPPORTED_VIDEO_FPS


def build_coordinates_from_latent_layout(
    latent_view_indices: torch.Tensor | None,
    *,
    batch_size: int,
    num_frames: int,
    height: int,
    width: int,
    device: torch.device,
    video_fps: int = 10,
    temporal_compression_ratio: int = 8,
    spatial_compression_ratio: int = 32,
    synchronize_views: bool = False,
    sample_video_fps: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build token coordinates for a time-concatenated multiview layout."""

    if float(video_fps) not in SUPPORTED_VIDEO_FPS:
        raise ValueError("LTX video coordinates require video_fps in {5,10}")
    if latent_view_indices is None:
        latent_view_indices = torch.zeros(
            (int(batch_size), int(num_frames)),
            device=device,
            dtype=torch.long,
        )
    if tuple(latent_view_indices.shape) != (
        int(batch_size),
        int(num_frames),
    ):
        raise ValueError(
            "latent_view_indices must match the packed latent time axis"
        )
    rows: list[torch.Tensor] = []
    row_grid = (
        torch.arange(height, device=device, dtype=torch.float32)
        * float(spatial_compression_ratio)
    )
    column_grid = (
        torch.arange(width, device=device, dtype=torch.float32)
        * float(spatial_compression_ratio)
    )
    for batch_index, _view_row in enumerate(latent_view_indices):
        time_grid = (
            torch.arange(
                int(num_frames),
                device=device,
                dtype=torch.float32,
            )
            * float(temporal_compression_ratio)
            / float(video_fps)
        )
        if synchronize_views:
            # Match the codec: each contiguous camera block is encoded independently.
            positions = torch.arange(int(num_frames), device=device)
            block_starts = torch.cat([
                torch.ones(1, device=device, dtype=torch.bool),
                _view_row[1:] != _view_row[:-1],
            ])
            starts = torch.where(block_starts, positions, 0).cummax(dim=0).values
            local_frame = positions - starts
            rate = float(video_fps) if sample_video_fps is None else sample_video_fps[batch_index]
            time_grid = local_frame.float() * float(temporal_compression_ratio) / rate
        coordinates = torch.stack(
            torch.meshgrid(
                time_grid,
                row_grid,
                column_grid,
                indexing="ij",
            ),
            dim=0,
        ).flatten(1)
        rows.append(coordinates)
    return torch.stack(rows)
