"""Shared train/serve image scaling without stretching or cropping."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from humaniom.contracts.image_geometry import scaled_image_size


def resize_and_pad_frames(frames: torch.Tensor, *, source_hw, canvas_hw, scale_denominator: int = 2,
                          scale_numerator: int = 1) -> torch.Tensor:
    """Return float [0,1] frames with centered black padding."""
    content = scaled_image_size(source_hw, scale_numerator, scale_denominator)
    value = torch.as_tensor(frames)
    singleton = value.ndim == 3
    if singleton:
        value = value[None]
    if value.ndim != 4 or value.shape[1] != 3 or tuple(value.shape[-2:]) != tuple(source_hw):
        raise ValueError("Image rendering requires unchanged source [T,3,H,W] frames")
    dh, dw = [int(canvas_hw[axis]) - content[axis] for axis in (0, 1)]
    if min(dh, dw) < 0 or any(int(size) % 32 for size in canvas_hw):
        raise ValueError("Image canvas must contain the content and align to 32 pixels")
    integer_pixels = value.dtype == torch.uint8
    value = value.float()
    if integer_pixels or value.max() > 1.0:
        value = value / 255.0
    value = F.interpolate(value.clamp(0, 1), size=content, mode="bilinear",
                          align_corners=False, antialias=True)
    value = F.pad(value, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2), value=0)
    return value[0] if singleton else value
