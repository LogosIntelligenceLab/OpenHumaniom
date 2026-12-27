"""Temporal sampling helpers shared by video-action dataset paths."""

from __future__ import annotations

import math


def video_sampling_step(source_fps: float, target_fps: float, *, allow_upsampling: bool = False) -> float:
    """Return the source-frame step needed for the requested video rate.

    Sources slower than the target keep every frame unless upsampling is explicit.
    Upsampling repeats nearest frames. Faster sources use a fractional step so 15 -> 10
    FPS do not collapse to 7.5 FPS through integer rounding.
    """

    source = float(source_fps)
    target = float(target_fps)
    if source <= 0.0:
        raise ValueError(f"source_fps must be positive, got {source_fps!r}")
    if target <= 0.0:
        raise ValueError(f"target_fps must be positive, got {target_fps!r}")
    return source / target if allow_upsampling else max(source / target, 1.0)


def fractional_frame_offset(step: int, sampling_step: float) -> int:
    """Map an output-frame position to its nearest source-frame offset."""

    position = int(step)
    if position < 0:
        raise ValueError(f"step must be non-negative, got {step!r}")
    source_step = float(sampling_step)
    if not math.isfinite(source_step) or source_step <= 0.0:
        raise ValueError(
            f"sampling_step must be finite and positive, got {sampling_step!r}"
        )
    return int(math.floor(float(position) * source_step + 0.5))


def sampled_video_duration_seconds(
    *,
    source_fps: float,
    target_fps: float,
    intervals: int,
    allow_upsampling: bool = False,
) -> float:
    """Return the wall-clock span of a fractionally sampled clip."""

    count = max(int(intervals), 0)
    if count == 0:
        return 0.0
    source = float(source_fps)
    offset = fractional_frame_offset(
        count,
        video_sampling_step(source, target_fps, allow_upsampling=allow_upsampling),
    )
    return float(offset) / source


def sampled_video_fps(
    *,
    source_fps: float,
    target_fps: float,
    intervals: int,
    allow_upsampling: bool = False,
) -> float:
    """Return the effective average FPS of a sampled clip."""

    count = max(int(intervals), 0)
    if count == 0:
        return float(target_fps) if allow_upsampling else min(float(source_fps), float(target_fps))
    duration = sampled_video_duration_seconds(
        source_fps=source_fps,
        target_fps=target_fps,
        intervals=count,
        allow_upsampling=allow_upsampling,
    )
    return float(count) / max(float(duration), 1e-12)


__all__ = [
    "fractional_frame_offset",
    "sampled_video_duration_seconds",
    "sampled_video_fps",
    "video_sampling_step",
]
