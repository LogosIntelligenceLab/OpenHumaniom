"""Exact CPU RGB frame queries for source-owned TorchCodec decoding."""

import numpy as np
import torch


def read_torchcodec_frames(path, indices, *, output_size=None, expected_fps=None, pts_origin="zero",
                           decoder_threads=1, allow_pts_rounding=False):
    """Return uint8 [T,3,H,W], retaining request order and repeated ordinals."""
    from torchcodec.decoders import VideoDecoder

    ids = np.asarray(indices, dtype=np.int64)
    if ids.ndim != 1 or not len(ids) or np.any(ids < 0):
        raise ValueError("Video frame requests require nonnegative integer ordinals")
    unique, inverse = np.unique(ids, return_inverse=True)
    if expected_fps is not None and (not np.isfinite(expected_fps) or expected_fps <= 0):
        raise ValueError("Expected CFR video FPS must be finite and positive")
    if pts_origin not in {"zero", "container_start"} or (
        (pts_origin != "zero" or allow_pts_rounding) and expected_fps is None
    ):
        raise ValueError("PTS origin or rounding requires an explicit CFR source policy")
    modes = ("exact",) if expected_fps is None else ("approximate", "exact")
    for mode in modes:
        reader = VideoDecoder(str(path), num_ffmpeg_threads=decoder_threads, seek_mode=mode)
        try:
            check_rounded_pts = allow_pts_rounding and mode == "exact"
            if expected_fps is not None and not check_rounded_pts:
                rate = reader.metadata.average_fps
                if rate is None or not np.isfinite(rate) or not np.isclose(rate, expected_fps, rtol=1e-6, atol=1e-6):
                    if allow_pts_rounding:
                        continue
                    raise ValueError("Video header FPS differs from the declared source timeline")
            if unique[-1] >= len(reader):
                raise IndexError(f"Video frame ordinal exceeds stream length: {unique[-1]}/{len(reader)}")
            decoded = reader.get_frames_at(indices=unique.tolist())
            if expected_fps is not None:
                times = decoded.pts_seconds.detach().cpu().numpy()
                origin = 0.
                if pts_origin == "container_start":
                    origin = getattr(reader.metadata, "begin_stream_seconds", None)
                    if origin is None or not np.isfinite(origin):
                        raise ValueError("Container PTS origin is unavailable")
                expected_times = origin + unique / expected_fps
                if check_rounded_pts:
                    # Each decoded PTS must still map to its requested nominal ordinal.
                    matches = times.shape == expected_times.shape and np.all(
                        np.abs(times - expected_times) < 0.5 / expected_fps
                    )
                else:
                    matches = np.allclose(times, expected_times, atol=1e-4, rtol=0)
                if not matches:
                    # Approximate seeking can round a CFR boundary to the next frame.
                    # Retry the content index; never accept a shifted timestamp.
                    if mode == "approximate":
                        continue
                    raise ValueError("Decoded video PTS does not match the requested source timestamp")
            frames = decoded.data
            break
        finally:
            del reader
    if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != torch.uint8 or frames.device.type != "cpu":
        raise ValueError("Source decoder must return CPU uint8 RGB [T,3,H,W]")
    if output_size is not None and tuple(frames.shape[-2:]) != tuple(output_size):
        frames = torch.nn.functional.interpolate(frames.float(), size=tuple(output_size), mode="bilinear",
                                                 align_corners=False, antialias=True).round().clamp(0, 255).to(torch.uint8)
    return frames[torch.from_numpy(inverse)].contiguous()
