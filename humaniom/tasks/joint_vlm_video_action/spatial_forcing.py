"""Task-owned online spatial targets and fixed-physical-batch loss."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from humaniom.config.structured import ConfigError, get_path
from humaniom.models.capabilities.spatial_alignment import VideoTokenCaptureRequest


def spatial_teacher_images(video):
    """Undo the canonical video [-1,1] range for teacher RGB [0,1]."""
    if video.ndim != 5 or video.shape[1] != 3 or not torch.isfinite(video).all() or video.min() < -1 or video.max() > 1:
        raise ValueError("Current video must be finite [B,3,V,H,W] in [-1,1]")
    return (video.float().permute(0, 2, 1, 3, 4) + 1) * 0.5


def validate_spatial_forcing(config):
    settings = dict(get_path(config, "training.spatial_forcing", {}) or {})
    enabled = settings.get("enabled", False)
    if type(enabled) is not bool:
        raise ConfigError("spatial_forcing.enabled must be bool")
    if not enabled:
        return
    weight = settings.get("weight")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
        raise ConfigError("spatial_forcing.weight must be positive and finite")
    if get_path(config, "model.vla.variant") not in {"moe_parallel", "motion_parallel"}:
        raise ConfigError("Spatial forcing requires a supported Unified MoE or motion generator")
    expected = {"model.family": "unified",
        "task.execution.profile": "stateless_reasoner", "data.video.sparse_history_frames": 0,
        "training.video_conditioning.strategy": "frame_replace", "training.video_conditioning.on_first_frame": True}
    for key, value in expected.items():
        if get_path(config, key) != value:
            raise ConfigError(f"Spatial forcing requires {key}={value!r}")
    layers = get_path(config, "model.conditioning.spatial_alignment.layers", [])
    if not isinstance(layers, list) or not layers or any(type(layer) is not int for layer in layers) or layers != sorted(set(layers)) or layers[0] < 0 or layers[-1] >= get_path(config, "model.ltx.transformer_layers", 28):
        raise ConfigError("Spatial alignment layers must be sorted, unique and in range")
    teacher = settings.get("teacher", {})
    if teacher.get("kind") != "omnivggt" or not teacher.get("checkpoint"):
        raise ConfigError("Spatial forcing requires an omnivggt checkpoint")


def spatial_cosine_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
) -> torch.Tensor:
    """Compare matching [B,N,D] features using a bool [B,N] valid-token mask."""
    if (
        prediction.ndim != 3
        or target.shape != prediction.shape
        or mask.shape != prediction.shape[:2]
    ):
        raise ValueError(
            "Spatial feature shapes must match [B,N,D] with mask [B,N]; "
            f"got prediction={tuple(prediction.shape)}, target={tuple(target.shape)}, "
            f"mask={tuple(mask.shape)}"
        )
    valid = mask[..., None]
    prediction = prediction.float().masked_fill(~valid, 0)
    target = target.float().masked_fill(~valid, 0)
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("Nonfinite spatial features in valid tokens")
    error = 1 - (F.normalize(prediction, dim=-1, eps=1e-6) * F.normalize(target, dim=-1, eps=1e-6)).sum(-1)
    return ((error * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


@dataclass(frozen=True)
class SpatialForwardContext:
    capture: VideoTokenCaptureRequest
    target: torch.Tensor
    mask: torch.Tensor
