"""Frozen, offline-loaded OmniVGGT features for spatial supervision."""

import json
from collections import OrderedDict
from contextlib import nullcontext
from importlib.resources import files
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from humaniom.contracts.artifacts import artifact_digest


_SPEC = json.loads((files("configs") / "dependencies" / "omnivggt_sla.json").read_text())
TEACHER_PACKAGE_VERSION = f"Livioni/OmniVGGT-official@{_SPEC['source_commit']}"


def _official_aggregator():
    try:
        from omnivggt.layers.vision_transformer import vit_large
        from omnivggt.models import omnivggt_aggregator
    except ImportError as exc:
        raise ImportError(
            f"Cannot import {TEACHER_PACKAGE_VERSION} ({exc}). "
            "Follow the G1 setup in doc/real_world/finetuning.md#spatial-supervision."
        ) from exc
    if artifact_digest(omnivggt_aggregator.__file__) != _SPEC["aggregator_sha256"]:
        raise RuntimeError(f"Expected the official RGB aggregator from {TEACHER_PACKAGE_VERSION}")

    class OfflineAggregator(omnivggt_aggregator.ZeroAggregator):
        def __build_patch_embed__(self, patch_embed, img_size, patch_size, num_register_tokens, *, embed_dim):
            # The complete OmniVGGT checkpoint already contains the DINOv2 backbone.
            # Construct the same ViT without the upstream torch.hub download.
            if patch_embed != "dinov2_vitl14_reg" or embed_dim != 1024:
                raise ValueError("Expected the OmniVGGT ViT-L/14 backbone")
            self.patch_embed = vit_large(
                img_size=img_size, patch_size=patch_size, num_register_tokens=num_register_tokens,
                interpolate_antialias=True, interpolate_offset=0.0, block_chunks=0, init_values=1.0,
            )

    return OfflineAggregator()


def teacher_weight_file(checkpoint: str) -> Path:
    path = Path(checkpoint)
    return path / "OmniVGGT.safetensors" if path.is_dir() else path


def teacher_target_dim(checkpoint: str) -> int:
    with safe_open(teacher_weight_file(checkpoint), framework="pt", device="cpu") as weights:
        return 2 * weights.get_slice("aggregator.frame_blocks.0.norm1.weight").get_shape()[0]


def spatial_position_encoding(height, width, dim, *, device, aspect_ratio):
    """Use SLA's diagonal-normalized UV and sine/cosine convention."""
    diagonal = (aspect_ratio ** 2 + 1) ** 0.5
    x = torch.linspace(-1 + 1 / width, 1 - 1 / width, width, device=device) * aspect_ratio / diagonal
    y = torch.linspace(-1 + 1 / height, 1 - 1 / height, height, device=device) / diagonal
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    omega = 100 ** (-torch.arange(dim // 4, device=device, dtype=torch.float64) / (dim // 4))
    phases = [grid[..., None].double() * omega for grid in (xx, yy)]
    return (0.1 * torch.cat([part for phase in phases for part in (phase.sin(), phase.cos())], -1)).float()


class OmniVGGTTeacher:
    """Keep teacher weights outside the student module and optimizer trees."""

    _GEOMETRY_CACHE_MAX_BYTES = 64 * 1024 * 1024
    _GEOMETRY_CACHE_MAX_ENTRIES = 16

    def __init__(self, checkpoint: str, device: torch.device):
        self.target_dim = teacher_target_dim(checkpoint)
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.model = _official_aggregator()
        state = load_file(str(teacher_weight_file(checkpoint)))
        unexpected = [k for k in state if not k.startswith(("aggregator.", "camera_head.", "point_head.", "depth_head."))]
        if unexpected:
            raise ValueError(f"Unexpected OmniVGGT weights: {unexpected}")
        self.model.load_state_dict(
            {k.removeprefix("aggregator."): v for k, v in state.items() if k.startswith("aggregator.")},
            strict=True,
        )
        self.model.eval().requires_grad_(False).to(device)
        self.device = device

    def _geometry(self, height, width, grid_size):
        """Reuse bounded, image-independent geometry without retaining targets."""
        key = (height, width, tuple(grid_size), self.target_dim, self.model.patch_size,
            str(self.device), torch.get_default_dtype())
        cache = self.__dict__.setdefault('_geometry_cache', OrderedDict())
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        scale = 518 / max(height, width)
        resized_h, resized_w = max(1, round(height * scale)), max(1, round(width * scale))
        patch = self.model.patch_size
        padded_h, padded_w = ((value + patch - 1) // patch * patch for value in (resized_h, resized_w))
        patch_h, patch_w = padded_h // patch, padded_w // patch
        position = spatial_position_encoding(patch_h, patch_w, self.target_dim,
            device=self.device, aspect_ratio=width / height)
        y = (torch.arange(grid_size[0], device=self.device) + 0.5) / grid_size[0] * resized_h / padded_h
        x = (torch.arange(grid_size[1], device=self.device) + 0.5) / grid_size[1] * resized_w / padded_w
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        grid = torch.stack((xx, yy), -1) * 2 - 1
        geometry = (resized_h, resized_w, padded_h, padded_w, patch_h, patch_w, position, grid)
        size = sum(value.numel() * value.element_size() for value in geometry[-2:])
        used = self.__dict__.get('_geometry_cache_bytes', 0)
        while cache and (used + size > self._GEOMETRY_CACHE_MAX_BYTES
                or len(cache) >= self._GEOMETRY_CACHE_MAX_ENTRIES):
            _, expired = cache.popitem(last=False)
            used -= sum(value.numel() * value.element_size() for value in expired[-2:])
        if size <= self._GEOMETRY_CACHE_MAX_BYTES:
            cache[key] = geometry
            used += size
        self._geometry_cache_bytes = used
        return geometry

    @torch.no_grad()
    def __call__(self, images: torch.Tensor, valid_views: torch.Tensor, grid_size: tuple[int, int]):
        """Align each sample's valid current RGB views to its student grid."""
        batch, views, channels, height, width = images.shape
        if channels != 3 or not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
            raise ValueError("Teacher RGB must be finite [B,V,3,H,W] in [0,1]")
        if valid_views.dtype != torch.bool or tuple(valid_views.shape) != (batch, views):
            raise ValueError('Teacher valid views must be a bool [B,V] mask')
        target = torch.zeros(batch, views, *grid_size, self.target_dim, device=self.device)
        resized_h, resized_w, padded_h, padded_w, patch_h, patch_w, position, base_grid = self._geometry(height, width, grid_size)
        counts = valid_views.sum(-1)
        for count in counts.unique().tolist():
            if count == 0:
                continue
            rows = torch.where(counts == count)[0]
            row_positions, view_positions = torch.where(valid_views[rows])
            source_rows = rows[row_positions]
            selected = images[source_rows, view_positions].reshape(len(rows), count, channels, height, width)
            selected = F.interpolate(selected.flatten(0, 1).float(), size=(resized_h, resized_w),
                mode="bicubic", align_corners=False).clamp(0, 1)
            selected = F.pad(selected, (0, padded_w - resized_w, 0, padded_h - resized_h), value=1)
            autocast = torch.autocast("cuda", dtype=torch.bfloat16) if self.device.type == "cuda" else nullcontext()
            with autocast:
                # Empty index lists select RGB only. Upstream still reads depth.device.
                features, start = self.model.inference(
                    images=selected.reshape(len(rows), count, 3, padded_h, padded_w),
                    extrinsics=None, intrinsics=None, depth=selected.new_empty(0), mask=None,
                    depth_gt_index=[], camera_gt_index=[],
                )
            feature = features[-1][:, :, start:, :].float().reshape(-1, patch_h, patch_w, self.target_dim)
            del features
            feature = (feature + position).permute(0, 3, 1, 2)
            # Map student pixel centers through the teacher's bottom/right padding.
            grid = base_grid.expand(feature.shape[0], -1, -1, -1)
            pooled = F.grid_sample(feature, grid, mode="bilinear", padding_mode="border", align_corners=False)
            pooled = pooled.permute(0, 2, 3, 1).reshape(len(rows), count, *grid_size, self.target_dim)
            target[source_rows, view_positions] = pooled.reshape(-1, *grid_size, self.target_dim)
        return target.flatten(1, 3).detach()
