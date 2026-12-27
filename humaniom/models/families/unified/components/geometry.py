"""G1 stereo inference and checkpoint geometry modules."""
from __future__ import annotations

import torch
from torch import nn


class GeometryAuxiliaryHead(nn.Module):
    """Predict one relative inverse-depth value per observed image token."""

    def __init__(self, feature_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(), nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError('Geometry image features must be [B,N,D]')
        dtype = self.projection[1].weight.dtype
        return self.projection(features.to(dtype)).squeeze(-1)


class PointGeometryEncoder(nn.Module):
    """Pool masked local XYZ/RGB/quality points into one action residual."""

    def __init__(self, output_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(7, 64), nn.SiLU(), nn.Linear(64, 128), nn.SiLU(),
            nn.Linear(128, hidden_dim), nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(2 * hidden_dim, output_dim), nn.LayerNorm(output_dim),
        )
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, points: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if points.ndim != 3 or points.shape[-1] != 7:
            raise ValueError('Geometry points must be [B,N,7]')
        if tuple(valid.shape) != tuple(points.shape[:2]):
            raise ValueError('Geometry validity must be [B,N]')
        valid = valid.to(device=points.device, dtype=torch.bool)
        clean = points.masked_fill(~valid[..., None], 0)
        if not bool(torch.isfinite(clean).all()):
            raise ValueError('Valid geometry points contain non-finite values')
        encoded = self.point_mlp(clean.to(self.point_mlp[0].weight.dtype))
        present = valid.any(1, keepdim=True)
        maximum = encoded.masked_fill(~valid[..., None], -torch.inf).amax(1)
        maximum = torch.where(present, maximum, torch.zeros_like(maximum))
        mean = (encoded * valid[..., None]).sum(1)
        mean = mean / valid.sum(1, keepdim=True).clamp_min(1)
        residual = self.fusion(torch.cat([maximum, mean], dim=-1))
        residual = residual * present.to(residual.dtype) * self.gate.tanh()
        return residual[:, None, :]
