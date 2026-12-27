"""Training-only shared projection and feature-dependent layer gates."""

import torch
from torch import nn


class SpatialAlignmentHead(nn.Module):
    def __init__(self, input_dim: int, target_dim: int, layers: tuple[int, ...]):
        super().__init__()
        self.layers = tuple(layers)
        with torch.random.fork_rng(devices=[]):
            self.projector = nn.Sequential(
                nn.LayerNorm(input_dim), nn.Linear(input_dim, target_dim),
                nn.GELU(), nn.Linear(target_dim, target_dim),
            )
            self.gate = nn.Linear(input_dim, target_dim) if len(layers) > 1 else None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1] != len(self.layers):
            raise ValueError("Spatial features must be [B,selected_layers,N,D]")
        projected = self.projector(features)
        if self.gate is not None:
            projected = projected * self.gate(features).sigmoid()
        return projected.sum(dim=1)
