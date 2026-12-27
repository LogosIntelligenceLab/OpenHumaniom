"""Typed, request-scoped spatial feature selection."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VideoTokenCaptureRequest:
    layers: tuple[int, ...]
    token_indices: torch.Tensor

    def validate(self, *, layers: int, batch: int, tokens: int) -> None:
        if not self.layers or tuple(sorted(set(self.layers))) != self.layers:
            raise ValueError("Capture layers must be nonempty, sorted and unique")
        if self.layers[0] < 0 or self.layers[-1] >= layers:
            raise ValueError("Capture layer is outside the transformer")
        indices = self.token_indices
        if indices.dtype != torch.long or indices.ndim != 2 or indices.shape[0] != batch:
            raise ValueError("Capture indices must be int64 [B,N]")
        if indices.numel() == 0 or bool(((indices < 0) | (indices >= tokens)).any()):
            raise ValueError("Capture indices are empty or outside the video grid")

    def gather(self, tokens: torch.Tensor) -> torch.Tensor:
        indices = self.token_indices.to(tokens.device)
        return tokens.gather(1, indices[..., None].expand(-1, -1, tokens.shape[-1]))


@dataclass(frozen=True)
class FirstFrameTokenLayout:
    token_indices: torch.Tensor
    grid_size: tuple[int, int]
    latent_frame_indices: torch.Tensor
