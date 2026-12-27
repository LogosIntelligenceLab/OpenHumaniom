"""Family-neutral public outputs for video-action generation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.utils import ModelOutput


@dataclass
class VideoActionGenerationOutput(ModelOutput):
    """Continuous action generation result.

    ``action_values`` remains in the checkpoint action layout and normalized
    space. The checkpoint Processor owns robot-specific denormalization and
    output-layout adaptation.
    """

    action_values: torch.Tensor | None = None
    video_values: torch.Tensor | None = None
    video_latents: torch.Tensor | None = None
    video_view_indices: torch.Tensor | None = None
