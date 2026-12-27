"""Transformers-compatible LTX video-action outputs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.modeling_outputs import ModelOutput


@dataclass
class LTXVideoActionOutput(ModelOutput):
    """Joint LTX video velocity and action velocity predictions."""

    pred_video_flow: torch.Tensor | None = None
    pred_action_flow: torch.Tensor | None = None
    video_tokens: torch.Tensor | None = None
    action_tokens: torch.Tensor | None = None
    captured_video_tokens: torch.Tensor | None = None
    spatial_alignment_features: torch.Tensor | None = None
