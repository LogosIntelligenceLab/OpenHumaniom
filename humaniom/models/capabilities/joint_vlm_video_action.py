"""Typed requests shared by the joint task and composite model family."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from humaniom.models.capabilities.spatial_alignment import VideoTokenCaptureRequest


@dataclass(frozen=True)
class TextReasonerRequest:
    """A text-only stateless Reasoner request with no visual fields."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor | None = None
    mm_token_type_ids: torch.Tensor | None = None


@dataclass(frozen=True)
class JointTextStateActionRequest:
    """Action flow conditioned on language and one clean current state."""

    future_noisy_actions: torch.Tensor
    action_timestep: torch.Tensor
    state: torch.Tensor
    state_dim_mask: torch.Tensor
    has_state: torch.Tensor
    state_token_mask: torch.Tensor | None = None
    action_fps: torch.Tensor | float | None = None
    robot_names: list[str] | None = None
    dataset_mlp_names: list[str] | None = None
    action_dim_mask: torch.Tensor | None = None


@dataclass(frozen=True)
class JointReasonerRequest:
    """One stateless multimodal Reasoner request."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    position_ids: torch.Tensor | None = None
    mm_token_type_ids: torch.Tensor | None = None


@dataclass(frozen=True)
class JointVideoActionGeneratorRequest:
    """Explicit LTX inputs accepted by the Unified model."""

    future_noisy_latents: torch.Tensor
    future_timestep: torch.Tensor
    future_noisy_actions: torch.Tensor
    action_timestep: torch.Tensor
    video_token_capture: VideoTokenCaptureRequest | None = None
    action_sigma: torch.Tensor | None = None
    committed_action_prefix: torch.Tensor | None = None
    committed_action_prefix_lengths: torch.Tensor | None = None
    video_fps: torch.Tensor | None = None
    action_fps: torch.Tensor | None = None
    future_latent_view_indices: torch.Tensor | None = None
    future_cross_view_latent_indices: torch.Tensor | None = None
    robot_names: list[str] | None = None
    dataset_mlp_names: list[str] | None = None
    action_dim_mask: torch.Tensor | None = None
    state: torch.Tensor | None = None
    state_dim_mask: torch.Tensor | None = None
    state_token_mask: torch.Tensor | None = None
    has_state: torch.Tensor | None = None
    skip_action_branch: bool = False
    backbone_noisy_actions: torch.Tensor | None = None
    backbone_action_timestep: torch.Tensor | None = None

    @classmethod
    def from_mapping(
        cls,
        inputs: Mapping[str, object],
    ) -> "JointVideoActionGeneratorRequest":
        allowed = frozenset(cls.__dataclass_fields__)
        unexpected = sorted(set(inputs) - allowed)
        if unexpected:
            raise ValueError(
                "Unsupported Unified generator input field(s): "
                + ", ".join(unexpected)
            )
        required = {
            name: _required_tensor(inputs, name)
            for name in (
                "future_noisy_latents",
                "future_timestep",
                "future_noisy_actions",
                "action_timestep",
            )
        }
        optional = {
            name: inputs[name]
            for name in allowed - set(required)
            if name in inputs
        }
        return cls(**required, **optional)


def _required_tensor(
    inputs: Mapping[str, object],
    name: str,
) -> torch.Tensor:
    value = inputs.get(name)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"Unified generator input {name!r} must be a tensor")
    return value


__all__ = ["JointReasonerRequest", "JointVideoActionGeneratorRequest", "TextReasonerRequest", "JointTextStateActionRequest"]
