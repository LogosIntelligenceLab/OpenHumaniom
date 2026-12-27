"""Typed, unreduced objective terms returned by family training capabilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

import torch


@dataclass(frozen=True)
class StructuredLossTerm:
    """One family-native objective before task reduction and weighting."""

    objective: str
    prediction: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor
    sample_weight: torch.Tensor
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    normalization_version: str = "fixed_physical_batch_v1"


FlowMatchingLossTerm = StructuredLossTerm


@dataclass(frozen=True)
class PreparedFlowInput:
    """Family-native noisy model input and matching prediction target."""

    noisy: torch.Tensor
    target: torch.Tensor
    sample_weight: torch.Tensor


@dataclass(frozen=True)
class VideoActionLossBundle:
    """Unreduced video/action objectives plus serializable diagnostics."""

    terms: tuple[StructuredLossTerm, ...]
    diagnostics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JointVLMVideoActionLossBundle:
    """Reserved composite-family output before joint-task reduction.

    No production task consumes this bundle yet. It fixes only the stable
    family/task ownership boundary; the request and Trainer contracts remain
    gated on a canonical runner fixture and gradient-ownership tests.
    """

    terms: tuple[StructuredLossTerm, ...]
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    parameter_owner_diagnostics: Mapping[str, Any] = field(
        default_factory=dict
    )


class VideoActionTrainingPort(Protocol):
    """Family-owned video/action training mathematics."""

    def encode_video(
        self,
        video: torch.Tensor,
        view_indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]: ...

    def prepare_video_flow(
        self,
        *,
        clean: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
        sample_weight: torch.Tensor,
        scheduler: Any,
        target_mode: str = "scheduler",
    ) -> PreparedFlowInput: ...

    def prepare_action_flow(
        self,
        *,
        clean: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
        sample_weight: torch.Tensor,
        scheduler: Any,
    ) -> PreparedFlowInput: ...

    def video_term(
        self,
        *,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        sample_weight: torch.Tensor,
    ) -> StructuredLossTerm: ...

    def action_term(
        self,
        *,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        sample_weight: torch.Tensor,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> StructuredLossTerm: ...


__all__ = [
    "FlowMatchingLossTerm",
    "JointVLMVideoActionLossBundle",
    "PreparedFlowInput",
    "StructuredLossTerm",
    "VideoActionLossBundle",
    "VideoActionTrainingPort",
]
