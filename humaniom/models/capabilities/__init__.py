"""Typed interfaces shared by model families and tasks."""

from __future__ import annotations

from humaniom.models.capabilities.base import (
    CapabilityDescriptor,
    CapabilityRegistry,
    CapabilityRequirement,
)
__all__ = [
    "CapabilityDescriptor",
    "CapabilityRegistry",
    "CapabilityRequirement",
    "FlowMatchingLossTerm",
    "JointVLMVideoActionLossBundle",
    "JointReasonerRequest",
    "JointVideoActionGeneratorRequest",
    "PreparedFlowInput",
    "StructuredLossTerm",
    "VideoActionLossBundle",
    "VideoActionTrainingPort",
    "VideoActionGenerationOutput",
]


def __getattr__(name: str):
    if name in {"JointReasonerRequest", "JointVideoActionGeneratorRequest"}:
        from humaniom.models.capabilities import joint_vlm_video_action

        return getattr(joint_vlm_video_action, name)
    if name in {
        "FlowMatchingLossTerm",
        "JointVLMVideoActionLossBundle",
        "PreparedFlowInput",
        "StructuredLossTerm",
        "VideoActionLossBundle",
        "VideoActionTrainingPort",
    }:
        from humaniom.models.capabilities import loss_terms

        return getattr(loss_terms, name)
    if name == "VideoActionGenerationOutput":
        from humaniom.models.capabilities.video_action_outputs import (
            VideoActionGenerationOutput,
        )

        return VideoActionGenerationOutput
    raise AttributeError(name)
