"""Task execution contracts independent of concrete Trainer classes."""

from __future__ import annotations

from dataclasses import dataclass

from humaniom.data.execution import DataExecutionDescriptor
from humaniom.models.capabilities import CapabilityRequirement


@dataclass(frozen=True)
class TaskArtifactRequirements:
    """Task-owned applicability of shared checkpoint artifact groups."""

    action_state_norm: bool = True
    text_embedding_cache: bool = True
    action_format: bool = True
    serving_manifest: bool = True
    portable_transformers_layer: bool = True
    data_artifact_profile: str = "video_action"


@dataclass(frozen=True)
class TaskExecutionPlan:
    """Resolved objective, Trainer-profile, and data execution contract."""

    task_name: str
    objective_set: tuple[str, ...]
    trainer_profile: str
    data_execution: DataExecutionDescriptor
    evaluator_names: tuple[str, ...]
    artifact_hook_names: tuple[str, ...]
    required_capabilities: tuple[CapabilityRequirement, ...]

    @property
    def qualification_key(self) -> str:
        return (
            f"{self.task_name}:{self.trainer_profile}:"
            f"{self.data_execution.kind}"
        )
