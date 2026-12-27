from dataclasses import dataclass
from pathlib import Path
from typing import Any

from humaniom.models.checkpointing.inspection import checkpoint_robot_identity
from humaniom.runtime.logging import _emit_startup_message


@dataclass(frozen=True)
class TrainingCheckpointPlan:
    """Resolved checkpoint inputs for one training attempt."""

    pretrained_path: Any
    config_source_path: Any
    reset_robot_embedding: bool
    source_robot: str | None

    def robot_condition(self, required_identities) -> str:
        """A policy owns one vector for its target robot."""
        required = set(required_identities)
        if self.source_robot is None:
            if not self.reset_robot_embedding:
                raise ValueError("Checkpoint has no verified robot identity")
            if len(required) != 1:
                raise ValueError("Single-robot initialization requires exactly one robot identity")
            return next(iter(required))
        if required != {self.source_robot}:
            raise ValueError(f"Checkpoint robot identity mismatch: {self.source_robot} vs {sorted(required)}")
        return self.source_robot


def resolve_training_checkpoint_plan(
    training_args,
    runtime_decision,
    *,
    resolve_robot_embedding: bool = True,
) -> TrainingCheckpointPlan:
    """Resolve initialization inputs without loading a model."""

    pretrained_path = runtime_decision.pretrained_model_path
    training_output_dir = Path(str(training_args.output_dir)).expanduser().resolve()
    decision_output_dir = Path(str(runtime_decision.output_dir)).expanduser().resolve()
    if training_output_dir != decision_output_dir:
        raise ValueError(
            "RuntimeDecision output_dir does not match TrainingArguments: "
            f"{runtime_decision.output_dir!r} vs {training_args.output_dir!r}"
        )
    _emit_startup_message(
        "runtime checkpoint decision: mode=%s path=%s reason=%s"
        % (
            runtime_decision.checkpoint_mode,
            runtime_decision.selected_checkpoint_path,
            runtime_decision.selection_reason,
        )
    )

    config_source_path = pretrained_path

    native_initialization = (
        getattr(training_args, "motion_action_layout", None)
        and getattr(training_args, "reset_action_state_projections", False)
    )
    reset = bool(
        resolve_robot_embedding
        and getattr(training_args, "robot_embed_enabled", False)
        and (not pretrained_path or native_initialization)
    )
    source_robot = None
    if resolve_robot_embedding and config_source_path and not reset:
        source_robot = checkpoint_robot_identity(config_source_path)
        if source_robot is None and getattr(training_args, "robot_embed_enabled", False):
            raise ValueError("Checkpoint has no verified robot identity")

    return TrainingCheckpointPlan(
        pretrained_path=pretrained_path,
        config_source_path=config_source_path,
        reset_robot_embedding=reset,
        source_robot=source_robot,
    )
