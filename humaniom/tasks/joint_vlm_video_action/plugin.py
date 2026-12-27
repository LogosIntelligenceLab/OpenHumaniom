"""Task contract for the stateless Unified-RG baseline."""

from __future__ import annotations

from humaniom.data.execution import DataExecutionDescriptor
from humaniom.models.capabilities import CapabilityRequirement
from humaniom.models.descriptors import ModelDescriptor
from humaniom.tasks.execution import (
    TaskArtifactRequirements,
    TaskExecutionPlan,
)
from humaniom.config.structured import ConfigError, get_path


class JointVLMVideoActionTaskPlugin:
    """Own paired data and the joint video and action objectives."""

    name = "joint_vlm_video_action"
    uses_video_action_config = True

    def training_adapter(self, config):
        if get_path(config, "data.format") == "prepared_robot":
            from .humaniom import launch

            return launch
        return None

    def resolve_artifact_requirements(self, config) -> TaskArtifactRequirements:
        if self.training_adapter(config or {}) is not None:
            # Prepared bundles carry their own normalization and deployment layouts.
            return TaskArtifactRequirements(
                action_state_norm=False, text_embedding_cache=False, action_format=False,
                serving_manifest=False, data_artifact_profile="joint_vlm_video_action",
            )
        return self.artifact_requirements()

    def artifact_requirements(self) -> TaskArtifactRequirements:
        return TaskArtifactRequirements(
            text_embedding_cache=False,
            serving_manifest=True,
            data_artifact_profile="joint_vlm_video_action",
        )

    def config_leaves(self):
        return (
            "data.batch_schema",
            "data.reasoner.pad_token_id",
            "data.reasoner.image.height",
            "data.reasoner.image.width",
            "data.reasoner.image.resize_mode",
            "data.reasoner.min_pixels",
            "training.spatial_forcing.enabled",
            "training.spatial_forcing.weight",
            "training.spatial_forcing.teacher.kind",
            "training.spatial_forcing.teacher.checkpoint",
        )

    def validate_config(self, resolved_config, *, phase: str) -> None:
        adapter = self.training_adapter(resolved_config)
        if adapter is not None:
            adapter.validate_recipe(resolved_config)
            return
        del phase
        from humaniom.tasks.joint_vlm_video_action.spatial_forcing import validate_spatial_forcing
        validate_spatial_forcing(resolved_config)
        profile = get_path(resolved_config, "task.execution.profile")
        if profile != "stateless_reasoner" or get_path(resolved_config, "data.batch_schema") != "joint_vlm_video_action_v1":
            raise ConfigError(
                "Unified execution profile and batch schema disagree"
            )
        if int(
            get_path(resolved_config, "data.reasoner.pad_token_id", -1)
        ) != 248044:
            raise ConfigError("Unified requires Qwen pad token ID 248044")
        min_pixels = get_path(resolved_config, "data.reasoner.min_pixels")
        if min_pixels is not None and (type(min_pixels) is not int or min_pixels <= 0):
            raise ConfigError("data.reasoner.min_pixels must be a positive integer or null")

    def instantiate_training_arguments(self, values):
        """Build training arguments for the joint task."""

        from humaniom.training.config.video_action import (
            VideoActionTrainingConfig,
        )

        return VideoActionTrainingConfig(**dict(values))

    def project_training_arguments(
        self,
        resolved_config,
        *,
        dataset_plan,
    ):
        from humaniom.training.config.projection import project_video_action_training_arguments

        values = project_video_action_training_arguments(resolved_config, dataset_plan=dataset_plan)
        values["unified_reasoner_pad_token_id"] = int(
            get_path(resolved_config, "data.reasoner.pad_token_id", 248044)
        )
        values["unified_reasoner_min_pixels"] = get_path(resolved_config, "data.reasoner.min_pixels")
        values["spatial_forcing"] = dict(get_path(resolved_config, "training.spatial_forcing", {}) or {})
        return values

    def architecture_manifest(self, config) -> dict:
        profile = get_path(config, "task.execution.profile", "stateless_reasoner")
        return {
            "execution_profile": profile,
            "objective_terms": ["video_flow", "action_flow"]
                + (["spatial_alignment"] if get_path(config, "training.spatial_forcing.enabled", False) else []),
            "language_ce": False,
            "reasoner_state_scope": "request",
            "reasoner_use_cache": False,
        }

    def build_data_config(self, resolved_config):
        """Project the resolved application config to the task data contract."""

        if self.training_adapter(resolved_config) is not None:
            from .humaniom.data import BundleInputs

            return BundleInputs.from_config(resolved_config)
        from humaniom.data.config import build_video_action_data_config

        return build_video_action_data_config(resolved_config)

    def model_training_inputs(self, data_assembly):
        extras = getattr(data_assembly.data_module, "extras", {})
        if "model_inputs" in extras:
            return extras["model_inputs"]
        return {
            "checkpoint_dataset_vocab": data_assembly.checkpoint_dataset_vocab,
            "dataset_mlp_vocab": data_assembly.dataset_mlp_vocab,
            "required_robot_identities": self.required_robot_identities(data_assembly),
        }

    def required_robot_identities(self, data_assembly):
        """Return identities consumed by the family robot-vocab service."""

        return tuple(data_assembly.required_robot_identities)

    def prepare_training_data(self, training_args, *, data_config, checkpoint_config_path,
                              model_runtime_settings=None):
        from .humaniom.data import BundleInputs

        if isinstance(data_config, BundleInputs):
            return data_config.assemble(training_args)
        from humaniom.tasks.joint_vlm_video_action.data import (
            prepare_training_data,
        )

        return prepare_training_data(
            training_args, data_config=data_config, checkpoint_config_path=checkpoint_config_path,
            model_runtime_settings=model_runtime_settings,
        )

    def build_trainer(self, **kwargs):
        from humaniom.tasks.joint_vlm_video_action.factory import (
            build_joint_vlm_video_action_trainer,
        )

        return build_joint_vlm_video_action_trainer(**kwargs)

    def resolve_execution_plan(
        self,
        *,
        profile: str,
        data_execution: DataExecutionDescriptor,
        model: ModelDescriptor,
    ) -> TaskExecutionPlan:
        normalized = str(profile).strip().lower()
        if normalized != "stateless_reasoner" or data_execution.kind != "paired_joint_batch":
            raise ValueError("Unified execution profile and data execution kind disagree")
        requirements = (
            CapabilityRequirement("video_diffusion_training"),
            CapabilityRequirement("action_prediction"),
            CapabilityRequirement("joint_vlm_video_action"),
        )
        available = {item.name: item for item in model.capabilities}
        for requirement in requirements:
            try:
                descriptor = available[requirement.name]
            except KeyError as exc:
                raise ValueError(
                    f"Model {model.family}/{model.variant} does not provide "
                    f"{requirement.name!r}"
                ) from exc
            requirement.validate(descriptor)
        model.require_qualification(
            task=self.name,
            execution_profile=normalized,
            data_execution=data_execution.kind,
        )
        return TaskExecutionPlan(
            task_name=self.name,
            objective_set=("video_flow", "action_flow"),
            trainer_profile=normalized,
            data_execution=data_execution,
            evaluator_names=("numeric", "video_sample", "open_loop_action"),
            artifact_hook_names=(),
            required_capabilities=requirements,
        )


def get_task_plugin() -> JointVLMVideoActionTaskPlugin:
    return JointVLMVideoActionTaskPlugin()


__all__ = ["JointVLMVideoActionTaskPlugin", "get_task_plugin"]
