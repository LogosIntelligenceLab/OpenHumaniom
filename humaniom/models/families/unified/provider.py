"""Static provider for the Unified-RG composite checkpoint family."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from humaniom.config.structured import ConfigError, get_path
from humaniom.contracts.model_grid import ModelGridContract
from humaniom.models.capabilities import (
    CapabilityDescriptor,
    CapabilityRegistry,
)
from humaniom.models.checkpointing.spec import PortablePackageSpec
from humaniom.models.descriptors import (
    ModelDescriptor,
    ModelRuntimeRequirements,
    ModelTrainingBuild,
    ModelTrainingRequirements,
    ServingRuntimeSupport,
)


_GENERATOR_VARIANTS = {
    "moe_parallel": "video_action_moe",
    "motion_parallel": "video_action_motion",
}


class UnifiedModelProvider:
    """Own the Qwen3.5-0.8B plus LTX MoE stateless route."""

    family = "unified"

    def build_humaniom_model(self, checkpoint, recipe, *, cpu):
        from .training.humaniom import build

        return build(checkpoint, recipe, cpu)

    def build_humaniom_collator(self, checkpoint):
        from .training.humaniom import Collate

        return Collate(checkpoint)

    def humaniom_policy_io(self):
        """Expose the same native policy adapters used for checkpoint inference."""
        from .inference import PROFILES, validate_observation
        from .processing_unified import load_unified_processor

        return PROFILES, validate_observation, load_unified_processor

    def supported_variants(self) -> tuple[str, ...]:
        return ("qwen3_5_ltx_moe",)

    def descriptor(self, variant: str) -> ModelDescriptor:
        normalized = str(variant).strip().lower()
        if normalized not in self.supported_variants():
            raise ValueError(f"Unknown Unified variant {variant!r}")
        return ModelDescriptor(
            family=self.family,
            variant=normalized,
            capabilities=(
                CapabilityDescriptor(
                    "composite_checkpoint",
                    properties={
                        "reasoner_family": "qwen3_5",
                        "generator_family": "ltx",
                    },
                ),
                CapabilityDescriptor(
                    "video_diffusion_training",
                    properties={"generator_family": "ltx"},
                ),
                CapabilityDescriptor(
                    "action_prediction",
                    properties={"generator_family": "ltx",
                                "standard_moe_state_conditioning_default": "action_prefix",
                                "motion_expert_disable_supported": True,
                                "state_conditioning_variants": ["moe_parallel", "motion_parallel"]},
                ),
                CapabilityDescriptor(
                    "joint_vlm_video_action",
                    properties={
                        "reasoner_gradient": False,
                        "answer_ce_training": True,
                        "reasoner_state_scope": "request",
                        "t5_text_conditioning": False,
                    },
                ),
                CapabilityDescriptor("spatial_alignment", properties={"capture": "video_block_output"}),
            ),
            supported_qualifications=(
                "joint_vlm_video_action:stateless_reasoner:paired_joint_batch",
            ),
        )

    def training_requirements(self) -> ModelTrainingRequirements:
        return ModelTrainingRequirements(robot_embedding=True)

    def config_leaves(self) -> tuple[str, ...]:
        from humaniom.models.families.ltx.provider import LTXModelProvider

        return tuple(
            dict.fromkeys(
                LTXModelProvider().config_leaves()
                + (
                    "model.unified.architecture_mode",
                    "model.unified.layer_map",
                    "model.unified.reasoner_prefix_block_count",
                    "model.unified.generator_tail_without_reasoner_prefix",
                    "model.unified.capture_point",
                    "model.unified.bridge_initialization",
                    "model.unified.enable_thinking",
                    "model.unified.autoregressive_reasoning",
                    "model.unified.prefix_position_mode",
                    "model.unified.t5_text_conditioning_enabled",
                    "model.unified.attention_backend",
                    "model.unified.reasoner_gated_delta_cuda_graph",
                    "model.unified.reasoner_gated_delta_backend",
                    "model.unified.reasoner_gated_delta_package_root",
                    "model.unified.reasoner_single_patch_projection",
                    "model.unified.reasoner_patch_projection_accumulation",
                    "model.unified.reasoner_state.mode",
                    "model.unified.reasoner_state.scope",
                    "model.unified.reasoner_state.use_cache",
                    "model.unified.reasoner_state.past_key_values",
                    "model.unified.reasoner_state.persist_across_control_steps",
                    "model.unified.reasoner_state.bridge_history_mode",
                    "model.freeze.reasoner",
                    "model.conditioning.spatial_alignment.layers",
                    "model.freeze.vae",
                    "optimizer.parameter_groups.generator_learning_rate",
                    "optimizer.parameter_groups.bridge_learning_rate",
                )
            )
        )

    def required_config_fields(self, resolved_config) -> tuple[str, ...]:
        del resolved_config
        return ("model.initialization.path",)

    def validate_config(self, resolved_config, *, phase: str) -> None:
        del phase
        if get_path(resolved_config, "model.action_head.expert_channels") is not None:
            from humaniom.models.families.ltx.action.motion_layout import motion_partition

            layout = get_path(resolved_config, "model.vla.motion_action_layout")
            width = get_path(resolved_config, "model.action_head.max_dim")
            if not isinstance(layout, str):
                raise ConfigError("Expected a native motion action layout")
            try:
                groups = motion_partition(width, layout)
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
            if [len(group) for group in groups] != get_path(resolved_config, "model.action_head.expert_channels"):
                raise ConfigError("Expert channels must match the motion action layout")
            return
        patch_enabled = get_path(resolved_config, "model.unified.reasoner_single_patch_projection", False)
        if type(patch_enabled) is not bool:
            raise ConfigError("reasoner_single_patch_projection must be bool")
        patch_accumulation = get_path(resolved_config, "model.unified.reasoner_patch_projection_accumulation", "float32")
        if patch_accumulation not in ("float32", "native"):
            raise ConfigError("reasoner_patch_projection_accumulation must be float32 or native")
        if patch_accumulation == "native" and not patch_enabled:
            raise ConfigError("native patch accumulation requires reasoner_single_patch_projection=true")
        graph_enabled = get_path(resolved_config, "model.unified.reasoner_gated_delta_cuda_graph", False)
        if type(graph_enabled) is not bool:
            raise ConfigError("reasoner_gated_delta_cuda_graph must be bool")
        from humaniom.models.families.unified.components.reasoner_gated_delta import validate_gated_delta_backend
        try:
            validate_gated_delta_backend(
                get_path(resolved_config, "model.unified.reasoner_gated_delta_backend", "native"),
                get_path(resolved_config, "model.unified.reasoner_gated_delta_package_root", None),
                cuda_graph=graph_enabled,
            )
        except ValueError as error:
            raise ConfigError(str(error)) from error
        expected = {
            "model.variant": "qwen3_5_ltx_moe",
            "task.name": "joint_vlm_video_action",
            "task.execution.profile": "stateless_reasoner",
            "data.execution.kind": "paired_joint_batch",
            "model.ltx.variant": "ltxv_2b",
            "model.unified.architecture_mode": "bridged_dual_tower_v1",
            "model.unified.layer_map": "identity_24_to_first_24",
            "model.unified.reasoner_prefix_block_count": 24,
            "model.unified.generator_tail_without_reasoner_prefix": 4,
            "model.unified.capture_point": "pre_mixer_normalized_hidden",
            "model.unified.bridge_initialization": "repeat_scaled_ltx_kv_v1",
            "model.unified.enable_thinking": False,
            "model.unified.autoregressive_reasoning": False,
            "model.unified.prefix_position_mode": "none_v1",
            "model.unified.t5_text_conditioning_enabled": False,
            "model.unified.reasoner_state.mode": "stateless",
            "model.unified.reasoner_state.scope": "request",
            "model.unified.reasoner_state.use_cache": False,
            "model.unified.reasoner_state.past_key_values": "none",
            "model.unified.reasoner_state.persist_across_control_steps": False,
            "model.unified.reasoner_state.bridge_history_mode": "current_turn_only",
            "model.freeze.reasoner": True,
            "model.freeze.vae": True,
            "optimizer.bf16": True,
        }
        generator_variant = get_path(resolved_config, "model.vla.variant")
        if generator_variant not in _GENERATOR_VARIANTS:
            raise ConfigError("Unified supports moe_parallel or motion_parallel generators")
        if generator_variant == "motion_parallel":
            from humaniom.models.families.ltx.action.motion_layout import resolve_motion_layout

            width = get_path(resolved_config, "model.action_head.max_dim")
            layout = get_path(resolved_config, "data.action.layout")
            native = get_path(resolved_config, "model.vla.motion_action_layout")
            try:
                if resolve_motion_layout(width, native) != layout:
                    raise ValueError("Unified motion expert and data action layouts differ")
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
        compile_dit = get_path(resolved_config, "model.ltx.compile_dit", False)
        if type(compile_dit) is not bool:
            raise ConfigError("model.ltx.compile_dit must be a bool")
        if compile_dit and get_path(
            resolved_config, "model.ltx.compile_dit_eager_numerics", False
        ) is not True:
            raise ConfigError(
                "Unified generator compile requires "
                "model.ltx.compile_dit_eager_numerics=true"
            )
        mismatches = {
            path: {"expected": value, "actual": get_path(resolved_config, path)}
            for path, value in expected.items()
            if get_path(resolved_config, path) != value
        }
        if mismatches:
            raise ConfigError(f"Unified contract mismatch: {mismatches}")
        if get_path(resolved_config, "data.text_embeddings.path") is not None:
            raise ConfigError("Unified does not consume T5 text caches")
        if get_path(resolved_config, "data.text_embeddings.paths", []) or []:
            raise ConfigError("Unified does not consume T5 text caches")
        if bool(get_path(resolved_config, "data.text_embeddings.auto_build", False)):
            raise ConfigError("Unified forbids text-cache auto-build")
        if bool(get_path(resolved_config, "data.text_embeddings.use_precomputed", False)):
            raise ConfigError("Unified does not consume precomputed T5 inputs")
        if bool(get_path(resolved_config, "data.text_embeddings.required", False)):
            raise ConfigError("Unified does not require precomputed T5 inputs")
        if bool(
            get_path(resolved_config, "data.text_embeddings.disable_language", False)
        ):
            raise ConfigError(
                "Unified must retain sample task text for the Reasoner"
            )
        bridge_lr = float(
            get_path(
                resolved_config,
                "optimizer.parameter_groups.bridge_learning_rate",
                0.0,
            )
            or 0.0
        )
        generator_lr = float(
            get_path(
                resolved_config,
                "optimizer.parameter_groups.generator_learning_rate",
                0.0,
            )
            or 0.0
        )
        if bridge_lr <= 0 or generator_lr <= 0:
            raise ConfigError("Unified optimizer group LRs must be positive")
        base_lr = float(
            get_path(resolved_config, "optimizer.learning_rate", 0.0) or 0.0
        )
        if generator_lr != base_lr:
            raise ConfigError(
                "generator_learning_rate must equal optimizer.learning_rate"
            )
        from humaniom.models.families.ltx.provider import LTXModelProvider

        generator_view = deepcopy(resolved_config)
        generator_view["model"]["variant"] = _GENERATOR_VARIANTS[generator_variant]
        LTXModelProvider().validate_config(generator_view, phase="training")

    def project_training_arguments(self, resolved_config):
        from humaniom.models.families.ltx.provider import LTXModelProvider

        generator_view = deepcopy(resolved_config)
        generator_variant = get_path(resolved_config, "model.vla.variant", "moe_parallel")
        generator_view["model"]["variant"] = _GENERATOR_VARIANTS[generator_variant]
        values = dict(
            LTXModelProvider().project_training_arguments(generator_view)
        )
        values.update(
            {
                "spatial_alignment_layers": get_path(resolved_config, "model.conditioning.spatial_alignment.layers", []),
                "unified_attention_backend": get_path(
                    resolved_config,
                    "model.unified.attention_backend",
                    "flash_attention_2",
                ),
                "unified_reasoner_gated_delta_cuda_graph": get_path(
                    resolved_config, "model.unified.reasoner_gated_delta_cuda_graph", False,
                ),
                "unified_reasoner_gated_delta_backend": get_path(
                    resolved_config, "model.unified.reasoner_gated_delta_backend", "native",
                ),
                "unified_reasoner_gated_delta_package_root": get_path(
                    resolved_config, "model.unified.reasoner_gated_delta_package_root", None,
                ),
                "unified_reasoner_single_patch_projection": get_path(
                    resolved_config, "model.unified.reasoner_single_patch_projection", False,
                ),
                "unified_reasoner_patch_projection_accumulation": get_path(
                    resolved_config, "model.unified.reasoner_patch_projection_accumulation", "float32",
                ),
                "bridge_learning_rate": float(
                    get_path(
                        resolved_config,
                        "optimizer.parameter_groups.bridge_learning_rate",
                    )
                ),
                "save_safetensors": False,
            }
        )
        return values

    def runtime_requirements(self, resolved_config):
        del resolved_config
        return ModelRuntimeRequirements()

    def requires_text_embedding_cache_manifest(self) -> bool:
        return False

    def validate_text_embedding_cache_manifest(
        self,
        manifest,
        *,
        expected_dim: int,
    ) -> tuple[str, ...]:
        del manifest, expected_dim
        return ()

    def model_grid_contract(self, resolved_config):
        return ModelGridContract(
            schema_version=1,
            family=self.family,
            variant=str(get_path(resolved_config, "model.variant")),
            spatial_downsample=32,
            temporal_downsample=8,
            patch_size_t=1,
            patch_size_h=1,
            patch_size_w=1,
            height_multiple=32,
            width_multiple=32,
            raw_frame_rule="first_frame_plus_future_frames",
            dynamic_spatial=True,
        )

    def validate_data_grid(self, resolved_config, source_sizes) -> None:
        contract = self.model_grid_contract(resolved_config)
        invalid = [
            f"{source_id}={int(size.height)}x{int(size.width)}"
            for source_id, size in sorted(source_sizes.items())
            if int(size.height) % int(contract.height_multiple)
            or int(size.width) % int(contract.width_multiple)
        ]
        if invalid:
            raise ConfigError(
                "Unified LTX views must be divisible by 32x32; got "
                + ", ".join(invalid)
            )

    def recognizes_model_config(self, model_config) -> bool:
        return str(model_config.get("model_type", "")) == "unified"

    def portable_package_spec(self, model_config, *, finetune_base=False):
        from functools import partial
        from .checkpointing.export import checkpoint_sources, prepare_config

        if not self.recognizes_model_config(model_config):
            raise ValueError("Not a Unified-RG checkpoint")
        profile = model_config.get("humaniom_inference_profile")
        if finetune_base and profile is not None:
            raise ValueError("A robot policy cannot be exported as a fine-tuning base")
        root = Path(__file__).parent
        spec = PortablePackageSpec(
            family=self.family,
            variant="qwen3_5_ltx_moe",
            model_type="unified",
            source_builder=partial(checkpoint_sources, base=finetune_base, profile=profile,
                                   generator=model_config.get("generator_config", {})),
            prepare_config=partial(prepare_config, base=finetune_base),
            original_modules=(root / "configuration_unified.py", root / "variants/qwen3_5_ltx_moe/model.py"),
            config_module="configuration_humaniom",
            config_class="UnifiedConfig",
            model_module="modeling_humaniom",
            model_class="UnifiedQwen35LTXMoEModel",
            processor_module="processing_humaniom",
            processor_class="HumaniomProcessor",
            required_artifacts=(),
            checkpoint_required_artifacts=(
                "unified_processor.json",
                "reasoner_processor/tokenizer_config.json",
                "reasoner_processor/processor_config.json",
            ),
            processor_profile="unified_video_action_v1",
            inference_api="generate_actions",
        )
        if finetune_base:
            return replace(spec, processor_profile="checkpoint_native", inference_api="",
                           required_artifacts=(*spec.checkpoint_required_artifacts, "reasoner_processor/tokenizer.json"))
        if profile is None:
            if model_config.get("checkpoint_local_processor"):
                return replace(spec, processor_profile="checkpoint_native",
                               required_artifacts=spec.checkpoint_required_artifacts)
            return spec
        from .inference import PROFILES

        if (not isinstance(profile, str) or profile not in PROFILES
                or model_config["generator_config"]["motion_action_layout"] != profile):
            raise ValueError("Invalid humaniom inference profile")
        assets = (*spec.checkpoint_required_artifacts, "reasoner_processor/tokenizer.json",
                  "humaniom_inference.json", "example.npz", "model.safetensors")
        return replace(spec, processor_profile="checkpoint_native", inference_api="inference",
                       required_artifacts=assets, checkpoint_required_artifacts=assets)

    def serving_model_dependencies(self, resolved_config, artifacts):
        del resolved_config, artifacts
        return {}

    def dependency_package_names(self, resolved_config) -> tuple[str, ...]:
        """Record the explicitly requested Qwen or Generator FA2 dependency."""
        if any(get_path(resolved_config, field) == "flash_attention_2" for field in (
                "model.unified.attention_backend", "model.ltx.attention_backend")):
            return ("flash-attn",)
        return ()

    def write_model_dependency_artifacts(self, resolved_config, output_dir):
        """Composite checkpoints own all model-construction state."""

        del resolved_config, output_dir
        return {}, [], []

    def serving_model_metadata(self, resolved_config):
        return {
            "variant": get_path(resolved_config, "model.variant"),
            "serving_status": "not_qualified",
            "policy_surface": "stateless_g1",
            "reasoner_execution": "once_per_action_request",
            "reasoner_state_scope": "request",
        }

    def serving_runtime_support(self, model_config):
        del model_config
        return ServingRuntimeSupport.none()

    def prepare_checkpoint_arguments(
        self,
        training_args,
        checkpoint_path,
        *,
        variant_explicit: bool,
    ) -> None:
        del variant_explicit
        training_args.unified_selected_checkpoint = checkpoint_path

    def prepare_runtime_settings(self, training_args):
        base = getattr(training_args, "unified_base_projection", None)
        if base:
            from .training.humaniom import BaseProjection

            return BaseProjection(Path(base))

        from humaniom.models.families.unified.training.assembly import (
            prepare_model_runtime_settings,
        )

        return prepare_model_runtime_settings(training_args)

    def build_training_model(
        self,
        training_args,
        *,
        runtime_settings,
        pretrained_path,
        variant_explicit,
        task_model_inputs,
        robot_condition,
    ) -> ModelTrainingBuild:
        del variant_explicit
        from .training.humaniom import BaseProjection

        if isinstance(runtime_settings, BaseProjection):
            model = self.build_humaniom_model(
                runtime_settings.checkpoint,
                task_model_inputs["recipe"], cpu=False,
            )
            if not isinstance(robot_condition, str):
                raise ValueError("Robot fine-tuning requires a verified identity")
            if model.config.generator_config["robot_identity"] != robot_condition:
                raise ValueError("Projected model identity differs from the training checkpoint")
            return ModelTrainingBuild(model=model, finalization_metadata={})
        from humaniom.models.families.unified.training.assembly import (
            build_training_model,
        )

        model, initialization = build_training_model(
            training_args,
            runtime_settings=runtime_settings,
            pretrained_path=pretrained_path,
            task_model_inputs=dict(task_model_inputs),
            robot_condition=robot_condition,
        )
        return ModelTrainingBuild(
            model=model,
            finalization_metadata={"initialization": initialization},
        )

    def finalize_training_model(
        self,
        model,
        training_args,
        *,
        runtime_settings,
        task_model_inputs,
        finalization_metadata,
    ) -> None:
        from .training.humaniom import BaseProjection

        if isinstance(runtime_settings, BaseProjection):
            runtime_settings.finalize(model, task_model_inputs, training_args)
            return
        from humaniom.models.families.unified.training.assembly import (
            finalize_model_for_training,
        )

        finalize_model_for_training(
            model,
            training_args,
            runtime_settings=runtime_settings,
            task_model_inputs=dict(task_model_inputs),
            initialization=dict(finalization_metadata["initialization"]),
        )

    def build_video_scheduler(self, training_args):
        from humaniom.models.families.ltx.training.assembly import (
            build_video_scheduler,
        )

        return build_video_scheduler(training_args)

    def load_model_for_inference(self, checkpoint_path, *, dtype):
        from humaniom.models.families.unified.modeling_unified import (
            UnifiedQwen35LTXMoEModel,
        )

        return UnifiedQwen35LTXMoEModel.from_pretrained(
            checkpoint_path,
            local_files_only=True,
            dtype=dtype,
        )

    def build_inference_schedulers(self, model):
        config = model.generator.config
        return (
            None,
            None,
            None,
            float(config.action_noise_multiplier),
            float(config.video_noise_multiplier),
            bool(config.share_video_action_timestep),
            bool(config.true_shared_base_sigma),
        )

    def startup_summary(self, config):
        generator_variant = get_path(config, "model.vla.variant", "moe_parallel")
        ltx_variant = get_path(config, "model.ltx.variant", "ltxv_2b")
        return {
            "spatial_forcing": get_path(config, "training.spatial_forcing", {"enabled": False}),
            "spatial_alignment_layers": get_path(config, "model.conditioning.spatial_alignment.layers", []),
            "family": self.family,
            "variant": get_path(config, "model.variant"),
            "profile": get_path(config, "task.execution.profile", "stateless_reasoner"),
            "reasoner": "qwen3_5_0_8b_frozen",
            "generator": f"{ltx_variant}_{_GENERATOR_VARIANTS[generator_variant]}",
            "generator_variant": generator_variant,
            "reasoner_state": "request_only_no_cache",
            "t5_text_conditioning": "inactive",
        }

    def bind_capabilities(self, model, *, variant: str):
        from humaniom.models.families.ltx.training.loss import (
            LTXVideoActionTrainingPort,
        )

        descriptor = self.descriptor(variant)
        port = LTXVideoActionTrainingPort(model.generator)
        return CapabilityRegistry(
            descriptor.capabilities,
            ports={
                "video_diffusion_training": port,
                "action_prediction": port,
                "joint_vlm_video_action": port,
                "spatial_alignment": port,
            },
        )


_PROVIDER = UnifiedModelProvider()


def get_provider() -> UnifiedModelProvider:
    return _PROVIDER


__all__ = ["UnifiedModelProvider", "get_provider"]
