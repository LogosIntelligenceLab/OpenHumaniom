"""Canonical assembly for stateless Qwen3.5 plus LTX Unified-RG."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch

from humaniom.models.families.ltx.training.assembly import (
    LTXModelRuntimeSettings,
    build_model_config as build_ltx_model_config,
    finalize_model_for_training as finalize_ltx_for_training,
    prepare_model_runtime_settings as prepare_ltx_runtime_settings,
)
from humaniom.models.families.unified.configuration_unified import (
    UnifiedConfig,
)
from humaniom.models.families.unified.modeling_unified import (
    UnifiedQwen35LTXMoEModel,
)
from humaniom.models.families.unified.processing_unified import (
    ACTION_TOKEN,
    PROCESSOR_SCHEMA,
    HumaniomProcessor,
    load_unified_processor,
)


@dataclass(frozen=True)
class UnifiedRuntimeSettings:
    """Checkpoint processor and shared video runtime settings."""

    ltx: LTXModelRuntimeSettings
    processor_bundle: HumaniomProcessor
    attention_backend: str
    reasoner_gated_delta_cuda_graph: bool = False
    reasoner_gated_delta_backend: str = "native"
    reasoner_gated_delta_package_root: str | None = None
    reasoner_single_patch_projection: bool = False
    reasoner_patch_projection_accumulation: str = "float32"


def prepare_model_runtime_settings(training_args: Any) -> UnifiedRuntimeSettings:
    """Load the processor from the checkpoint selected for training."""

    selected = getattr(training_args, "unified_selected_checkpoint", None)
    if not selected:
        raise ValueError("Humaniom requires a Unified checkpoint for fine-tuning")
    root = Path(selected)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "unified" or not config.get("reasoner_config"):
        raise ValueError(f"Expected a Unified checkpoint with an embedded Reasoner: {root}")

    patch_enabled = training_args.unified_reasoner_single_patch_projection
    if type(patch_enabled) is not bool:
        raise ValueError("unified_reasoner_single_patch_projection must be bool")
    patch_accumulation = getattr(training_args, "unified_reasoner_patch_projection_accumulation", "float32")
    if patch_accumulation not in ("float32", "native"):
        raise ValueError("unified_reasoner_patch_projection_accumulation must be float32 or native")
    if patch_accumulation == "native" and not patch_enabled:
        raise ValueError("native patch accumulation requires single patch projection")
    graph_enabled = getattr(training_args, "unified_reasoner_gated_delta_cuda_graph", False)
    if type(graph_enabled) is not bool:
        raise ValueError("unified_reasoner_gated_delta_cuda_graph must be bool")
    from humaniom.models.families.unified.components.reasoner_gated_delta import validate_gated_delta_backend
    delta_backend = getattr(training_args, "unified_reasoner_gated_delta_backend", "native")
    delta_package_root = getattr(training_args, "unified_reasoner_gated_delta_package_root", None)
    validate_gated_delta_backend(delta_backend, delta_package_root, cuda_graph=graph_enabled)
    ltx = prepare_ltx_runtime_settings(training_args)
    if getattr(training_args, "ltx_attention_backend", None) == "flash_attention_2":
        from humaniom.models.families.ltx.components.attention import require_flash_attention2
        require_flash_attention2()
    processor_bundle = load_unified_processor(root, local_files_only=True)
    min_pixels = getattr(training_args, "unified_reasoner_min_pixels", None)
    if min_pixels is not None:
        processor_bundle.set_image_min_pixels(min_pixels)
    return UnifiedRuntimeSettings(
        ltx=ltx,
        processor_bundle=processor_bundle,
        attention_backend=str(training_args.unified_attention_backend),
        reasoner_gated_delta_cuda_graph=graph_enabled,
        reasoner_gated_delta_backend=delta_backend,
        reasoner_gated_delta_package_root=delta_package_root,
        reasoner_single_patch_projection=patch_enabled,
        reasoner_patch_projection_accumulation=patch_accumulation,
    )


def build_training_model(
    training_args: Any,
    *,
    runtime_settings: UnifiedRuntimeSettings,
    pretrained_path: str | None,
    task_model_inputs: dict[str, Any],
    robot_condition: str | None,
):
    """Fine-tune a complete Unified checkpoint."""

    dtype = torch.bfloat16 if bool(training_args.bf16) else None
    if not pretrained_path:
        raise ValueError("Humaniom fine-tuning requires model.initialization.path")
    else:
        from humaniom.models.families.unified.checkpointing.full_warm_start import load_unified_model_only_warm_start

        source = UnifiedConfig.from_pretrained(pretrained_path, local_files_only=True)
        requested_rope = getattr(training_args, "ltx_rope_mode", None)
        target = build_ltx_model_config(
            training_args, rope_mode=source.generator_config["rope_mode"] if requested_rope is None else requested_rope,
            runtime_settings=runtime_settings.ltx,
            robot_condition=robot_condition,
            dataset_mlp_vocab=task_model_inputs["dataset_mlp_vocab"],
        ).model_config
        model, initialization = load_unified_model_only_warm_start(
            pretrained_path, target, dtype=dtype,
            reset_projections=bool(getattr(training_args, "reset_action_state_projections", False)),
            requested_rope=requested_rope, source=source,
        )
    model.reasoner.set_attn_implementation(runtime_settings.attention_backend)
    initialization["reasoner_attention_backend"] = runtime_settings.attention_backend
    if int(model.config.action_token_id) != int(
        runtime_settings.processor_bundle.action_token_id
    ):
        raise ValueError(
            "Unified checkpoint and processor disagree on "
            "<exec_action> token id"
        )
    model._unified_processor_bundle = runtime_settings.processor_bundle
    spatial = getattr(training_args, "spatial_forcing", {})
    spatial_config = None
    if spatial.get("enabled", False):
        from humaniom.models.components.omnivggt import teacher_target_dim
        spatial_config = {
            "layers": list(training_args.spatial_alignment_layers),
            "target_dim": teacher_target_dim(spatial["teacher"]["checkpoint"]),
            "format_version": 1,
        }
    previous = getattr(model.config, "spatial_alignment_config", None)
    if previous != spatial_config:
        model.configure_spatial_alignment(spatial_config)
        initialization["spatial_alignment"] = {"source": previous, "target": spatial_config}
    return model, initialization


def configure_reasoner(reasoner, *, backend, package_root, graph, single_patch, accumulation):
    """Install the configured optimizations on this frozen Reasoner only."""
    from humaniom.models.families.unified.components.reasoner_gated_delta import (
        install_gated_delta_backend, validate_gated_delta_backend,
    )

    validate_gated_delta_backend(backend, package_root, cuda_graph=graph)
    reasoner.requires_grad_(False)
    reasoner.eval()
    delta = install_gated_delta_backend(reasoner, backend=backend, package_root=package_root)
    settings = {} if backend == "native" else {"reasoner_gated_delta": delta}
    if single_patch:
        from humaniom.models.components.qwen_vl.patch_projection import single_patch_projection

        projection = reasoner.model.visual.patch_embed.proj
        projection.forward = single_patch_projection(projection, accumulation_dtype=accumulation)
        settings["reasoner_single_patch_projection"] = {
            "enabled": True, "accumulation_dtype": accumulation, "weights": "live_parameters",
        }
    if graph:
        from humaniom.models.families.unified.components.reasoner_gated_delta_cuda_graph import install_on_reasoner

        runtime = install_on_reasoner(reasoner, max_cache=1, require_exact=True)
        settings["reasoner_native_delta_cuda_graph"] = runtime.status()
    return settings


def finalize_model_for_training(
    model: UnifiedQwen35LTXMoEModel,
    training_args: Any,
    *,
    runtime_settings: UnifiedRuntimeSettings,
    task_model_inputs: dict[str, Any],
    initialization: dict[str, Any],
) -> None:
    """Apply LTX policy and reassert all frozen G1 ownership boundaries."""

    model.generator._allow_conditioned_dit_compile = bool(
        training_args.compile_transformer
        and getattr(training_args, "ltx_compile_dit_eager_numerics", False)
    )
    finalize_ltx_for_training(
        model.generator,
        training_args,
        effective_video_num_frames=(
            runtime_settings.ltx.effective_video_num_frames
        ),
        use_backbone_history_context=(
            runtime_settings.ltx.use_backbone_history_context
        ),
        dataset_mlp_vocab=task_model_inputs["dataset_mlp_vocab"],
    )
    optimizations = configure_reasoner(
        model.reasoner, backend=runtime_settings.reasoner_gated_delta_backend,
        package_root=runtime_settings.reasoner_gated_delta_package_root,
        graph=runtime_settings.reasoner_gated_delta_cuda_graph,
        single_patch=runtime_settings.reasoner_single_patch_projection,
        accumulation=runtime_settings.reasoner_patch_projection_accumulation,
    )
    model.generator.video_model.transformer.caption_projection.requires_grad_(
        False
    )
    for block in model.generator.video_model.transformer.transformer_blocks:
        block.attn2.requires_grad_(False)
    model.config.reasoner_config = model.reasoner.config.to_dict()
    model.config.generator_config = model.generator.config.to_dict()
    model.config.state_input_enabled = model.generator.config.state_input_enabled
    model.config.state_dim = model.generator.config.state_dim
    model.config.state_horizon = model.generator.config.state_horizon
    model.config.dataset_specific_mlp_enabled = model.generator.config.dataset_specific_mlp_enabled
    model.config.vla_model_variant = str(
        model.generator.config.vla_model_variant
    )
    model.config.freeze_vae = bool(model.generator.config.freeze_vae)
    model.config.dataset_mlp_vocab = list(
        model.generator.config.dataset_mlp_vocab
    )
    if model.generator.config.robot_embed_enabled:
        required = set(task_model_inputs.get("required_robot_identities", ()))
        if required and required != {model.generator.config.robot_identity}:
            raise ValueError("Unified generator identity does not match the training data")
    model.config.processor_manifest = _processor_manifest(
        runtime_settings.processor_bundle
    )
    model._unified_processor_bundle = runtime_settings.processor_bundle
    model._training_finalization_metadata = {
        "schema": "humaniom.unified.training_assembly.v1",
        "architecture": model.component_manifest(),
        "initialization": initialization,
        "parameter_ownership": {
            "reasoner": "frozen_no_grad",
            "generator": "trainable_except_vae_and_t5_text_conditioning",
            "bridges": "trainable",
            "reasoner_state_scope": "request",
        },
    }
    if optimizations:
        model._training_finalization_metadata["runtime_optimizations"] = optimizations


def _processor_manifest(bundle: HumaniomProcessor) -> dict[str, Any]:
    return {
        "schema": PROCESSOR_SCHEMA,
        "action_token": ACTION_TOKEN,
        "action_token_id": int(bundle.action_token_id),
        "tool_name": "generator",
        "tool_invocation_mode": bundle.tool_invocation_mode,
        "tokenizer_vocab_before": int(bundle.tokenizer_vocab_before),
        "semantic_source_token_ids": list(bundle.semantic_source_token_ids),
        "enable_thinking": False,
        "autoregressive_reasoning": False,
        "mtp_active": False,
    }


__all__ = [
    "UnifiedRuntimeSettings",
    "build_training_model",
    "finalize_model_for_training",
    "prepare_model_runtime_settings",
]
