"""LTX adapter for the canonical video-action training application."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from humaniom.models.capabilities.video_action import (
    canonicalize_video_action_semantics,
)
from humaniom.models.families.ltx.configuration_ltx_video_action import (
    SUPPORTED_FUTURE_VIDEO_FRAMES,
    SUPPORTED_VIDEO_FPS,
)
from humaniom.runtime.logging import _emit_startup_message


@dataclass(frozen=True)
class LTXModelRuntimeSettings:
    """Derived temporal settings shared by data and LTX model assembly."""

    effective_video_num_frames: int
    use_backbone_history_context: bool


@dataclass(frozen=True)
class LTXModelConfigAssembly:
    """LTX model config and compatibility value expected by the runner."""

    model_config: Any


def _effective_video_num_frames(training_args: Any) -> tuple[int, bool]:
    """Return the LTX denoising-frame count and history-context flag."""

    conditioning_frames = int(
        getattr(training_args, "conditioning_video_num_frames", 1) or 1
    )
    return (
        int(training_args.future_video_num_frames) + conditioning_frames,
        True,
    )


def _parse_cross_view_attention_layers(value: Any) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [
            int(part.strip())
            for part in value.split(",")
            if part.strip()
        ] or None
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    return [int(value)]


def prepare_model_runtime_settings(
    training_args: Any,
) -> LTXModelRuntimeSettings:
    """Canonicalize shared temporal semantics and enforce LTX invariants."""

    semantics = canonicalize_video_action_semantics(training_args)
    training_args.current_video_num_frames = int(
        semantics["current_video_num_frames"]
    )
    training_args.sparse_history_video_num_frames = int(
        semantics["sparse_history_video_num_frames"]
    )
    training_args.conditioning_video_num_frames = int(
        semantics["conditioning_video_num_frames"]
    )
    if float(training_args.video_fps) not in SUPPORTED_VIDEO_FPS:
        raise ValueError("LTX video-action training requires video_fps in {5,10}")
    if (
        int(training_args.future_video_num_frames)
        not in SUPPORTED_FUTURE_VIDEO_FRAMES
    ):
        raise ValueError(
            "LTX video-action training future video frames must be one of "
            f"{sorted(SUPPORTED_FUTURE_VIDEO_FRAMES)}, got "
            f"{training_args.future_video_num_frames}"
        )
    if int(training_args.current_video_num_frames) != 1:
        raise ValueError(
            "LTX video-action training requires one current video frame"
        )
    if not bool(training_args.conditioning_on_first_frame):
        raise ValueError(
            "LTX video-action training requires first-frame conditioning"
        )
    if str(training_args.conditioning_strategy) != "frame_replace":
        raise ValueError(
            "LTX video-action training requires "
            "conditioning_strategy=frame_replace"
        )
    if int(training_args.conditioning_video_num_frames) != 1:
        raise ValueError(
            "LTX video-action training requires one raw conditioning frame"
        )
    if int(training_args.action_num_layers) != int(
        training_args.ltx_transformer_num_layers
    ):
        raise ValueError(
            "LTX action_num_layers must equal transformer_num_layers"
        )
    effective_frames, use_history = _effective_video_num_frames(training_args)
    _emit_startup_message(
        "LTX temporal contract: raw_frames=%d future_frames=%d fps=%d"
        % (
            int(effective_frames),
            int(training_args.future_video_num_frames),
            int(training_args.video_fps),
        )
    )
    return LTXModelRuntimeSettings(
        effective_video_num_frames=int(effective_frames),
        use_backbone_history_context=bool(use_history),
    )


def build_model_config(
    training_args: Any,
    *,
    runtime_settings: LTXModelRuntimeSettings,
    rope_mode: str,
    robot_condition: str | None,
    dataset_mlp_vocab: list[str],
) -> LTXModelConfigAssembly:
    """Build a self-describing LTX configuration from projected arguments."""

    from humaniom.models.families.ltx.configuration_ltx_video_action import (
        LTXVideoActionConfig,
    )

    config = LTXVideoActionConfig(
        attention_backend=getattr(training_args, "ltx_attention_backend", None) or "sdpa",
        vla_model_variant=str(training_args.vla_model_variant),
        motion_action_layout=getattr(training_args, "motion_action_layout", None),
        ltx_variant=str(training_args.ltx_variant),
        latent_channels=int(training_args.ltx_latent_channels),
        transformer_num_layers=int(
            training_args.ltx_transformer_num_layers
        ),
        transformer_gradient_checkpointing=bool(
            training_args.transformer_gradient_checkpointing
        ),
        compile_vae_encode=bool(training_args.compile_vae_encode),
        compile_dit=bool(training_args.compile_transformer),
        video_num_frames=int(runtime_settings.effective_video_num_frames),
        future_video_num_frames=int(training_args.future_video_num_frames),
        video_fps=int(training_args.video_fps),
        rope_mode=rope_mode,
        rope_action_fps=float(training_args.target_action_fps),
        video_height=int(training_args.video_height),
        video_width=int(training_args.video_width),
        use_view_embedding=bool(training_args.use_view_embedding),
        concat_view_embedding=bool(training_args.concat_view_embedding),
        view_embedding_dim=int(training_args.view_embedding_dim),
        max_view_embeddings=int(training_args.max_view_embeddings),
        use_cross_view_attention=bool(
            training_args.use_cross_view_attention
        ),
        batched_grouped_cross_view_attention=bool(
            training_args.batched_grouped_cross_view_attention
        ),
        cross_view_attention_layers=_parse_cross_view_attention_layers(
            getattr(training_args, "cross_view_attention_layers", None)
        ),
        action_dim=int(training_args.max_action_dim),
        future_action_steps=int(training_args.future_action_steps),
        action_hidden_size=int(training_args.action_hidden_size),
        action_num_heads=int(training_args.action_num_heads),
        action_num_layers=int(training_args.action_num_layers),
        action_mlp_ratio=float(training_args.action_mlp_ratio),
        mot_detach_video_kv=bool(training_args.mot_detach_video_kv),
        disable_motion_expert=bool(getattr(training_args, "disable_motion_expert", False)),
        action_pos_emb_max_t=int(training_args.action_pos_emb_max_t),
        dataset_specific_mlp_enabled=bool(
            training_args.dataset_specific_mlp_enabled
        ),
        dataset_mlp_vocab=list(dataset_mlp_vocab),
        state_input_enabled=bool(training_args.state_input_enabled),
        state_conditioning_mode=training_args.ltx_state_conditioning_mode,
        state_dim=int(training_args.max_state_dim),
        state_horizon=int(training_args.state_horizon),
        robot_embed_enabled=robot_condition is not None,
        robot_identity=robot_condition,
        sample_posterior=bool(training_args.sample_posterior),
        freeze_vae=bool(training_args.freeze_vae),
        vae_decode_timestep=float(training_args.ltx_vae_decode_timestep),
        vae_decode_noise_scale=float(
            training_args.ltx_vae_decode_noise_scale
        ),
        inference_num_steps=int(
            getattr(training_args, "eval_video_denoised_steps", 5) or 5
        ),
    )
    return LTXModelConfigAssembly(model_config=config)


def _parameter_summary(model: torch.nn.Module) -> dict[str, int]:
    owners = {
        "video_transformer": 0,
        "vae": 0,
        "view_and_cross_view": 0,
        "action": 0,
        "other": 0,
    }
    for name, parameter in model.named_parameters():
        count = int(parameter.numel())
        if name.startswith("video_model.transformer."):
            owners["video_transformer"] += count
        elif name.startswith("video_model.vae."):
            owners["vae"] += count
        elif name.startswith(
            (
                "video_model.view_embedding.",
                "video_model.cross_view_blocks.",
            )
        ):
            owners["view_and_cross_view"] += count
        elif name.startswith(
            ("action_", "action_blocks.", "robot_embedding.")
        ):
            owners["action"] += count
        else:
            owners["other"] += count
    owners["total"] = sum(owners.values())
    owners["trainable"] = sum(
        int(parameter.numel())
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return owners


def _format_parameter_count(count: int) -> str:
    """Format a parameter count with a compact decimal M/B suffix."""

    count = int(count)
    if abs(count) >= 1_000_000_000:
        return f"{count / 1_000_000_000:.2f}B"
    return f"{count / 1_000_000:.2f}M"


def finalize_model_for_training(
    model: torch.nn.Module,
    training_args: Any,
    *,
    effective_video_num_frames: int,
    use_backbone_history_context: bool,
    dataset_mlp_vocab: list[str],
) -> None:
    """Apply LTX freeze policy and persist resolved initialization facts."""

    del use_backbone_history_context
    from humaniom.models.families.ltx.checkpointing.position import resolve_rope_settings

    resolve_rope_settings(
        vars(model.config), None,
        action_fps=training_args.target_action_fps,
        video_fps=training_args.video_fps,
    )
    model.config.video_num_frames = int(effective_video_num_frames)
    model.config.future_video_num_frames = int(
        training_args.future_video_num_frames
    )
    model.config.video_fps = int(training_args.video_fps)
    model.config.dataset_mlp_vocab = list(dataset_mlp_vocab)
    model.config.transformer_gradient_checkpointing = bool(
        training_args.transformer_gradient_checkpointing
    )
    model.config.compile_vae_encode = bool(
        training_args.compile_vae_encode
    )
    model.config.compile_dit = bool(training_args.compile_transformer)
    model.video_model.transformer.gradient_checkpointing = bool(
        training_args.transformer_gradient_checkpointing
    )
    skip_last = getattr(
        training_args, "ltx_gradient_checkpointing_skip_last_layers", 0
    )
    if (
        isinstance(skip_last, bool)
        or not isinstance(skip_last, int)
        or not 0 <= skip_last <= len(model.video_model.transformer.transformer_blocks)
    ):
        raise ValueError("Invalid LTX gradient checkpointing tail layer count")
    model._gradient_checkpointing_skip_last_layers = skip_last
    model.config.freeze_vae = bool(training_args.freeze_vae)
    model.video_model.vae.requires_grad_(not bool(training_args.freeze_vae))
    if bool(training_args.freeze_vae):
        model.video_model.vae.eval()
    channels_last = bool(getattr(training_args, "ltx_vae_encoder_channels_last", False))
    if channels_last:
        if not bool(training_args.freeze_vae):
            raise ValueError("VAE encoder channels-last execution requires a frozen VAE")
        # Set strides before the first encode traces the compiled callable.
        torch.nn.utils.convert_conv3d_weight_memory_format(
            model.video_model.vae.encoder, torch.channels_last_3d
        )
    if bool(training_args.compile_vae_encode):
        model.video_model._maybe_compile_vae_encode()
    model._compile_dit_eager_numerics = bool(
        getattr(training_args, "ltx_compile_dit_eager_numerics", False)
    )
    if bool(training_args.compile_transformer):
        model._maybe_compile_dit()
    regional_compile = bool(getattr(training_args, "ltx_compile_joint_blocks", False))
    if regional_compile:
        model._maybe_compile_joint_blocks(True)
    model.config.inference_num_steps = int(
        getattr(training_args, "eval_video_denoised_steps", 5) or 5
    )
    summary = _parameter_summary(model)
    model._ltx_parameter_summary = summary
    _emit_startup_message(
        "LTX parameters: total=%s trainable=%s transformer=%s vae=%s "
        "view_and_cross_view=%s action=%s"
        % (
            _format_parameter_count(summary["total"]),
            _format_parameter_count(summary["trainable"]),
            _format_parameter_count(summary["video_transformer"]),
            _format_parameter_count(summary["vae"]),
            _format_parameter_count(summary["view_and_cross_view"]),
            _format_parameter_count(summary["action"]),
        )
    )
    output_dir = Path(str(training_args.output_dir))
    if bool(getattr(training_args, "should_save", False)):
        artifacts = output_dir / "artifacts" / "model" / "ltx"
        artifacts.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "humaniom.ltx_model_assembly.v1",
            "parameter_summary": summary,
            "action_initialization": model.action_initialization_manifest(),
            "base_load": getattr(model, "_ltx_base_load_report", None),
            "execution": {
                "compile_dit_eager_numerics": model._compile_dit_eager_numerics,
                "compile_joint_blocks": regional_compile,
                "vae_encoder_channels_last": channels_last,
            },
        }
        (artifacts / "assembly_report.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def build_video_scheduler(training_args: Any):
    """Build the LTX flow scheduler used by the video-action objective."""

    from humaniom.models.components.diffusion.scheduler import FlowMatchScheduler

    del training_args
    return FlowMatchScheduler(
        num_train_timesteps=1000,
        sigma_min=0.0,
        sigma_max=1.0,
        use_dynamic_shifting=True,
        base_image_seq_len=1024,
        base_shift=0.95,
        max_image_seq_len=4096,
        max_shift=2.05,
        shift_terminal=0.1,
        inference_sigma_endpoint="inverse_num_steps",
    )


__all__ = [
    "build_model_config",
    "build_video_scheduler",
    "finalize_model_for_training",
    "prepare_model_runtime_settings",
]
