"""Generator settings and local checkpoint loading for Unified and robot fallback."""

from __future__ import annotations

from humaniom.config.structured import ConfigError, get_path
from humaniom.models.families.ltx.configuration_ltx_video_action import (
    SUPPORTED_FUTURE_VIDEO_FRAMES,
    SUPPORTED_VIDEO_FPS,
)


class LTXModelProvider:
    """Project the generator portion of a Unified recipe into training arguments."""

    family = "ltx"

    def config_leaves(self) -> tuple[str, ...]:
        return (
            "model.ltx.variant",
            "model.ltx.model_root",
            "model.ltx.checkpoint",
            "model.ltx.load_pretrained",
            "model.ltx.transformer_layers",
            "model.ltx.latent_channels",
            "model.ltx.freeze_vae",
            "model.ltx.sample_posterior",
            "model.ltx.vae_dtype",
            "model.ltx.decode_timestep",
            "model.ltx.decode_noise_scale",
            "model.ltx.gradient_checkpointing",
            "model.ltx.gradient_checkpointing_skip_last_layers",
            "model.ltx.compile_vae_encode",
            "model.ltx.compile_dit",
            "model.ltx.rope.mode",
            "model.ltx.attention_backend",
            "model.ltx.state_conditioning_mode",
            "model.ltx.compile_dit_eager_numerics",
            "model.ltx.compile_joint_blocks",
            "model.ltx.vae_encoder_channels_last",
        )

    def validate_config(self, resolved_config, *, phase: str) -> None:
        del phase
        if get_path(resolved_config, "model.ltx.attention_backend") not in {None, "sdpa", "flash_attention_2"}:
            raise ConfigError("model.ltx.attention_backend must be null, sdpa or flash_attention_2")
        state_mode = get_path(resolved_config, "model.ltx.state_conditioning_mode")
        if state_mode not in {None, "text", "action", "action_prefix"}:
            raise ConfigError("model.ltx.state_conditioning_mode must be null, text, action or action_prefix")
        if state_mode == "action_prefix" and get_path(resolved_config, "model.variant") not in {
            "video_action_moe", "video_action_motion",
        }:
            raise ConfigError("action_prefix state conditioning requires the standard MoE or motion variant")
        rope_mode = get_path(resolved_config, "model.ltx.rope.mode")
        if rope_mode not in {None, "shared_axes_v1"}:
            raise ConfigError("model.ltx.rope.mode must be null or shared_axes_v1")
        if rope_mode == "shared_axes_v1":
            if get_path(resolved_config, "model.variant") not in {"video_action_moe", "video_action_motion"}:
                raise ConfigError("shared_axes_v1 RoPE requires the standard MoE or motion variant")
        eager_numerics = get_path(
            resolved_config, "model.ltx.compile_dit_eager_numerics", False
        )
        if type(eager_numerics) is not bool:
            raise ConfigError("model.ltx.compile_dit_eager_numerics must be a bool")
        for key in ("compile_joint_blocks", "vae_encoder_channels_last"):
            if type(get_path(resolved_config, f"model.ltx.{key}", False)) is not bool:
                raise ConfigError(f"model.ltx.{key} must be a bool")
        if get_path(resolved_config, "model.ltx.compile_joint_blocks", False) and (
            get_path(resolved_config, "model.variant") not in {"video_action_moe", "video_action_motion"}
            or get_path(resolved_config, "model.ltx.compile_dit", False)
        ):
            raise ConfigError("Joint block compilation requires LTX MoE/motion and compile_dit=false")
        if get_path(resolved_config, "model.ltx.vae_encoder_channels_last", False) and not get_path(
            resolved_config, "model.ltx.freeze_vae", True
        ):
            raise ConfigError("VAE encoder channels-last execution requires freeze_vae=true")
        model_variant = (
            str(get_path(resolved_config, "model.variant", "") or "").strip().lower()
        )
        vla_variant = (
            str(get_path(resolved_config, "model.vla.variant", "") or "")
            .strip()
            .lower()
        )
        skip_last = get_path(
            resolved_config, "model.ltx.gradient_checkpointing_skip_last_layers", 0
        )
        layers = int(get_path(resolved_config, "model.ltx.transformer_layers", 28))
        if (
            isinstance(skip_last, bool)
            or not isinstance(skip_last, int)
            or not 0 <= skip_last <= layers
        ):
            raise ConfigError(
                "model.ltx.gradient_checkpointing_skip_last_layers must be an "
                "integer from zero through transformer_layers"
            )
        if skip_last and (
            model_variant not in {"video_action_moe", "video_action_motion"}
            or not bool(
                get_path(resolved_config, "model.ltx.gradient_checkpointing", False)
            )
        ):
            raise ConfigError(
                "Skipping tail recomputation requires LTX MoE/motion gradient checkpointing"
            )
        expected_vla_variants = {
            "video_action_motion": "motion_parallel",
            "video_action_moe": "moe_parallel",
        }
        disable_motion = get_path(resolved_config, "model.vla.disable_motion_expert", False)
        if type(disable_motion) is not bool or (disable_motion and vla_variant != "motion_parallel"):
            raise ConfigError("model.vla.disable_motion_expert must be bool and requires motion_parallel when enabled")
        if model_variant not in expected_vla_variants:
            raise ConfigError(f"Unsupported Unified generator variant {model_variant!r}")
        expected_vla_variant = expected_vla_variants[model_variant]
        if vla_variant != expected_vla_variant:
            raise ConfigError(
                f"model.variant={model_variant} requires "
                f"model.vla.variant={expected_vla_variant}, got "
                f"{vla_variant or '<missing>'}"
            )
        warm_start = bool(
            get_path(
                resolved_config,
                "model.initialization.enabled",
                False,
            )
        )
        if (
            not get_path(resolved_config, "model.ltx.checkpoint")
            and bool(
                get_path(
                    resolved_config,
                    "model.ltx.load_pretrained",
                    True,
                )
            )
            and not warm_start
        ):
            raise ConfigError(
                "model.ltx.checkpoint is required when "
                "model.ltx.load_pretrained=true for a fresh run"
            )
        forbidden = (
            "model.initialization.action",
            "model.action_warm_start",
            "model.action_donor",
        )
        configured = [
            path for path in forbidden if get_path(resolved_config, path) is not None
        ]
        if configured:
            raise ConfigError(
                "LTX does not support action-only or cross-family donors; remove "
                + ", ".join(configured)
            )
        if float(get_path(resolved_config, "data.video.fps", 0) or 0) not in SUPPORTED_VIDEO_FPS:
            raise ConfigError("LTX video fps must be 5 or 10")
        future_video_frames = int(
            get_path(
                resolved_config,
                "data.video.future_frames",
                0,
            )
            or 0
        )
        if future_video_frames not in SUPPORTED_FUTURE_VIDEO_FRAMES:
            raise ConfigError(
                "LTX future video frames must be one of "
                f"{sorted(SUPPORTED_FUTURE_VIDEO_FRAMES)}, got "
                f"{future_video_frames}"
            )
        if int(
            get_path(
                resolved_config,
                "model.action_head.num_layers",
                0,
            )
            or 0
        ) != int(
            get_path(
                resolved_config,
                "model.ltx.transformer_layers",
                28,
            )
            or 28
        ):
            raise ConfigError(
                "LTX action_head.num_layers must equal transformer_layers"
            )

    def project_training_arguments(self, resolved_config):
        return {
            "ltx_variant": get_path(
                resolved_config,
                "model.ltx.variant",
                "ltxv_2b",
            ),
            "ltx_model_root": get_path(
                resolved_config,
                "model.ltx.model_root",
            ),
            "ltx_checkpoint": get_path(
                resolved_config,
                "model.ltx.checkpoint",
            ),
            "ltx_load_pretrained": bool(
                get_path(
                    resolved_config,
                    "model.ltx.load_pretrained",
                    True,
                )
            ),
            "ltx_transformer_num_layers": int(
                get_path(
                    resolved_config,
                    "model.ltx.transformer_layers",
                    28,
                )
            ),
            "ltx_latent_channels": int(
                get_path(
                    resolved_config,
                    "model.ltx.latent_channels",
                    128,
                )
            ),
            "ltx_vae_decode_timestep": float(
                get_path(
                    resolved_config,
                    "model.ltx.decode_timestep",
                    0.05,
                )
            ),
            "ltx_vae_decode_noise_scale": float(
                get_path(
                    resolved_config,
                    "model.ltx.decode_noise_scale",
                    0.025,
                )
            ),
            "freeze_vae": bool(get_path(resolved_config, "model.ltx.freeze_vae", True)),
            "sample_posterior": bool(
                get_path(
                    resolved_config,
                    "model.ltx.sample_posterior",
                    True,
                )
            ),
            "transformer_gradient_checkpointing": bool(
                get_path(
                    resolved_config,
                    "model.ltx.gradient_checkpointing",
                    False,
                )
            ),
            "ltx_gradient_checkpointing_skip_last_layers": get_path(
                resolved_config, "model.ltx.gradient_checkpointing_skip_last_layers", 0
            ),
            "compile_vae_encode": bool(
                get_path(
                    resolved_config,
                    "model.ltx.compile_vae_encode",
                    True,
                )
            ),
            "ltx_compile_dit_eager_numerics": bool(
                get_path(
                    resolved_config,
                    "model.ltx.compile_dit_eager_numerics",
                    False,
                )
            ),
            "ltx_compile_joint_blocks": get_path(
                resolved_config, "model.ltx.compile_joint_blocks", False
            ),
            "ltx_vae_encoder_channels_last": get_path(
                resolved_config, "model.ltx.vae_encoder_channels_last", False
            ),
            "compile_transformer": bool(
                get_path(
                    resolved_config,
                    "model.ltx.compile_dit",
                    True,
                )
            ),
            "ltx_rope_mode": get_path(resolved_config, "model.ltx.rope.mode"),
            "ltx_attention_backend": get_path(resolved_config, "model.ltx.attention_backend"),
            "ltx_state_conditioning_mode": get_path(resolved_config, "model.ltx.state_conditioning_mode"),
            "vae_cast_dtype": get_path(
                resolved_config,
                "model.ltx.vae_dtype",
                "bf16",
            ),
            "save_safetensors": False,
        }

    def load_model_for_inference(self, checkpoint_path, *, dtype):
        from humaniom.models.families.ltx.factory_ltx_video_action import (
            get_ltx_video_action_model_class,
            read_ltx_video_action_variant_from_checkpoint,
        )

        model_cls = get_ltx_video_action_model_class(
            read_ltx_video_action_variant_from_checkpoint(checkpoint_path)
        )
        return model_cls.from_pretrained(
            checkpoint_path,
            local_files_only=True,
            dtype=dtype,
        )


def get_provider() -> LTXModelProvider:
    return LTXModelProvider()
