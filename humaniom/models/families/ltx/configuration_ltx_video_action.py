"""Hugging Face configuration for LTX video-action structural variants."""

from __future__ import annotations

import math

from transformers import PretrainedConfig

from humaniom.models.capabilities.video_action import require_rope_settings, validate_checkpoint_fields

SUPPORTED_FUTURE_VIDEO_FRAMES = frozenset({10, 16})
SUPPORTED_VIDEO_FPS = frozenset({5, 10})


class LTXVideoActionConfig(PretrainedConfig):
    """Self-describing structure and inference policy for LTX video-action.

    Trainer policy remains in structured training configuration. Only fields
    required to rebuild the model or run model-level generation are persisted
    here.
    """

    model_type = "ltx_video_action"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        if config_dict.get("state_input_enabled") and "state_conditioning_mode" not in config_dict:
            raise ValueError("Missing generator state_conditioning_mode")
        validate_checkpoint_fields(config_dict, generator=True)
        require_rope_settings(config_dict)
        return super().from_dict(config_dict, **kwargs)

    def __init__(
        self,
        *,
        vla_model_variant: str = "moe_parallel",
        motion_action_layout: str | None = None,
        ltx_variant: str = "ltxv_2b",
        latent_channels: int = 128,
        transformer_in_channels: int | None = None,
        transformer_out_channels: int = 128,
        transformer_num_layers: int = 28,
        transformer_num_attention_heads: int = 32,
        transformer_attention_head_dim: int = 64,
        transformer_cross_attention_dim: int = 2048,
        transformer_caption_channels: int = 4096,
        transformer_patch_size: int = 1,
        transformer_patch_size_t: int = 1,
        transformer_gradient_checkpointing: bool = False,
        compile_vae_encode: bool = True,
        compile_dit: bool = True,
        video_num_frames: int = 11,
        future_video_num_frames: int = 10,
        video_fps: int = 10,
        rope_mode: str = "shared_axes_v1",
        attention_backend: str = "sdpa",
        rope_action_fps: float = 30.0,
        video_height: int = 256,
        video_width: int = 320,
        use_view_embedding: bool = True,
        concat_view_embedding: bool = True,
        view_embedding_dim: int = 16,
        max_view_embeddings: int = 256,
        use_cross_view_attention: bool = True,
        batched_grouped_cross_view_attention: bool = True,
        cross_view_attention_layers: list[int] | None = None,
        action_dim: int = 162,
        future_action_steps: int = 30,
        action_hidden_size: int = 1024,
        action_num_heads: int = 16,
        action_num_layers: int = 28,
        action_mlp_ratio: float = 1.0,
        mot_detach_video_kv: bool = False,
        disable_motion_expert: bool = False,
        action_pos_emb_max_t: int = 80,
        dataset_specific_mlp_enabled: bool = False,
        dataset_mlp_vocab: list[str] | None = None,
        state_input_enabled: bool = False,
        state_conditioning_mode: str | None = None,
        state_dim: int = 128,
        state_horizon: int = 1,
        robot_embed_enabled: bool = False,
        robot_identity: str | None = None,
        sample_posterior: bool = True,
        freeze_vae: bool = True,
        vae_scaling_factor_spatial: int = 32,
        vae_scaling_factor_temporal: int = 8,
        vae_decode_timestep: float = 0.05,
        vae_decode_noise_scale: float = 0.025,
        scheduler_num_train_timesteps: int = 1000,
        scheduler_base_image_seq_len: int = 1024,
        scheduler_base_shift: float = 0.95,
        scheduler_max_image_seq_len: int = 4096,
        scheduler_max_shift: float = 2.05,
        scheduler_shift_terminal: float = 0.1,
        scheduler_use_dynamic_shifting: bool = True,
        action_snr_shift: float = 5.0,
        action_noise_multiplier: float = 1.0,
        video_noise_multiplier: float = 1.0,
        share_video_action_timestep: bool = False,
        true_shared_base_sigma: bool = False,
        inference_num_steps: int = 5,
        action_initialization: str = "from_scratch",
        action_initializer_version: str = "ltx_action_v1",
        action_initialization_seed: int = 0,
        base_asset_filename: str = "ltxv-2b-0.9.6-dev-04-25.safetensors",
        base_asset_size: int = 6_340_743_924,
        **kwargs,
    ) -> None:
        normalized_vla_variant = str(vla_model_variant).strip().lower()
        if normalized_vla_variant not in {"moe_parallel", "motion_parallel"}:
            raise ValueError("LTX vla_model_variant must be moe_parallel or motion_parallel")
        if type(disable_motion_expert) is not bool or (
            disable_motion_expert and normalized_vla_variant != "motion_parallel"
        ):
            raise ValueError("disable_motion_expert must be bool and requires motion_parallel when enabled")
        if bool(mot_detach_video_kv) and normalized_vla_variant != "motion_parallel":
            raise ValueError("mot_detach_video_kv requires vla_model_variant=motion_parallel")
        if float(video_fps) not in SUPPORTED_VIDEO_FPS:
            raise ValueError("LTX video-action requires video_fps in {5,10}")
        if attention_backend not in {"sdpa", "flash_attention_2"}:
            raise ValueError("attention_backend must be sdpa or flash_attention_2")
        if rope_mode != "shared_axes_v1":
            raise ValueError("rope_mode must be shared_axes_v1")
        if not math.isfinite(float(rope_action_fps)) or float(rope_action_fps) <= 0:
            raise ValueError("rope_action_fps must be finite and positive")
        normalized_state_mode = (
            "action_prefix"
            if normalized_vla_variant == "moe_parallel"
            else "text"
        ) if state_conditioning_mode is None else str(state_conditioning_mode)
        if normalized_state_mode not in {"text", "action", "action_prefix"}:
            raise ValueError("state_conditioning_mode must be text, action or action_prefix")
        if state_input_enabled:
            if int(state_dim) <= 0 or int(state_horizon) != 1:
                raise ValueError("LTX state input requires positive state_dim and state_horizon=1")
        if int(future_video_num_frames) not in SUPPORTED_FUTURE_VIDEO_FRAMES:
            raise ValueError(
                "LTX video-action future_video_num_frames must be one of "
                f"{sorted(SUPPORTED_FUTURE_VIDEO_FRAMES)}, got "
                f"{future_video_num_frames}"
            )
        if int(action_num_layers) != int(transformer_num_layers):
            raise ValueError(
                "action_num_layers must equal transformer_num_layers for LTX "
                "video-action"
            )
        normalized_action_initialization = str(action_initialization)
        if normalized_action_initialization not in {
            "from_scratch",
            "from_ltx_video_action_checkpoint",
        }:
            raise ValueError(
                "LTX video-action action_initialization must be from_scratch or "
                "from_ltx_video_action_checkpoint"
            )
        validate_checkpoint_fields(kwargs, generator=True)
        super().__init__(**kwargs)
        self.vla_model_variant = normalized_vla_variant
        self.motion_action_layout = motion_action_layout
        if motion_action_layout is not None:
            from humaniom.models.families.ltx.action.motion_layout import motion_partition

            if normalized_vla_variant != "motion_parallel":
                raise ValueError("motion_action_layout requires motion_parallel")
            _, motion = motion_partition(int(action_dim), motion_action_layout)
            if not motion and not disable_motion_expert:
                raise ValueError(f"{motion_action_layout} requires disable_motion_expert=True")
        self.ltx_variant = str(ltx_variant)
        self.latent_channels = int(latent_channels)
        video_input_channels = int(latent_channels)
        if bool(use_view_embedding) and bool(concat_view_embedding):
            video_input_channels += int(view_embedding_dim)
        self.transformer_in_channels = int(
            transformer_in_channels
            if transformer_in_channels is not None
            else video_input_channels
        )
        self.transformer_out_channels = int(transformer_out_channels)
        self.transformer_num_layers = int(transformer_num_layers)
        self.transformer_num_attention_heads = int(transformer_num_attention_heads)
        self.transformer_attention_head_dim = int(transformer_attention_head_dim)
        self.transformer_cross_attention_dim = int(transformer_cross_attention_dim)
        self.transformer_caption_channels = int(transformer_caption_channels)
        self.transformer_patch_size = int(transformer_patch_size)
        self.transformer_patch_size_t = int(transformer_patch_size_t)
        self.transformer_gradient_checkpointing = bool(
            transformer_gradient_checkpointing
        )
        self.compile_vae_encode = bool(compile_vae_encode)
        self.compile_dit = bool(compile_dit)
        self.video_num_frames = int(video_num_frames)
        self.future_video_num_frames = int(future_video_num_frames)
        self.video_fps = int(video_fps)
        self.rope_mode = str(rope_mode)
        self.attention_backend = str(attention_backend)
        self.rope_action_fps = float(rope_action_fps)
        self.video_height = int(video_height)
        self.video_width = int(video_width)
        self.use_view_embedding = bool(use_view_embedding)
        self.concat_view_embedding = bool(concat_view_embedding)
        self.view_embedding_dim = int(view_embedding_dim)
        self.max_view_embeddings = int(max_view_embeddings)
        self.use_cross_view_attention = bool(use_cross_view_attention)
        self.batched_grouped_cross_view_attention = bool(
            batched_grouped_cross_view_attention
        )
        default_cross_view_layers = [
            0,
            2,
            4,
            7,
            8,
            10,
            12,
            15,
            17,
            19,
            20,
            23,
            25,
            27,
        ]
        self.cross_view_attention_layers = list(
            cross_view_attention_layers
            if cross_view_attention_layers is not None
            else [
                index
                for index in default_cross_view_layers
                if index < self.transformer_num_layers
            ]
        )
        self.action_dim = int(action_dim)
        self.future_action_steps = int(future_action_steps)
        self.action_hidden_size = int(action_hidden_size)
        self.action_num_heads = int(action_num_heads)
        self.action_num_layers = int(action_num_layers)
        self.action_mlp_ratio = float(action_mlp_ratio)
        self.mot_detach_video_kv = bool(mot_detach_video_kv)
        self.disable_motion_expert = disable_motion_expert
        self.action_pos_emb_max_t = int(action_pos_emb_max_t)
        self.dataset_specific_mlp_enabled = bool(dataset_specific_mlp_enabled)
        self.dataset_mlp_vocab = list(dataset_mlp_vocab or [])
        if self.dataset_specific_mlp_enabled and not self.dataset_mlp_vocab:
            raise ValueError("dataset_specific_mlp_enabled requires dataset_mlp_vocab")
        self.state_input_enabled = bool(state_input_enabled)
        self.state_conditioning_mode = normalized_state_mode
        self.state_dim = int(state_dim)
        self.state_horizon = int(state_horizon)
        self.robot_embed_enabled = bool(robot_embed_enabled)
        self.robot_identity = robot_identity
        if self.robot_embed_enabled:
            if not isinstance(robot_identity, str) or not robot_identity.strip() or robot_identity != robot_identity.strip():
                raise ValueError("Robot conditioning requires a single robot identity")
        elif robot_identity is not None:
            raise ValueError("Robot identity requires enabled robot conditioning")
        self.sample_posterior = bool(sample_posterior)
        self.freeze_vae = bool(freeze_vae)
        self.vae_scaling_factor_spatial = int(vae_scaling_factor_spatial)
        self.vae_scaling_factor_temporal = int(vae_scaling_factor_temporal)
        self.vae_decode_timestep = float(vae_decode_timestep)
        self.vae_decode_noise_scale = float(vae_decode_noise_scale)
        self.scheduler_num_train_timesteps = int(scheduler_num_train_timesteps)
        self.scheduler_base_image_seq_len = int(scheduler_base_image_seq_len)
        self.scheduler_base_shift = float(scheduler_base_shift)
        self.scheduler_max_image_seq_len = int(scheduler_max_image_seq_len)
        self.scheduler_max_shift = float(scheduler_max_shift)
        self.scheduler_shift_terminal = float(scheduler_shift_terminal)
        self.scheduler_use_dynamic_shifting = bool(scheduler_use_dynamic_shifting)
        self.action_snr_shift = float(action_snr_shift)
        self.action_noise_multiplier = float(action_noise_multiplier)
        self.video_noise_multiplier = float(video_noise_multiplier)
        self.share_video_action_timestep = bool(share_video_action_timestep)
        self.true_shared_base_sigma = bool(true_shared_base_sigma)
        self.inference_num_steps = int(inference_num_steps)
        self.action_initialization = normalized_action_initialization
        self.action_initializer_version = str(action_initializer_version)
        self.action_initialization_seed = int(action_initialization_seed)
        self.base_asset_filename = str(base_asset_filename)
        self.base_asset_size = int(base_asset_size)

    @property
    def num_projection_rows(self) -> int:
        return len(self.dataset_mlp_vocab)
