from __future__ import annotations

import math
from typing import Any

from humaniom.contracts.video_action import (
    canonicalize_video_frame_semantics,
    conditioning_video_num_frames,
    read_contract_value as _read_value,
)


def sparse_history_fps(source: Any) -> float:
    value = _read_value(source, "sparse_history_fps", 1.0)
    return float(value or 0.0)


def sparse_history_simulate_short_history_prob(source: Any) -> float:
    value = _read_value(source, "sparse_history_simulate_short_history_prob", 0.0)
    return float(value or 0.0)


def uses_sparse_history_context(source: Any) -> bool:
    # MoE-style variants always feed `sparse_history + current` into the video
    # backbone. When sparse history is disabled, this prefix still contains the
    # single current frame.
    return int(conditioning_video_num_frames(source)) > 0


def canonicalize_video_action_semantics(source: Any) -> dict[str, int]:
    return canonicalize_video_frame_semantics(source)


def validate_observation_fields(observation, allowed) -> None:
    """Reject inputs that the selected policy would otherwise silently ignore."""
    unknown = set(observation).difference(allowed)
    if unknown:
        raise ValueError(f"Unsupported observation fields: {sorted(map(str, unknown))}")


# Only settings used to reconstruct a model or passed by Transformers may be serialized.
_HF_FIELDS = frozenset("""
    model_type transformers_version architectures auto_map dtype torch_dtype return_dict use_cache
    output_attentions output_hidden_states chunk_size_feed_forward is_encoder_decoder id2label
    label2id problem_type _name_or_path name_or_path _commit_hash attn_implementation
    _attn_implementation _attn_implementation_internal quantization_config
""".split())
_POLICY_FIELDS = frozenset("""
    robot_identity robot_embed_enabled
    dataset_specific_mlp_enabled dataset_mlp_vocab
""".split())
_UNIFIED_FIELDS = frozenset("""
    action_token_id architecture_mode autoregressive_reasoning bridge_initialization capture_point
    enable_thinking execution_profile freeze_vae generator_config geometry_bridge_layer geometry_loss_weight
    geometry_mode layer_map_policy prefix_position_mode processor_manifest reasoner_config reasoner_layer_map
    reasoner_state_scope reasoner_use_cache spatial_alignment_config state_dim state_horizon state_input_enabled
    t5_text_conditioning_enabled unified_variant vla_model_variant rtc_training humaniom_inference_profile
    checkpoint_local_processor share_video_action_timestep
    conditioning_strategy conditioning_on_first_frame inference_num_steps
""".split())
_GENERATOR_FIELDS = frozenset("""
    action_dim action_hidden_size action_initialization action_initialization_seed action_initializer_version
    action_mlp_ratio action_noise_multiplier action_num_heads action_num_layers action_pos_emb_max_t
    action_snr_shift attention_backend base_asset_filename base_asset_size batched_grouped_cross_view_attention
    compile_dit compile_vae_encode concat_view_embedding cross_view_attention_layers disable_motion_expert
    freeze_vae future_action_steps future_video_num_frames inference_num_steps latent_channels ltx_variant
    max_view_embeddings mot_detach_video_kv motion_action_layout rope_action_fps rope_mode sample_posterior
    scheduler_base_image_seq_len scheduler_base_shift scheduler_max_image_seq_len scheduler_max_shift
    scheduler_num_train_timesteps scheduler_shift_terminal scheduler_use_dynamic_shifting
    share_video_action_timestep state_conditioning_mode state_dim state_horizon state_input_enabled
    transformer_attention_head_dim transformer_caption_channels transformer_cross_attention_dim
    transformer_gradient_checkpointing transformer_in_channels transformer_num_attention_heads
    transformer_num_layers transformer_out_channels transformer_patch_size transformer_patch_size_t
    true_shared_base_sigma use_cross_view_attention use_view_embedding vae_decode_noise_scale
    vae_decode_timestep vae_scaling_factor_spatial vae_scaling_factor_temporal video_fps video_height
    video_noise_multiplier video_num_frames video_width view_embedding_dim vla_model_variant action_layout
""".split())


def validate_checkpoint_fields(values, *, generator=False):
    fields = _GENERATOR_FIELDS if generator else _UNIFIED_FIELDS
    unknown = values.keys() - fields - _HF_FIELDS - _POLICY_FIELDS
    if unknown:
        raise ValueError(f"Unsupported checkpoint setting: {sorted(unknown)}")
    if values.get("vla_model_variant", "moe_parallel") not in {"moe_parallel", "motion_parallel"}:
        raise ValueError("Unsupported checkpoint architecture")
    if generator and values.get("vla_model_variant") == "motion_parallel":
        if type(values.get("disable_motion_expert")) is not bool:
            raise ValueError("Motion checkpoints require an explicit boolean disable_motion_expert")


def validate_processor_config(config):
    """Check the Humaniom processor metadata before reading or writing policy assets."""
    if not isinstance(config, dict):
        raise ValueError("Expected a processor configuration mapping")
    unknown = config.keys() - {
        "processor_class", "auto_map", "image", "video", "action", "state", "identity",
        "policy", "artifacts", "text", "reasoner",
    }
    if unknown:
        raise ValueError(f"Unsupported processor settings: {sorted(unknown)}")
    if "processor_class" in config and config["processor_class"] != "HumaniomProcessor":
        raise ValueError("Unexpected processor_class")
    if "auto_map" in config and config["auto_map"] != {"AutoProcessor": "processing_humaniom.HumaniomProcessor"}:
        raise ValueError("Unexpected processor auto_map")


def require_rope_settings(values):
    missing = {"rope_mode", "rope_action_fps", "video_fps"} - values.keys()
    if missing:
        raise ValueError(f"Missing checkpoint RoPE settings: {sorted(missing)}")
    if values["rope_mode"] != "shared_axes_v1":
        raise ValueError("Invalid checkpoint rope_mode")
    for name in ("rope_action_fps", "video_fps"):
        rate = values[name]
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"Invalid checkpoint {name}")
