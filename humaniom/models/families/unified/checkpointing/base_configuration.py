"""Transformers configuration for the standalone pretraining base."""

import math

from transformers.configuration_utils import PretrainedConfig

from humaniom.contracts.hand_joints import HUMANIOM_ACTION_LAYOUT
from humaniom.models.capabilities.video_action import require_rope_settings, validate_checkpoint_fields
from humaniom.models.families.unified.configuration_unified import (
    UNIFIED_EXECUTION_PROFILE, validate_checkpoint_metadata, validate_unified_settings,
)
from humaniom.models.families.ltx.action.motion_layout import BASE_MOTION_LAYOUT
from humaniom.models.families.ltx.configuration_ltx_video_action import (
    SUPPORTED_VIDEO_FPS, SUPPORTED_FUTURE_VIDEO_FRAMES,
)
from humaniom.models.families.unified.components.layer_map import (
    build_identity_layer_map,
)


def motion_partition(width, layout):
    """Split the base action vector without consulting a task registry."""
    size, manipulation = BASE_MOTION_LAYOUT
    if width != size or layout != HUMANIOM_ACTION_LAYOUT:
        raise ValueError(f"Expected {HUMANIOM_ACTION_LAYOUT} with {size} channels")
    return manipulation, tuple(range(len(manipulation), size))


def _require_settings(values, expected):
    for key, value in expected.items():
        if values.get(key) != value:
            raise ValueError(f"Expected {key}={value!r}, got {values.get(key)!r}")


class LTXVideoActionConfig(PretrainedConfig):
    """Reconstruct the two motion experts from the saved generator settings."""

    model_type = "ltx_video_action"

    def __init__(self, *, attention_backend="sdpa", **kwargs):
        if attention_backend not in {"sdpa", "flash_attention_2"}:
            raise ValueError("Unsupported attention backend")
        if kwargs:
            validate_checkpoint_fields(kwargs, generator=True)
            require_rope_settings(kwargs)
            motion_partition(kwargs.get("action_dim"), kwargs.get("motion_action_layout"))
            if (kwargs.get("video_fps") not in SUPPORTED_VIDEO_FPS
                    or kwargs.get("future_video_num_frames") not in SUPPORTED_FUTURE_VIDEO_FRAMES):
                raise ValueError("Unsupported video sampling settings")
            fps = float(kwargs.get("rope_action_fps", 0))
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("Expected a finite positive action frame rate")
            _require_settings(kwargs, {
                "vla_model_variant": "motion_parallel",
                "transformer_num_layers": 28, "action_num_layers": 28,
                "disable_motion_expert": False, "rope_mode": "shared_axes_v1",
                "state_input_enabled": True, "state_conditioning_mode": "action_prefix",
                "state_horizon": 1, "state_dim": 358,
            })
        super().__init__(**kwargs)
        self.attention_backend = attention_backend


def compact_model_config(values):
    """Keep active model settings and omit obsolete packaging and asset metadata."""
    if values.get("geometry_mode", "off") == "off":
        for key in ("geometry_mode", "geometry_loss_weight", "geometry_bridge_layer"):
            values.pop(key, None)
    generator = values.get("generator_config", {})
    for key in ("base_asset_filename", "base_asset_size"):
        generator.pop(key, None)
    return values


class UnifiedConfig(PretrainedConfig):
    """Stateless reasoner and generator with a fixed layer mapping."""

    model_type = "unified"
    sub_configs = {}
    execution_profile = UNIFIED_EXECUTION_PROFILE

    def to_diff_dict(self):
        return compact_model_config(super().to_diff_dict())

    def __init__(self, *, reasoner_config=None, generator_config=None, **kwargs):
        validate_checkpoint_fields(kwargs)
        validate_checkpoint_metadata(kwargs.get("processor_manifest"), kwargs.get("rtc_training"))
        self.reasoner_config = dict(reasoner_config or {})
        self.generator_config = dict(generator_config or {})
        validate_unified_settings(kwargs, self.generator_config, reasoner=self.reasoner_config)
        if self.generator_config:
            LTXVideoActionConfig(**self.generator_config)
        kwargs.setdefault("reasoner_layer_map", list(build_identity_layer_map(24, 28)))
        kwargs.setdefault("geometry_mode", "off")
        kwargs.setdefault("geometry_loss_weight", 0.1)
        kwargs.setdefault("geometry_bridge_layer", 11)
        kwargs.setdefault("spatial_alignment_config", None)
        super().__init__(**kwargs)


def get_ltx_video_action_model_class(variant):
    from humaniom.models.families.ltx.modeling_ltx_video_action_motion import LTXVideoActionMotion

    if variant != "motion_parallel":
        raise ValueError("The base requires two motion experts")
    return LTXVideoActionMotion
