"""Hugging Face configuration for the Unified-RG composite checkpoint."""

from __future__ import annotations

import math
from typing import Any, Mapping

from transformers.configuration_utils import PretrainedConfig

from humaniom.models.capabilities.video_action import require_rope_settings, validate_checkpoint_fields
from humaniom.models.families.ltx.action.motion_layout import motion_partition
from humaniom.models.families.unified.components.kv_bridge import (
    BRIDGE_INITIALIZATION,
)
from humaniom.models.families.unified.components.layer_map import (
    CAPTURE_POINT,
    LAYER_MAP_POLICY,
    build_identity_layer_map,
)


UNIFIED_ARCHITECTURE_MODE = "bridged_dual_tower_v1"
UNIFIED_EXECUTION_PROFILE = "stateless_reasoner"


def validate_checkpoint_metadata(processor, rtc) -> None:
    """Validate checkpoint identifiers before model construction or export."""
    from humaniom.contracts.artifacts import RTC_TRAINING_SCHEMA
    from humaniom.models.families.unified.processing_unified import PROCESSOR_SCHEMA, TOOL_INVOCATION_MODE

    if rtc is not None and (not isinstance(rtc, dict) or rtc.get("schema") != RTC_TRAINING_SCHEMA):
        raise ValueError("Unsupported RTC training schema")
    if processor is not None and (
        not isinstance(processor, Mapping) or processor.get("schema") != PROCESSOR_SCHEMA
        or processor.get("tool_invocation_mode") != TOOL_INVOCATION_MODE
    ):
        raise ValueError("Unsupported processor schema or tool_invocation_mode")


def validate_unified_settings(values, generator, *, reasoner=None):
    """Apply the same architecture and geometry checks to local and portable configs."""
    expected = {
        "unified_variant": "qwen3_5_ltx_moe", "architecture_mode": UNIFIED_ARCHITECTURE_MODE,
        "execution_profile": UNIFIED_EXECUTION_PROFILE, "layer_map_policy": LAYER_MAP_POLICY,
        "capture_point": CAPTURE_POINT, "bridge_initialization": BRIDGE_INITIALIZATION,
        "prefix_position_mode": "none_v1", "reasoner_state_scope": "request",
        "t5_text_conditioning_enabled": False, "enable_thinking": False,
        "autoregressive_reasoning": False, "reasoner_use_cache": False,
        "reasoner_layer_map": list(build_identity_layer_map(24, 28)),
    }
    for key, value in expected.items():
        default = None if generator and key != "execution_profile" else value
        actual = values.get(key, default)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Unsupported Unified setting: {key}")
    if values.get("geometry_mode", "off") not in ("off", "auxiliary", "points"):
        raise ValueError("geometry_mode must be off, auxiliary, or points")
    layer = values.get("geometry_bridge_layer", 11)
    weight = values.get("geometry_loss_weight", 0.1)
    if (type(layer) is not int or not 0 <= layer < 24 or type(weight) not in (float, int)
            or not math.isfinite(weight) or weight < 0):
        raise ValueError("Invalid geometry bridge layer or loss weight")
    if not generator:
        if reasoner:
            raise ValueError("Missing generator_config for Unified reasoner")
        return
    validate_checkpoint_fields(generator, generator=True)
    require_rope_settings(generator)
    variant = generator.get("vla_model_variant")
    if not variant or values.get("vla_model_variant", variant) != variant:
        raise ValueError("Missing or inconsistent generator vla_model_variant")
    if variant == "motion_parallel":
        motion_partition(generator.get("action_dim"), generator.get("motion_action_layout"))
    if generator.get("state_input_enabled") and "state_conditioning_mode" not in generator:
        raise ValueError("Missing generator state_conditioning_mode")


class UnifiedConfig(PretrainedConfig):
    """Own both child configs and the immutable Unified architecture contract."""

    model_type = "unified"
    # The model constructs each child config from its serialized dictionary.
    sub_configs = {}

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # Check serialized fields before constructor defaults can fill omissions.
        validate_unified_settings(config_dict, config_dict.get("generator_config"),
                                  reasoner=config_dict.get("reasoner_config"))
        return super().from_dict(config_dict, **kwargs)

    def __init__(
        self,
        *,
        reasoner_config: Mapping[str, Any] | PretrainedConfig | None = None,
        generator_config: Mapping[str, Any] | PretrainedConfig | None = None,
        unified_variant: str = "qwen3_5_ltx_moe",
        architecture_mode: str = UNIFIED_ARCHITECTURE_MODE,
        execution_profile: str = UNIFIED_EXECUTION_PROFILE,
        layer_map_policy: str = LAYER_MAP_POLICY,
        capture_point: str = CAPTURE_POINT,
        bridge_initialization: str = BRIDGE_INITIALIZATION,
        prefix_position_mode: str = "none_v1",
        t5_text_conditioning_enabled: bool = False,
        enable_thinking: bool = False,
        autoregressive_reasoning: bool = False,
        reasoner_use_cache: bool = False,
        reasoner_state_scope: str = "request",
        processor_manifest: Mapping[str, Any] | None = None,
        action_token_id: int | None = None,
        geometry_mode: str = "off",
        geometry_loss_weight: float = 0.1,
        geometry_bridge_layer: int = 11,
        spatial_alignment_config: Mapping[str, Any] | None = None,
        **kwargs,
    ) -> None:
        validate_checkpoint_fields(kwargs)
        validate_checkpoint_metadata(processor_manifest or None, kwargs.get("rtc_training"))
        super().__init__(**kwargs)
        self.geometry_mode = geometry_mode
        self.geometry_loss_weight = geometry_loss_weight
        self.geometry_bridge_layer = geometry_bridge_layer
        self.reasoner_config = _config_dict(reasoner_config)
        self.generator_config = _config_dict(generator_config)
        if "robot_identity" in kwargs and kwargs["robot_identity"] != self.generator_config.get("robot_identity"):
            raise ValueError("Inconsistent robot_identity")
        if (self.generator_config and "vla_model_variant" in kwargs
                and kwargs["vla_model_variant"] != self.generator_config.get("vla_model_variant")):
            raise ValueError("Inconsistent vla_model_variant")
        self.vla_model_variant = str(
            self.generator_config.get("vla_model_variant", "moe_parallel")
        )
        self.freeze_vae = bool(
            self.generator_config.get("freeze_vae", True)
        )
        self.dataset_mlp_vocab = list(
            self.generator_config.get("dataset_mlp_vocab", [])
        )
        self.state_input_enabled = bool(self.generator_config.get("state_input_enabled", False))
        self.state_dim = int(self.generator_config.get("state_dim", 128))
        self.state_horizon = int(self.generator_config.get("state_horizon", 1))
        self.dataset_specific_mlp_enabled = bool(self.generator_config.get("dataset_specific_mlp_enabled", False))
        self.unified_variant = str(unified_variant)
        self.architecture_mode = str(architecture_mode)
        self.execution_profile = str(execution_profile)
        self.layer_map_policy = str(layer_map_policy)
        self.capture_point = str(capture_point)
        self.bridge_initialization = str(bridge_initialization)
        self.prefix_position_mode = str(prefix_position_mode)
        self.t5_text_conditioning_enabled = bool(
            t5_text_conditioning_enabled
        )
        self.enable_thinking = bool(enable_thinking)
        self.autoregressive_reasoning = bool(autoregressive_reasoning)
        self.reasoner_use_cache = bool(reasoner_use_cache)
        self.reasoner_state_scope = str(reasoner_state_scope)
        self.processor_manifest = dict(processor_manifest or {})
        self.action_token_id = (
            None if action_token_id is None else int(action_token_id)
        )
        self.spatial_alignment_config = (
            None if spatial_alignment_config is None else dict(spatial_alignment_config)
        )
        self.reasoner_layer_map = kwargs.get("reasoner_layer_map", list(build_identity_layer_map(24, 28)))
        validate_unified_settings(vars(self), self.generator_config, reasoner=self.reasoner_config)


def _config_dict(
    value: Mapping[str, Any] | PretrainedConfig | None,
) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, PretrainedConfig):
        return value.to_dict()
    return dict(value)


UnifiedConfig.register_for_auto_class()


__all__ = [
    "UNIFIED_ARCHITECTURE_MODE",
    "UNIFIED_EXECUTION_PROFILE",
    "UnifiedConfig",
]
