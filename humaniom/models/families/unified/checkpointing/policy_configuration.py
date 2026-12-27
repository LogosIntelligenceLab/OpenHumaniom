"""Standalone generator configuration for fully resolved policy checkpoints."""

from transformers import PretrainedConfig

from humaniom.models.capabilities.video_action import require_rope_settings, validate_checkpoint_fields
from humaniom.models.families.ltx.action.motion_layout import _PARTITIONS


def motion_partition(width, layout):
    """Use only the channel partition saved for this policy."""
    if layout not in _PARTITIONS or _PARTITIONS[layout][0] != width:
        raise ValueError("Action layout or width differs from the saved policy")
    _, manipulation = _PARTITIONS[layout]
    return manipulation, tuple(i for i in range(width) if i not in manipulation)


class LTXVideoActionConfig(PretrainedConfig):
    """Reconstruct the generator from its saved settings without training defaults."""

    model_type = "ltx_video_action"

    def __init__(self, **kwargs):
        validate_checkpoint_fields(kwargs, generator=True)
        if kwargs:
            require_rope_settings(kwargs)
        super().__init__(**kwargs)
        if not kwargs:
            return
        if self.vla_model_variant == "motion_parallel":
            _, motion = motion_partition(self.action_dim, self.motion_action_layout)
            if not motion and not self.disable_motion_expert:
                raise ValueError("An empty motion partition requires a disabled motion expert")
        if self.action_num_layers != self.transformer_num_layers:
            raise ValueError("Action and video depth must match")
        identity = self.robot_identity
        if self.robot_embed_enabled:
            if not isinstance(identity, str) or not identity or identity != identity.strip():
                raise ValueError("Invalid single robot identity")
        elif identity is not None:
            raise ValueError("Robot identity requires enabled robot conditioning")
        if self.dataset_specific_mlp_enabled and not self.num_projection_rows:
            raise ValueError("Missing dataset projections")

    @property
    def num_projection_rows(self):
        return len(self.dataset_mlp_vocab)
