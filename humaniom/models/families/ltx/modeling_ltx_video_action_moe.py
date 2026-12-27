"""Public Hugging Face facade for LTX video-action MoE."""

from __future__ import annotations

from humaniom.models.families.ltx.configuration_ltx_video_action import (
    LTXVideoActionConfig,
)
from humaniom.models.families.ltx.variants.moe.model import LTXVideoActionMoEModel
from humaniom.models.families.ltx.video_action.outputs import LTXVideoActionOutput


class LTXVideoActionMoE(LTXVideoActionMoEModel):
    """Stable public class for canonical and AutoModel loading."""


LTXVideoActionMoE.register_for_auto_class("AutoModel")

__all__ = [
    "LTXVideoActionConfig",
    "LTXVideoActionMoE",
    "LTXVideoActionOutput",
]
