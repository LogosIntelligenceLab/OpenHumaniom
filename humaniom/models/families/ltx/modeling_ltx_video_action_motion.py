"""Hugging Face facade for the dual-expert video-action generator."""
from humaniom.models.families.ltx.variants.motion.model import LTXVideoActionMotionModel


class LTXVideoActionMotion(LTXVideoActionMotionModel):
    """Stable checkpoint facade for the motion-parallel generator."""


LTXVideoActionMotion.register_for_auto_class('AutoModel')
