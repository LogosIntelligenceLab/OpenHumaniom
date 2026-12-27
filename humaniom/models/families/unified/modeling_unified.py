"""Stable Hugging Face facade for Unified-RG models."""

from humaniom.models.families.unified.variants.qwen3_5_ltx_moe.model import (
    UnifiedQwen35LTXMoEModel,
)

UnifiedQwen35LTXMoEModel.register_for_auto_class("AutoModel")

__all__ = ["UnifiedQwen35LTXMoEModel"]
