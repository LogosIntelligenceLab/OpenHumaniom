"""Public Hugging Face interfaces for the LTX video-action family."""

from __future__ import annotations

__all__ = ["LTXVideoActionConfig"]


def __getattr__(name: str):
    if name == "LTXVideoActionConfig":
        from humaniom.models.families.ltx.configuration_ltx_video_action import (
            LTXVideoActionConfig,
        )

        return LTXVideoActionConfig
    raise AttributeError(name)
