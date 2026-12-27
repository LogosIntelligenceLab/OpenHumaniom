"""Checkpoint-owned rotary settings and explicit model-only transitions."""

from __future__ import annotations

from collections.abc import Mapping

from humaniom.models.capabilities.video_action import require_rope_settings


def resolve_rope_settings(
    source: Mapping,
    requested_mode: str | None,
    *,
    action_fps: float,
    video_fps: int,
) -> tuple[dict, dict]:
    """Inherit checkpoint positions unless a model-only transition is explicit."""

    require_rope_settings(source)
    before = {key: source[key] for key in ("rope_mode", "rope_action_fps", "video_fps")}
    if requested_mode is not None and requested_mode != before["rope_mode"]:
        raise ValueError("Unsupported requested rope_mode")
    after = dict(before, rope_action_fps=float(action_fps), video_fps=int(video_fps))
    require_rope_settings(after)
    changed = [name for name in before if before[name] != after[name]]
    if changed and requested_mode is None:
        raise ValueError(
            "RoPE checkpoint settings cannot change during implicit warm-start: "
            + ", ".join(changed)
            + "; use model-only warm-start with explicit model.ltx.rope.mode"
        )
    return {name: after[name] for name in ("rope_mode", "rope_action_fps")}, {
        "source": before, "target": after, "changed_fields": changed,
    }
