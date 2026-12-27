"""Lazy factory for the LTX generators used by Unified."""

from __future__ import annotations

import json
from pathlib import Path


def get_ltx_video_action_model_class(variant: str):
    """Resolve a generator using its registered model variant."""
    normalized = str(variant).strip().lower()
    if normalized == "motion_parallel":
        from humaniom.models.families.ltx.modeling_ltx_video_action_motion import LTXVideoActionMotion
        return LTXVideoActionMotion
    if normalized == "moe_parallel":
        from humaniom.models.families.ltx.modeling_ltx_video_action_moe import LTXVideoActionMoE
        return LTXVideoActionMoE
    raise ValueError(f"Unsupported LTX video-action variant {normalized!r}.")


def read_ltx_video_action_variant_from_checkpoint(
    pretrained_path: str | Path,
) -> str:
    """Read the structural variant saved in an LTX checkpoint config."""

    config_path = Path(pretrained_path) / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not config.get("vla_model_variant"):
        raise ValueError("Missing LTX checkpoint vla_model_variant")
    return config["vla_model_variant"]
