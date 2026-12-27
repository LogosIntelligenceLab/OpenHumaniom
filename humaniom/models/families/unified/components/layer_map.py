"""Frozen layer mapping for Qwen3.5-0.8B and LTX D1."""

from __future__ import annotations


CAPTURE_POINT = "pre_mixer_normalized_hidden"
LAYER_MAP_POLICY = "identity_24_to_first_24"


def build_identity_layer_map(
    reasoner_layers: int,
    generator_layers: int,
) -> tuple[int | None, ...]:
    """Map Qwen layers to the first 24 LTX blocks and leave the tail empty."""

    if int(reasoner_layers) != 24 or int(generator_layers) != 28:
        raise ValueError("Unified requires exactly 24 Qwen layers and 28 LTX blocks")
    return tuple(range(24)) + (None,) * 4


__all__ = [
    "CAPTURE_POINT",
    "LAYER_MAP_POLICY",
    "build_identity_layer_map",
]
