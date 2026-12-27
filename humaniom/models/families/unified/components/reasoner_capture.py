"""Scoped Qwen3.5 pre-mixer hidden-state capture."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch


@dataclass(frozen=True)
class ReasonerCaptureResult:
    states: tuple[torch.Tensor, ...]


class _CaptureCollector:
    def __init__(self, count: int) -> None:
        self._states: list[torch.Tensor | None] = [None] * int(count)
        self._calls = [0] * int(count)

    def hook(self, index: int):
        def capture(_module, _inputs, output):
            if not isinstance(output, torch.Tensor):
                raise TypeError("Qwen input_layernorm must return a tensor")
            self._calls[index] += 1
            self._states[index] = output.detach()

        return capture

    def result(self) -> ReasonerCaptureResult:
        if any(count != 1 for count in self._calls):
            raise RuntimeError(
                "Each Qwen3.5 input_layernorm must be captured exactly once; "
                f"calls={self._calls}"
            )
        if any(state is None for state in self._states):
            raise RuntimeError("Qwen3.5 layer capture is incomplete")
        return ReasonerCaptureResult(
            states=tuple(state for state in self._states if state is not None)
        )


@contextmanager
def capture_reasoner_pre_mixer_states(
    multimodal_backbone,
    *,
    expected_layers: int = 24,
) -> Iterator[_CaptureCollector]:
    """Install and always remove hooks on Qwen language input norms."""

    language_model = getattr(multimodal_backbone, "language_model", None)
    layers = getattr(language_model, "layers", None)
    if layers is None or len(layers) != int(expected_layers):
        raise ValueError(
            f"Qwen3.5 backbone must expose {expected_layers} language layers"
        )
    collector = _CaptureCollector(expected_layers)
    handles = []
    try:
        for index, layer in enumerate(layers):
            norm = getattr(layer, "input_layernorm", None)
            if norm is None or not hasattr(norm, "register_forward_hook"):
                raise TypeError(
                    f"Qwen3.5 layer {index} lacks hookable input_layernorm"
                )
            handles.append(norm.register_forward_hook(collector.hook(index)))
        yield collector
    finally:
        for handle in handles:
            handle.remove()


__all__ = [
    "ReasonerCaptureResult",
    "capture_reasoner_pre_mixer_states",
]
