"""Typed views over the stable flat video-action BatchSchema."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class VideoActionBatchView:
    """Task-owned typed access without changing collator output keys."""

    flat: Mapping[str, Any]
    future_actions: torch.Tensor
    sample_valid: torch.Tensor | None
    training_mode: Any

    @classmethod
    def from_flat(
        cls,
        batch: Mapping[str, Any],
    ) -> "VideoActionBatchView":
        try:
            future_actions = batch["future_actions"]
        except KeyError as exc:
            raise ValueError(
                "video_action batch requires flat key 'future_actions'"
            ) from exc
        if not isinstance(future_actions, torch.Tensor):
            raise TypeError("future_actions must be a torch.Tensor")
        return cls(
            flat=batch,
            future_actions=future_actions,
            sample_valid=batch.get("sample_valid"),
            training_mode=batch.get("training_mode"),
        )
