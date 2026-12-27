"""Family-neutral checkpoint action denormalization and output adaptation."""

from __future__ import annotations

from typing import Any

import numpy as np

from humaniom.models.capabilities.acone_actions import decode_acone_ltx_action


def denormalize_actions(actions: np.ndarray, stats: dict[str, Any] | None) -> np.ndarray:
    """Invert checkpoint-local mean/std or quantile action normalization."""

    result = np.asarray(actions, dtype=np.float32)
    if stats is None:
        return result
    dim = int(result.shape[-1])

    def _values(name: str, default: float) -> np.ndarray:
        values = list(stats.get(name, []))[:dim]
        values.extend([default] * (dim - len(values)))
        return np.asarray(values, dtype=np.float32)

    if stats.get("q_low") is not None and stats.get("q_high") is not None:
        low = _values("q_low", -1.0)
        high = _values("q_high", 1.0)
        return (((result + 1.0) * 0.5) * (high - low) + low).astype(np.float32)
    return (result * _values("std", 1.0) + _values("mean", 0.0)).astype(np.float32)


def postprocess_checkpoint_actions(
    action_values: Any,
    *,
    observations: list[dict[str, Any]] | dict[str, Any],
    action_norm: dict[str, Any] | None,
    processor_config: dict[str, Any],
) -> list[np.ndarray]:
    """Decode one family model's normalized output through checkpoint policy."""

    if isinstance(observations, dict):
        observations = [observations]
    if hasattr(action_values, "detach"):
        values = action_values.detach().cpu().float().numpy()
    else:
        values = np.asarray(action_values, dtype=np.float32)
    if values.ndim == 2:
        values = values[None]
    if values.ndim != 3 or int(values.shape[0]) != len(observations):
        raise ValueError(
            "action_values must be [B,T,D] with the same batch size as observations"
        )

    values = denormalize_actions(values, action_norm)
    action_config = processor_config.get("action", {})
    output_layout = str(action_config.get("output_layout", "checkpoint"))
    checkpoint_layout = str(action_config.get("layout", "checkpoint"))
    if output_layout in {"checkpoint", checkpoint_layout}:
        output_dim = int(action_config.get("output_dim", values.shape[-1]))
        return [sample[:, :output_dim].astype(np.float32) for sample in values]
    if output_layout == "acone_raw30_quat_wxyz_absolute":
        if checkpoint_layout != "extended_hand_162" or int(action_config.get("output_dim", 30)) != 30:
            raise ValueError("Acone decoding requires extended_hand_162 to raw30")
        results = []
        for sample, observation in zip(values, observations, strict=True):
            raw = decode_acone_ltx_action(sample, observation["state"])
            raw[:, [7, 15, 22, 29]] = np.clip(raw[:, [7, 15, 22, 29]], 0.0, 3.5)
            results.append(raw)
        return results
    raise ValueError(f"Unsupported Processor action output layout: {output_layout}")


__all__ = [
    "decode_acone_ltx_action",
    "denormalize_actions",
    "postprocess_checkpoint_actions",
]
