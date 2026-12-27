"""Read-only inspection of model checkpoint metadata and tensor structure."""

from __future__ import annotations

import json
import os
from pathlib import Path


def _read_checkpoint_config(pretrained_path: str | os.PathLike[str]) -> dict:
    config_path = Path(pretrained_path) / "config.json"
    if not config_path.exists():
        return {}
    try:
        with config_path.open("r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def checkpoint_robot_identity(checkpoint_path: str | os.PathLike[str]) -> str | None:
    """Verify the declared identity against the single saved embedding tensor."""
    from safetensors import SafetensorError

    from humaniom.contracts.robot_identity import single_robot_identity
    from humaniom.models.checkpointing.weights import open_safetensors_checkpoint

    path = Path(checkpoint_path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    name = single_robot_identity(config)
    if name is None:
        return None
    generator = config.get("generator_config", config)
    key = "generator.robot_embedding.weight" if "generator_config" in config else "robot_embedding.weight"

    try:
        with open_safetensors_checkpoint(path) as tensors:
            if key not in tensors:
                raise ValueError(f"Missing robot embedding: {key}")
            shape = tensors[key].get_slice(key).get_shape()
    except SafetensorError as exc:
        raise ValueError(f"Invalid weights for robot embedding: {path}") from exc
    if (len(shape) != 2 or shape[0] != 1 or shape[1] <= 0
            or generator.get("action_hidden_size", shape[1]) != shape[1]):
        raise ValueError(f"Single robot identity requires one matching embedding vector, got {shape}")
    return name
