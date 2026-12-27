"""Project Trainer or checkpoint arguments into typed data-layer configs.

The canonical YAML entrypoint builds data configs directly from resolved YAML.
Specialized training tools and historical checkpoints may still expose a
Trainer-style object, so they cross this single projection boundary before
calling :mod:`humaniom.data`.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import MISSING, fields
from typing import Any

from humaniom.data.config.runtime import VideoActionDataConfig
from humaniom.models.capabilities.video_action import (
    canonicalize_video_action_semantics,
)


def _field_default(field) -> Any:
    if field.default is not MISSING:
        return deepcopy(field.default)
    if field.default_factory is not MISSING:
        return field.default_factory()
    raise TypeError(f"Data config field {field.name!r} has no default")


def project_video_action_data_config(
    source: object,
) -> VideoActionDataConfig:
    """Return a video-action data config with canonical frame semantics."""

    if isinstance(source, VideoActionDataConfig):
        return deepcopy(source)
    semantics = canonicalize_video_action_semantics(source)
    values = {
        "backend": str(getattr(source, "data_backend", "auto")),
        "current_video_num_frames": int(semantics["current_video_num_frames"]),
        "sparse_history_video_num_frames": int(semantics["sparse_history_video_num_frames"]),
        "conditioning_video_num_frames": int(semantics["conditioning_video_num_frames"]),
    }
    for field in fields(VideoActionDataConfig):
        if field.name not in values:
            values[field.name] = (
                deepcopy(getattr(source, field.name))
                if hasattr(source, field.name)
                else _field_default(field)
            )
    return VideoActionDataConfig(**values)
