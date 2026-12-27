"""Dependency-light video-action configuration contracts."""

from __future__ import annotations

import math
from typing import Any, Mapping


STATE_ANCHOR_CURRENT = "current"


def reasoner_image_keys(reasoner):
    """Require an explicit ordered list of camera identifiers."""
    keys = reasoner.get("image_keys") if isinstance(reasoner, dict) else None
    if (not isinstance(keys, list) or not keys or "image_key" in reasoner
            or any(not isinstance(key, str) or not key.strip() or key != key.strip() for key in keys)):
        raise ValueError("reasoner.image_keys must be a non-empty string list")
    if len(keys) != len(set(keys)):
        raise ValueError("reasoner.image_keys must not contain duplicates")
    return tuple(keys)


def validate_benchmark_generator(generator: Mapping[str, Any], *, layout: str, action_dim: int,
                                 state_dim: int, horizon: int, action_fps: int, video_fps: int,
                                 fixed_projection: str | None = None, video_frames: int | None = None) -> None:
    """Check both experts and any single projection explicitly allowed by the benchmark."""
    expected = dict(
        motion_action_layout=layout, action_dim=action_dim, future_action_steps=horizon,
        vla_model_variant="motion_parallel", disable_motion_expert=False,
        state_dim=state_dim, state_input_enabled=True, state_horizon=1,
        state_conditioning_mode="action_prefix", rope_mode="shared_axes_v1",
        rope_action_fps=action_fps, video_fps=video_fps,
        future_video_num_frames=horizon * video_fps // action_fps if video_frames is None else video_frames,
    )
    for key, value in expected.items():
        if generator.get(key) != value:
            raise ValueError(f"{layout} requires {key}={value!r}")
    enabled = generator.get("dataset_specific_mlp_enabled")
    vocab = generator.get("dataset_mlp_vocab")
    if enabled is False and vocab == []:
        return
    if fixed_projection is None:
        raise ValueError(f"{layout} requires independent projections without dataset routing")
    if enabled is not True or vocab != [fixed_projection]:
        raise ValueError(f"{layout} requires independent projections or the single {fixed_projection} projection")


def validate_benchmark_statistics(stats: Mapping[str, Any], width: int, label: str) -> None:
    """Check the exact mean/std vectors used by native benchmark policies."""
    for key in ("mean", "std"):
        values = stats.get(key) if isinstance(stats, Mapping) else None
        if (not isinstance(values, list) or len(values) != width
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
            raise ValueError(f"{label} {key} must have {width} finite values")
        if key == "std" and any(v < 0 for v in values):
            raise ValueError(f"{label} standard deviations must be nonnegative")


def parse_bool(value: Any) -> bool:
    """Parse common string and scalar boolean representations."""

    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def normalize_state_anchor(value: Any = None) -> str:
    """Validate the state anchor supported by the current batch contract."""

    anchor = str(value or STATE_ANCHOR_CURRENT).strip().lower()
    if anchor != STATE_ANCHOR_CURRENT:
        raise ValueError(
            f"Unsupported state_anchor={value!r}; supported values: {STATE_ANCHOR_CURRENT}."
        )
    return STATE_ANCHOR_CURRENT


def read_contract_value(source: Any, name: str, default: Any = None) -> Any:
    """Read a contract field from either a mapping or an object."""

    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _read_int(source: Any, name: str, default: int | None = None) -> int | None:
    value = read_contract_value(source, name, default)
    return None if value is None else int(value)


def current_video_num_frames(source: Any) -> int:
    raw_current_frames = _read_int(source, "current_video_num_frames", None)
    if raw_current_frames is not None and raw_current_frames != 1:
        raise ValueError(
            "current_video_num_frames is no longer configurable. "
            f"Expected current_video_num_frames=1, got {raw_current_frames}."
        )
    return 1


def sparse_history_video_num_frames(source: Any) -> int:
    raw_sparse_frames = _read_int(source, "sparse_history_video_num_frames", 0)
    sparse_frames = int(raw_sparse_frames or 0)
    if sparse_frames < 0:
        raise ValueError(
            f"sparse_history_video_num_frames must be non-negative, got {sparse_frames}"
        )
    return sparse_frames


def conditioning_video_num_frames(source: Any) -> int:
    return current_video_num_frames(source) + sparse_history_video_num_frames(source)


def canonicalize_video_frame_semantics(source: Any) -> dict[str, int]:
    """Resolve the data-owned video frame layout without inspecting model variants."""

    current_frames = current_video_num_frames(source)
    sparse_frames = sparse_history_video_num_frames(source)

    raw_history_frames = _read_int(source, "history_video_num_frames", None)
    if raw_history_frames not in (None, 1):
        raise ValueError(
            "Dense history is no longer supported. "
            f"Expected history_video_num_frames=1, got {raw_history_frames}."
        )

    raw_past_frames = _read_int(source, "past_video_num_frames", None)
    if raw_past_frames not in (None, 0):
        raise ValueError(
            "past_video_num_frames is no longer supported. "
            f"Expected past_video_num_frames=0, got {raw_past_frames}."
        )

    return {
        "current_video_num_frames": current_frames,
        "sparse_history_video_num_frames": sparse_frames,
        "conditioning_video_num_frames": current_frames + sparse_frames,
    }
