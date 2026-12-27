"""Action transform metadata shared by LeRobot readers and indexed samples."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

@dataclass(frozen=True)
class ActionTransformMetadata:
    """Runtime requirements declared by an action transform."""

    resamples_to_target_fps: bool = False
    requires_state_sequence: bool = False
    required_state_keys: tuple[str, ...] = ()
    action_frame_offset: int = 1


def get_action_transform_metadata(
    transform: Callable[[dict], dict] | None,
) -> ActionTransformMetadata:
    """Return typed transform metadata, including legacy plain attributes."""
    if transform is None:
        return ActionTransformMetadata(action_frame_offset=0)
    metadata = getattr(transform, "_humaniom_action_transform_metadata", None)
    if isinstance(metadata, ActionTransformMetadata):
        return metadata
    return ActionTransformMetadata(
        resamples_to_target_fps=bool(
            getattr(transform, "resamples_to_target_fps", False)
        ),
        requires_state_sequence=bool(
            getattr(transform, "requires_state_sequence", False)
        ),
        required_state_keys=tuple(
            str(key)
            for key in getattr(transform, "required_state_keys", ())
        ),
        action_frame_offset=int(
            getattr(transform, "action_frame_offset", 1)
        ),
    )


def _annotate_action_transform(
    transform: Callable[[dict], dict],
    *,
    resamples_to_target_fps: bool,
    requires_state_sequence: bool = False,
    required_state_keys: tuple[str, ...] = (),
    action_frame_offset: int = 1,
) -> Callable[[dict], dict]:
    setattr(
        transform,
        "_humaniom_action_transform_metadata",
        ActionTransformMetadata(
            resamples_to_target_fps=bool(resamples_to_target_fps),
            requires_state_sequence=bool(requires_state_sequence),
            required_state_keys=tuple(str(key) for key in required_state_keys),
            action_frame_offset=int(action_frame_offset),
        ),
    )
    return transform
