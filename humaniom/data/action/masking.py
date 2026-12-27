"""Source-level action mask profiles for canonical action layouts."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

import torch

from humaniom.contracts.action import ActionLayoutSpec, get_action_layout


BIMANUAL_TCP_ACTION_MASK = "bimanual_tcp"
BIMANUAL_TCP_BASE_VELOCITY_ACTION_MASK = "bimanual_tcp_base_velocity"
BIMANUAL_TCP_GRIPPER_BASE_VELOCITY_ACTION_MASK = (
    "bimanual_tcp_gripper_base_velocity"
)
BIMANUAL_TCP_GRIPPER_JOINT_ACTION_MASK = "bimanual_tcp_gripper_joint"
BIMANUAL_GRIPPER_JOINT_ACTION_MASK = "bimanual_gripper_joint"

_PROFILE_GROUPS = {
    BIMANUAL_TCP_ACTION_MASK: frozenset({"shared_tcp"}),
    BIMANUAL_TCP_BASE_VELOCITY_ACTION_MASK: frozenset(
        {"shared_tcp", "robot_base_velocity", "reserved_motion"}
    ),
    BIMANUAL_TCP_GRIPPER_BASE_VELOCITY_ACTION_MASK: frozenset(
        {
            "shared_tcp",
            "robot_gripper",
            "robot_base_velocity",
            "reserved_motion",
        }
    ),
    BIMANUAL_TCP_GRIPPER_JOINT_ACTION_MASK: frozenset(
        {"shared_tcp", "robot_gripper", "robot_joint"}
    ),
    BIMANUAL_GRIPPER_JOINT_ACTION_MASK: frozenset({"robot_gripper", "robot_joint"}),
}


def action_mask_profile_groups(profile: str | None) -> frozenset[str] | None:
    """Return enabled semantic groups, or ``None`` for the source-native mask."""

    if profile is None or not str(profile).strip():
        return None
    normalized = str(profile).strip().lower()
    try:
        return _PROFILE_GROUPS[normalized]
    except KeyError as exc:
        valid = ", ".join(sorted(_PROFILE_GROUPS))
        raise ValueError(
            f"Unknown action_mask_profile {profile!r}. Valid profiles: {valid}"
        ) from exc


def build_action_mask_profile(
    profile: str,
    *,
    action_layout: str | ActionLayoutSpec,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a structural mask for one registered source-level profile."""

    profile = str(profile).strip().lower()
    groups = action_mask_profile_groups(profile)
    assert groups is not None
    layout = get_action_layout(action_layout)
    mask = torch.zeros((int(layout.dim),), dtype=torch.bool, device=device)

    for slot_name in ("left_eef", "right_eef"):
        slot = getattr(layout, slot_name)
        start = int(slot.start or 0)
        stop = int(slot.stop or 0)
        if stop - start < 6:
            raise ValueError(
                f"action_mask_profile={profile!r} requires six TCP dimensions "
                f"in {slot_name}, but layout={layout.name!r} provides {stop - start}"
            )
        if "shared_tcp" in groups:
            mask[start : start + 6] = True
        if "robot_gripper" in groups:
            mask[start + 6] = True

    if "robot_base_velocity" in groups:
        start = int(layout.reserved.start or 0)
        stop = int(layout.reserved.stop or 0)
        if stop - start < 3:
            raise ValueError(
                f"action_mask_profile={profile!r} requires three reserved base "
                f"velocity dimensions, but layout={layout.name!r} provides {stop - start}"
            )
        mask[start : start + 3] = True
    if "robot_joint" in groups:
        for slot_name in ("left_joint", "right_joint"):
            slot = getattr(layout, slot_name)
            start = int(slot.start or 0)
            stop = int(slot.stop or 0)
            if stop - start < 6:
                raise ValueError(
                    f"action_mask_profile={profile!r} requires six joint dimensions "
                    f"in {slot_name}, but layout={layout.name!r} provides {stop - start}"
                )
            mask[start : start + 6] = True
    return mask


def apply_action_mask_profile(
    item: dict[str, Any],
    *,
    profile: str,
    action_layout: str | ActionLayoutSpec,
) -> dict[str, Any]:
    """Intersect a transform's native mask with a configured source profile."""

    action = item.get("action")
    native_mask = item.get("action_dim_mask")
    if not torch.is_tensor(action) or native_mask is None:
        raise ValueError(
            f"action_mask_profile={profile!r} requires action and action_dim_mask "
            "from the source action transform"
        )
    if action.ndim == 0:
        raise ValueError("action must have at least one dimension")

    native_mask = torch.as_tensor(
        native_mask,
        dtype=torch.bool,
        device=action.device,
    ).reshape(-1)
    action_width = int(action.shape[-1])
    if int(native_mask.numel()) != action_width:
        raise ValueError(
            "action_dim_mask width does not match action width: "
            f"mask={int(native_mask.numel())} action={action_width}"
        )

    profile_mask = build_action_mask_profile(
        profile,
        action_layout=action_layout,
        device=action.device,
    )
    if int(profile_mask.numel()) != action_width:
        raise ValueError(
            f"action_mask_profile={profile!r} layout width "
            f"{int(profile_mask.numel())} does not match action width {action_width}"
        )
    unavailable = profile_mask & ~native_mask
    if bool(unavailable.any()):
        indices = unavailable.nonzero(as_tuple=False).reshape(-1).tolist()
        raise ValueError(
            f"action_mask_profile={profile!r} selects dimensions not produced "
            f"by the source action transform: {indices}"
        )

    effective_mask = native_mask & profile_mask
    item["action"] = action.masked_fill(~effective_mask, 0)
    item["action_dim_mask"] = effective_mask
    if "action_component_mask" in item:
        component = torch.as_tensor(item["action_component_mask"], dtype=torch.bool, device=action.device)
        if component.shape != action.shape:
            raise ValueError("action_component_mask must match action [T,D]")
        item["action_component_mask"] = component & effective_mask
        item["action"] = item["action"].masked_fill(~item["action_component_mask"], 0)
    return item


def wrap_action_transform_mask_profile(
    transform: Callable[..., dict[str, Any]],
    *,
    profile: str | None,
    action_layout: str | ActionLayoutSpec,
) -> Callable[..., dict[str, Any]]:
    """Wrap an action transform while preserving its runtime annotations."""

    if action_mask_profile_groups(profile) is None:
        return transform
    normalized = str(profile).strip().lower()

    @wraps(transform)
    def wrapped(item: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        out = transform(item, *args, **kwargs)
        return apply_action_mask_profile(
            out,
            profile=normalized,
            action_layout=action_layout,
        )

    return wrapped


__all__ = [
    "BIMANUAL_TCP_ACTION_MASK",
    "BIMANUAL_TCP_BASE_VELOCITY_ACTION_MASK",
    "BIMANUAL_TCP_GRIPPER_BASE_VELOCITY_ACTION_MASK",
    "BIMANUAL_TCP_GRIPPER_JOINT_ACTION_MASK",
    "BIMANUAL_GRIPPER_JOINT_ACTION_MASK",
    "action_mask_profile_groups",
    "apply_action_mask_profile",
    "build_action_mask_profile",
    "wrap_action_transform_mask_profile",
]
