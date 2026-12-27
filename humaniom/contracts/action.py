"""Dependency-light canonical action layout and metric contracts."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from humaniom.contracts.hand_joints import (
    ACTION_DIM, ACTION_LAYOUT as HAND_JOINT_LAYOUT, BASE_DIM, HAND_CAPACITY, HUMANIOM_ACTION_LAYOUT,
)
from humaniom.contracts.human_motion import BODY_ACTION_LAYOUT, STATE_DIM
from humaniom.contracts.humano import LAYOUT as HUMANO_LAYOUT
from humaniom.contracts.unitree_g1_pose import HANDS_LAYOUT as G1_HANDS_LAYOUT, LAYOUT as G1_POSE_LAYOUT


DEFAULT_ACTION_LAYOUT_NAME = "extended_hand_162"
HAND_JOINT_ACTION_LAYOUT = HUMANIOM_ACTION_LAYOUT
HAND_JOINT_STATE_DIM = STATE_DIM + 2 * HAND_CAPACITY


@dataclass(frozen=True)
class ActionLayoutSpec:
    """Immutable slot layout for one canonical action tensor."""

    name: str
    dim: int
    left_eef: slice
    right_eef: slice
    left_joint: slice
    right_joint: slice
    left_hand: slice
    right_hand: slice
    waist: slice
    reserved: slice
    body: slice = field(default_factory=lambda: slice(0, 0))
    left_hand_joint: slice = field(default_factory=lambda: slice(0, 0))
    right_hand_joint: slice = field(default_factory=lambda: slice(0, 0))


_EMPTY = slice(0, 0)
_HAND = ActionLayoutSpec(
    name=DEFAULT_ACTION_LAYOUT_NAME, dim=162,
    left_eef=slice(0, 7), right_eef=slice(7, 14),
    left_joint=slice(14, 21), right_joint=slice(21, 28),
    left_hand=slice(28, 91), right_hand=slice(91, 154),
    waist=slice(154, 157), reserved=slice(157, 162),
)
_BODY = replace(_HAND, name=BODY_ACTION_LAYOUT, dim=BASE_DIM, body=slice(162, BASE_DIM))
_G1_POSE = ActionLayoutSpec(
    name=G1_POSE_LAYOUT, dim=36, left_eef=_EMPTY, right_eef=_EMPTY,
    left_joint=slice(22, 29), right_joint=slice(29, 36),
    left_hand=_EMPTY, right_hand=_EMPTY,
    waist=slice(19, 22), reserved=slice(0, 7), body=slice(7, 36),
)


def _raw_layout(dim: int) -> ActionLayoutSpec:
    end = slice(dim, dim)
    return ActionLayoutSpec(
        name=f"raw_{dim}", dim=dim, left_eef=slice(0, 7), right_eef=slice(7, dim),
        left_joint=end, right_joint=end, left_hand=end, right_hand=end, waist=end, reserved=end,
    )


ACTION_LAYOUTS: dict[str, ActionLayoutSpec] = {
    # The two 289D formats insert the hand joints at different offsets.
    HUMANIOM_ACTION_LAYOUT: replace(
        _HAND, name=HUMANIOM_ACTION_LAYOUT, dim=ACTION_DIM,
        left_hand_joint=slice(154, 186), right_hand_joint=slice(186, 218),
        waist=slice(218, 221), reserved=slice(221, 226), body=slice(226, 289),
    ),
    HAND_JOINT_LAYOUT: replace(
        _BODY, name=HAND_JOINT_LAYOUT, dim=ACTION_DIM,
        left_hand_joint=slice(225, 257), right_hand_joint=slice(257, 289),
    ),
    G1_HANDS_LAYOUT: replace(
        _G1_POSE, name=G1_HANDS_LAYOUT, dim=48,
        left_hand=slice(36, 42), right_hand=slice(42, 48),
    ),
    G1_POSE_LAYOUT: _G1_POSE,
    HUMANO_LAYOUT: ActionLayoutSpec(
        name=HUMANO_LAYOUT, dim=78, left_eef=_EMPTY, right_eef=_EMPTY,
        left_joint=_EMPTY, right_joint=_EMPTY, waist=_EMPTY, reserved=_EMPTY,
        body=slice(0, 64), left_hand=slice(64, 71), right_hand=slice(71, 78),
    ),
    "arena_refpose_40": ActionLayoutSpec(
        name="arena_refpose_40", dim=40, left_eef=_EMPTY, right_eef=_EMPTY,
        left_joint=_EMPTY, right_joint=_EMPTY, left_hand=slice(38, 39),
        right_hand=slice(39, 40), waist=_EMPTY, reserved=slice(0, 38),
    ),
    "simple_36": ActionLayoutSpec(
        name="simple_36", dim=36, left_eef=_EMPTY, right_eef=_EMPTY,
        left_joint=slice(14, 21), right_joint=slice(21, 28),
        left_hand=slice(0, 7), right_hand=slice(7, 14),
        waist=slice(28, 31), reserved=slice(31, 36),
    ),
    "raw_7": _raw_layout(7),
    "raw_14": _raw_layout(14),
    DEFAULT_ACTION_LAYOUT_NAME: _HAND,
    BODY_ACTION_LAYOUT: _BODY,
}


def action_layout_components(layout: ActionLayoutSpec) -> list[tuple[str, int, int]]:
    """Expose physical slot ranges independently of model padding and report formatting."""
    if layout.name in (G1_POSE_LAYOUT, G1_HANDS_LAYOUT):
        components = [
            ("anchor_relative_root_xyz", 0, 3),
            ("root_quaternion_wxyz", 3, layout.body.start),
            ("hardware_order_joint_radians", layout.body.start, layout.body.stop),
        ]
        if layout.name == G1_HANDS_LAYOUT:
            components.extend([
                ("left_revo2_joint_radians", layout.left_hand.start, layout.left_hand.stop),
                ("right_revo2_joint_radians", layout.right_hand.start, layout.right_hand.stop),
            ])
        return components
    if layout.name == "arena_refpose_40":
        return [
            ("root_xyz", 0, 3), ("root_rotation_6d", 3, 9), ("joint_position", 9, 38),
            ("left_hand", 38, 39), ("right_hand", 39, 40),
        ]
    if layout.name == HUMANO_LAYOUT:
        return [
            ("sonic_motion_token", layout.body.start, layout.body.stop),
            ("left_dex3_joint_radians", layout.left_hand.start, layout.left_hand.stop),
            ("right_dex3_joint_radians", layout.right_hand.start, layout.right_hand.stop),
        ]

    components = []
    for side, slot in (("left", layout.left_eef), ("right", layout.right_eef)):
        start = int(slot.start or 0)
        stop = int(slot.stop or 0)
        if stop > start:
            translation_stop = min(start + 3, stop)
            rotation_stop = min(start + 6, stop)
            components.append((f"{side}_tcp_position", start, translation_stop))
            if rotation_stop > translation_stop:
                components.append(
                    (f"{side}_tcp_rotation", translation_stop, rotation_stop)
                )
            if stop > rotation_stop:
                components.append(
                    (f"{side}_gripper", rotation_stop, min(rotation_stop + 1, stop))
                )
            if stop > rotation_stop + 1:
                components.append(
                    (f"{side}_eef_tail", rotation_stop + 1, stop)
                )

    slot_components = (
        ("left_joint", layout.left_joint),
        ("right_joint", layout.right_joint),
        ("left_hand", layout.left_hand),
        ("right_hand", layout.right_hand),
        ("left_hand_joint", layout.left_hand_joint),
        ("right_hand_joint", layout.right_hand_joint),
        ("waist", layout.waist),
        ("body", layout.body),
    )
    for name, slot in slot_components:
        start = int(slot.start or 0)
        stop = int(slot.stop or 0)
        if stop > start:
            components.append((name, start, stop))

    if layout.name == BODY_ACTION_LAYOUT:
        components.extend([
            ('root_relative_rotation', 154, 157),
            ('root_anchor_translation', 157, 160),
            ('body21_parent_local_relative_rotation', layout.body.start, layout.body.stop),
        ])
    reserved_start = int(layout.reserved.start or 0)
    reserved_stop = int(layout.reserved.stop or 0)
    if layout.name == 'simple_36':
        components.extend([
            ('body_height', 31, 32), ('base_vx_vy', 32, 34),
            ('turning_flag', 34, 35), ('target_yaw', 35, 36),
        ])
    elif layout.name == HUMANIOM_ACTION_LAYOUT:
        components = [row for row in components if row[0] not in ('waist', 'body')]
        components.extend([
            ('root_relative_rotation', 218, 221), ('root_anchor_translation', 221, 224),
            ('reserved_tail', 224, 226), ('body21_parent_local_relative_rotation', layout.body.start, layout.body.stop),
        ])
    elif reserved_stop > reserved_start:
        motion_stop = min(reserved_start + 3, reserved_stop)
        components.append(("reserved_motion", reserved_start, motion_stop))
        if reserved_stop > motion_stop:
            components.append(("reserved_tail", motion_stop, reserved_stop))
    return components


ACTION_METRIC_GROUP_NAMES = (
    "pos",
    "rot",
    "gripper",
    "joint",
    "hand",
    "left_hand",
    "right_hand",
    "waist",
    "other",
)


def get_action_layout(layout: str | ActionLayoutSpec | None) -> ActionLayoutSpec:
    """Resolve an action layout name or return an existing immutable spec."""

    if isinstance(layout, ActionLayoutSpec):
        return layout
    name = str(layout or DEFAULT_ACTION_LAYOUT_NAME).strip().lower()
    try:
        return ACTION_LAYOUTS[name]
    except KeyError as exc:
        valid = ", ".join(sorted(ACTION_LAYOUTS))
        raise ValueError(
            f"Unknown action layout {layout!r}. Valid layouts: {valid}"
        ) from exc


def _layouts_for_width(width: int) -> list[ActionLayoutSpec]:
    return [spec for spec in ACTION_LAYOUTS.values() if spec.dim == width]


def infer_action_layout_from_dim(action_dim: int) -> ActionLayoutSpec:
    """Resolve a layout only when its dimension is historically unambiguous."""

    dim = int(action_dim)
    matches = _layouts_for_width(dim)
    # Historical 78D and 162D exports also use incompatible layouts.
    if len(matches) == 1 and dim not in (78, 162):
        return matches[0]
    names = ", ".join(spec.name for spec in matches) or "none"
    raise ValueError(
        f"cannot infer action layout from action_dim={dim}; exact registered matches: {names}. "
        "Specify action_layout explicitly."
    )


def hand_joint_groups(layout: str, *, total_dim: int | None = None) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Select original geometry and native scalar slots in their declared layout."""
    spec = get_action_layout(layout)
    if spec.name not in (HAND_JOINT_LAYOUT, HUMANIOM_ACTION_LAYOUT):
        raise ValueError(f'Not a native hand joint layout: {layout}')
    dim = spec.dim if total_dim is None else total_dim
    if dim < spec.dim:
        raise ValueError('Hand joint allocation is smaller than its action layout')
    joints = tuple(range(spec.left_hand_joint.start, spec.left_hand_joint.stop)) + tuple(
        range(spec.right_hand_joint.start, spec.right_hand_joint.stop))
    joint_set = set(joints)
    return tuple(i for i in range(dim) if i not in joint_set), joints


def resolve_action_layout_dim(
    action_dim: int | None = None,
    action_layout: str | ActionLayoutSpec | None = None,
) -> tuple[ActionLayoutSpec, int]:
    """Resolve a layout and validate the allocated action tensor dimension."""

    spec = get_action_layout(action_layout)
    dim = int(action_dim or spec.dim)
    if dim < int(spec.dim):
        raise ValueError(
            f"action_dim={dim} is smaller than action layout {spec.name} dim={spec.dim}"
        )
    return spec, dim


def _slice_indices(slot: slice, *, limit: int) -> tuple[int, ...]:
    start = int(slot.start or 0)
    stop = min(int(slot.stop or 0), int(limit))
    return tuple(range(start, max(start, stop)))


def _eef_groups(
    spec: ActionLayoutSpec,
    *,
    action_dim: int,
    compact_joint: bool,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    pos: list[int] = []
    rot: list[int] = []
    gripper: list[int] = []
    compact_joints: list[int] = []
    for slot in (spec.left_eef, spec.right_eef):
        start = int(slot.start or 0)
        stop = min(int(slot.stop or 0), int(action_dim))
        width = max(0, stop - start)
        if width == 0:
            continue
        if compact_joint:
            compact_joints.extend(range(start, start + min(6, width)))
        else:
            pos.extend(range(start, start + min(3, width)))
            if width > 3:
                rot.extend(range(start + 3, start + min(6, width)))
        if width > 6:
            gripper.append(start + 6)
    return tuple(pos), tuple(rot), tuple(gripper), tuple(compact_joints)


# Native poses report root translation, orientation and hardware joints.
# Published motion tokens have no per-joint interpretation.
_POSE_METRICS = {"pos": slice(0, 3), "rot": slice(3, 7), "joint": _G1_POSE.body}
_BODY_METRICS = {
    "arena_refpose_40": {"pos": slice(0, 3), "rot": slice(3, 9), "joint": slice(9, 38)},
    G1_POSE_LAYOUT: _POSE_METRICS,
    G1_HANDS_LAYOUT: _POSE_METRICS,
    HUMANO_LAYOUT: {"other": ACTION_LAYOUTS[HUMANO_LAYOUT].body},
}


def action_metric_groups(
    *,
    action_dim: int,
    action_layout: str | ActionLayoutSpec | None = None,
    effective_dim: int | None = None,
    action_format: str | None = "eef",
) -> dict[str, tuple[int, ...]]:
    """Return canonical semantic metric groups without importing tensor libraries.

    ``effective_dim`` supports padded batches: a 162D tensor whose active mask ends
    at 7 or 14 dimensions keeps the historical compact-layout interpretation.
    """

    dim = int(action_dim)
    if dim <= 0:
        return {name: () for name in ACTION_METRIC_GROUP_NAMES}

    effective = min(int(effective_dim or dim), dim)
    if action_layout is None:
        if effective in (56, 162):
            raise ValueError(f"Ambiguous action width {effective}. Specify action_layout explicitly.")
        matches = _layouts_for_width(effective)
        if len(matches) == 1:
            spec = matches[0]
        elif not matches:
            spec = get_action_layout(DEFAULT_ACTION_LAYOUT_NAME)
        else:
            names = ", ".join(candidate.name for candidate in matches)
            raise ValueError(
                f"multiple action layouts match effective_dim={effective}: {names}. "
                "Specify action_layout explicitly."
            )
    else:
        spec = get_action_layout(action_layout)
        if dim < int(spec.dim):
            raise ValueError(
                f"action_dim={dim} is smaller than action layout {spec.name} dim={spec.dim}"
            )

    left_hand = _slice_indices(spec.left_hand, limit=dim)
    right_hand = _slice_indices(spec.right_hand, limit=dim)
    hand = left_hand + right_hand
    body_metrics = _BODY_METRICS.get(spec.name)
    if body_metrics is not None:
        groups = {name: () for name in ACTION_METRIC_GROUP_NAMES}
        for name, slot in body_metrics.items():
            groups[name] = _slice_indices(slot, limit=dim)
        groups.update(left_hand=left_hand, right_hand=right_hand, hand=hand)
        groups["other"] += tuple(range(spec.dim, dim))
        return groups

    is_joint = str(action_format or "eef").strip().lower() in {"joint", "joints"}

    compact_joint = is_joint and spec.name in {"raw_7", "raw_14"}
    pos, rot, gripper, compact_joints = _eef_groups(
        spec,
        action_dim=dim,
        compact_joint=compact_joint,
    )
    joint = compact_joints
    for slot in (spec.left_joint, spec.right_joint, spec.body):
        joint += _slice_indices(slot, limit=dim)
    waist = _slice_indices(spec.waist, limit=dim)
    if is_joint and not compact_joint:
        pos = ()
        rot = ()

    groups = {
        "pos": pos, "rot": rot, "gripper": gripper, "joint": joint,
        "hand": hand, "left_hand": left_hand, "right_hand": right_hand, "waist": waist,
    }
    left = _slice_indices(spec.left_hand_joint, limit=dim)
    right = _slice_indices(spec.right_hand_joint, limit=dim)
    # Hand-joint metrics exclude model padding.
    limit = spec.dim if left or right else dim
    used = set().union(*groups.values(), left, right)
    groups["other"] = tuple(index for index in range(limit) if index not in used)
    if left or right:
        groups.update(left_hand_joint=left, right_hand_joint=right, hand_joint=left + right)
    return groups


__all__ = [
    "ACTION_LAYOUTS",
    "ACTION_METRIC_GROUP_NAMES",
    "DEFAULT_ACTION_LAYOUT_NAME",
    "HAND_JOINT_ACTION_LAYOUT",
    "HAND_JOINT_STATE_DIM",
    "ActionLayoutSpec",
    "action_layout_components",
    "action_metric_groups",
    "get_action_layout",
    "infer_action_layout_from_dim",
    "resolve_action_layout_dim",
]
