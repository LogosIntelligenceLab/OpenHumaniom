"""Checkpoint-owned native action partitions for the two motion experts."""

from humaniom.contracts.hand_joints import HUMANIOM_ACTION_LAYOUT
from humaniom.contracts.humano import LAYOUT as HUMANO_LAYOUT


BASE_MOTION_LAYOUT = (289, tuple(range(218)))
SHARED_MOTION_LAYOUTS = {
    HUMANIOM_ACTION_LAYOUT: BASE_MOTION_LAYOUT,
    "acone_tcp14": (14, tuple(range(14))),
    "sharpa_tcp56": (56, tuple(range(56))),
    "unitree_g1_mimiclite36_revo2_12": (48, tuple(range(22, 48))),
}


_PARTITIONS = {
    "arena_refpose_40": (40, (20, 21, 24, 25, *range(28, 40))),
    "simple_36": (36, tuple(range(28))),
    HUMANO_LAYOUT: (78, tuple(range(64, 78))),
    **SHARED_MOTION_LAYOUTS,
}


def resolve_motion_layout(width: int, layout: str | None = None) -> str:
    if not isinstance(layout, str) or layout not in _PARTITIONS or _PARTITIONS[layout][0] != width:
        raise ValueError("Motion experts require an explicit compatible action layout")
    return layout


def motion_hand_representation(layout: str, dataset_specific_mlp: bool) -> str:
    """Describe the hand representation for a validated layout."""
    if dataset_specific_mlp and layout == HUMANIOM_ACTION_LAYOUT:
        return "hand21_and_native_hand_joints"
    return "native_task_contract"


def motion_partition(width: int, layout: str | None = None) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return manipulation/body indices while preserving external action order."""
    manipulation = _PARTITIONS[resolve_motion_layout(width, layout)][1]
    motion = tuple(index for index in range(width) if index not in manipulation)
    return manipulation, motion
