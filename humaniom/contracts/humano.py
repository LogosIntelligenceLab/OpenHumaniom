"""Published HUMANO G1 SONIC tokens and native Dex3 control contract."""

from __future__ import annotations

from humaniom.contracts.robot_identity import supports_robot
from humaniom.contracts.video_action import validate_benchmark_generator

REVISION = "9a5e0ab7c8d85c742c64693fc08838c996d3c750"
LAYOUT = "humano_sonic64_dex3_14_v1"
PROFILE = "humano_g1_sonic_dex3_v1"
DATASET = "humano"
ROBOT = "unitree_g1_dex3"
CAMERA = "observation.images.ego_view"
STATE_KEYS = ("observation.state", "observation.projected_gravity")
ACTION_KEYS = ("action.motion_token", "teleop.left_hand_joints", "teleop.right_hand_joints")
SOURCE_HW = (360, 640)
FPS = 50
STATE_DIM = 46
ACTION_DIM = 78
HORIZON = 80
VIDEO_FPS = 10
IMAGE_PREPROCESSING = "source_three_quarters_center_pad_v1"


def validate_generator(generator: dict) -> None:
    """Validate the saved Joint policy against the native SONIC contract."""
    validate_benchmark_generator(generator, layout=LAYOUT, action_dim=ACTION_DIM, state_dim=STATE_DIM,
                                 horizon=HORIZON, action_fps=FPS, video_fps=VIDEO_FPS, fixed_projection=DATASET)
    if not supports_robot(generator, ROBOT):
        raise ValueError("Native HUMANO requires a G1 Dex3 embedding")


def normalization_contract(metadata: dict) -> dict:
    """Bind the native clock and source revision without importing loaders."""
    if metadata.get("dataset_revision") != REVISION or not metadata.get("source_id"):
        raise ValueError("HUMANO requires its published dataset revision and source_id")
    return {
        "action_representation": "absolute_sonic64_dex3_joint14",
        "hand_representation": "absolute_native_dex3_joint_radians_command_not_feedback",
        "humano": {
            "schema": PROFILE, "source_id": metadata["source_id"], "revision": REVISION,
            "action_layout": LAYOUT, "action_keys": list(ACTION_KEYS),
            "state_keys": list(STATE_KEYS), "state_dim": STATE_DIM,
            "source_fps": FPS, "action_frame_offset": 0,
            "token": "published_sonic64_no_reencoding_no_interpolation",
        },
    }


def validate_info(info: dict) -> None:
    """Reject incompatible exports rather than reinterpret their columns."""
    if info.get("fps") != FPS or info.get("robot_type") != "g1_sonic":
        raise ValueError("HUMANO requires the native g1_sonic 50 Hz export")
    features = info.get("features", {})
    for key, width in zip(STATE_KEYS + ACTION_KEYS, (43, 3, 64, 7, 7), strict=True):
        if features.get(key, {}).get("shape") != [width]:
            raise ValueError(f"HUMANO source field width differs: {key}")
    camera = features.get(CAMERA, {})
    if camera.get("dtype") != "video" or camera.get("shape") != [*SOURCE_HW, 3]:
        raise ValueError("HUMANO requires the original 360x640 ego video")
