"""G1 body and Revo2 joint order shared by dataset validation and control."""

BODY29 = tuple(
    f"{side}_{joint}" for side in ("left", "right")
    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
) + ("waist_yaw", "waist_roll", "waist_pitch") + tuple(
    f"{side}_{joint}" for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
)
HAND6 = ("thumb_proximal", "thumb_metacarpal", "index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal")

REAL_JOINT_NAMES = tuple(f"{joint}_joint" for joint in BODY29)
REVO2_JOINT_NAMES = tuple(f"{side}_{joint}_joint" for side in ("left", "right") for joint in HAND6)

BODY_STATE_DIM = 34
STATE_KEY = "observation.state"
STATE_LAYOUT = "unitree_g1_wbc_state_34_v1"
