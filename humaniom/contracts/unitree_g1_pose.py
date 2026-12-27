"""G1 pose layouts, reference sampling and recorded label provenance."""

from .unitree_g1_joints import BODY_STATE_DIM


SCHEMA = "unitree_g1_mimiclite_v1"
LAYOUT = "unitree_g1_mimiclite36"
ACTION_DIM = 36
HANDS_LAYOUT = "unitree_g1_mimiclite36_revo2_12"
FPS = 30
CONTROL_FPS = 50
REFERENCE_STEPS = (-8, -4, -2, 0, 1, 2, 3, 4)
UPSTREAM_COMMIT = "bed86c2c04bdc353fe598b6b0ef8b1b435376014"
MODEL_SHA256 = "f647b2674a593cdc9e3b661f653b3f0f120238523a79f3ec7765bc480af22f48"
CONFIG_SHA256 = "4cc74220a3aa565baa02a21b725e2de89c7c333d52b06b18b21ddd1f46bb34db"


def contract(layout=LAYOUT):
    """Match the original dataset and checkpoint metadata, independent of the live controller."""
    if layout not in (LAYOUT, HANDS_LAYOUT):
        raise ValueError("Unknown G1 pose layout")
    result = {
        "schema": SCHEMA, "wbc": "mimiclite_v1_1", "frozen": True,
        "repository": "LogosRoboticsGroup/LogosDeploy", "commit": UPSTREAM_COMMIT,
        "model_sha256": MODEL_SHA256, "policy_config_sha256": CONFIG_SHA256,
        "action_layout": LAYOUT, "action_dim": ACTION_DIM, "state_dim": BODY_STATE_DIM,
        "action_fps": FPS, "control_fps": CONTROL_FPS,
        "slots": "root_xyz3,root_quat_wxyz4,hardware_order_joint29",
        "training_frame": "anchor_xy_yaw_relative_with_absolute_root_height",
        "reference_steps": list(REFERENCE_STEPS),
        "root_translation": "retargeted_reference_never_measured_odometry",
    }
    if layout == HANDS_LAYOUT:
        result.update(schema="unitree_g1_mimiclite_revo2_v1", action_layout=layout, action_dim=48,
                      slots=result["slots"] + ",left_revo2_joint6,right_revo2_joint6",
                      hand_control="independent_revo2_joint_radians",
                      hand_validity="per_component_source_validity_never_inferred_from_zero",
                      body_reference_slice=[0,36], hand_reference_slice=[36,48])
    return result


def normalization_contract(layout):
    physical = contract(layout)
    return {"contract_version": physical["schema"], "unitree_g1_mimiclite": physical}


def normalization_representation(layout):
    return {
        "joint_hand_representation": (
            "absolute_joint_and_revo2_radians" if layout == HANDS_LAYOUT
            else "absolute_joint_radians_without_hand_targets"
        ),
        "joint_representation": "absolute_radians",
        "hand_representation": "revo2_joint6_per_side_absolute_radians" if layout == HANDS_LAYOUT else "absent",
        "rotation_representation": "quaternion_wxyz",
        "action_reference_scope": contract(layout)["training_frame"],
    }
