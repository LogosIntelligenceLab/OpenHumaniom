"""Map compact Sharpa training coordinates to the existing UR command layouts."""

import numpy as np

ARM_COLUMNS = (slice(0, 6), slice(28, 34))
# TCP command wire layout: [left TCP, right TCP, left hand, right hand].
TCP_WIRE_TO_COMPACT = np.r_[0:6, 12:34, 6:12, 34:56]
TCP_COMPACT_TO_WIRE = np.argsort(TCP_WIRE_TO_COMPACT)


def tcp_delta(poses, origin, *, inverse=False):
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_rotvec(origin[3:])
    poses_rotation = Rotation.from_rotvec(poses[:, 3:])
    if inverse:
        translation = rotation.apply(poses[:, :3]) + origin[:3]
        orientation = rotation * poses_rotation
    else:
        translation = rotation.inv().apply(poses[:, :3] - origin[:3])
        orientation = rotation.inv() * poses_rotation
    return np.column_stack((translation, orientation.as_rotvec())).astype(np.float32)


def encode_targets(targets, state):
    """Express committed absolute targets in coordinates anchored to this observation."""
    relative = targets[:, TCP_WIRE_TO_COMPACT].copy()
    for arm in ARM_COLUMNS:
        relative[:, arm] = tcp_delta(relative[:, arm], state[arm])
    return relative


def decode_targets(actions, state):
    """Invert training coordinates to get absolute targets for the robot adapter."""
    for arm in ARM_COLUMNS:
        actions[:, arm] = tcp_delta(actions[:, arm], state[arm], inverse=True)
    return actions[:, TCP_COMPACT_TO_WIRE]
