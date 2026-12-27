"""Recorded G1 body34 and Revo2 joint coordinates shared by train and serve."""

import numpy as np
from scipy.spatial.transform import Rotation


PROFILE_DIMS = {"body64_body34": (34, 34), "body64": (72, 34),
                "body64_revo2_12": (92, 46)}


def _body34(q, roll_pitch, yaw_rate):
    output = np.zeros((*q.shape[:-1], 34), np.float32)
    output[..., :7] = q[..., 15:22]
    output[..., 8:15] = q[..., 22:29]
    output[..., 16:31] = q[..., :15]
    output[..., 31:33] = roll_pitch
    output[..., 33] = yaw_rate
    return output


def _rpy(quaternion):
    shape = quaternion.shape[:-1]
    if not np.isfinite(quaternion).all() or (np.linalg.norm(quaternion, axis=-1) < 1e-8).any():
        raise ValueError("Physical G1 motion requires finite nonzero root quaternions")
    return Rotation.from_quat(quaternion.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_euler("xyz").reshape(*shape, 3)


def motion_state(state, profile):
    """Map current feedback only, including exact Euler yaw-rate kinematics."""
    if profile not in PROFILE_DIMS:
        raise ValueError(f"Unreviewed G1 measured-state profile: {profile}")
    values = np.asarray(state, np.float32)
    source_width, _ = PROFILE_DIMS[profile]
    if values.ndim < 1 or values.shape[-1] != source_width or not np.isfinite(values).all():
        raise ValueError("G1 measured-state dimensions or finite-value contract differs")
    if source_width == 34:
        return values.copy()
    offset = 61 if source_width == 72 else 58
    rpy = _rpy(values[..., offset:offset+4])
    omega = values[..., offset+4:offset+7]
    denominator = np.cos(rpy[..., 1])
    if (np.abs(denominator) < 1e-6).any():
        raise ValueError("Euler yaw-rate is undefined at a pitch singularity")
    yaw_rate = (np.sin(rpy[..., 0])*omega[..., 1] + np.cos(rpy[..., 0])*omega[..., 2]) / denominator
    output = _body34(values[..., :29], rpy[..., :2], yaw_rate)
    if source_width == 92:
        output = np.concatenate((output, values[..., 68:74], values[..., 80:86]), axis=-1)
    return output.astype(np.float32)


def compact_motion(values):
    """Remove only the two unused legacy gripper coordinates for JAX inputs."""
    values = np.asarray(values, np.float32)
    if values.shape[-1] not in (34, 46):
        raise ValueError("Only physical body34 or body34+Revo2_12 can be compacted")
    return np.delete(values, [7, 15], axis=-1)
