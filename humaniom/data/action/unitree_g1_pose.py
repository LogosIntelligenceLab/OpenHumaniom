"""Physical G1 poses shared by training and reference playback."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def validate_poses(values):
    poses = np.asarray(values, np.float32)
    if poses.ndim != 2 or poses.shape[1] != 36 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError("G1 pose references require finite [T,36] physical poses")
    lengths = np.linalg.norm(poses[:, 3:7], axis=-1)
    if np.any(lengths < 1e-6):
        raise ValueError("G1 pose root quaternion is zero")
    result = poses.copy()
    result[:, 3:7] /= lengths[:, None]
    return result


def rotations(poses):
    return Rotation.from_quat(poses[:, [4, 5, 6, 3]])


def relative_poses(values):
    """Express each window in its first target's XY/yaw frame; retain world Z."""
    poses = validate_poses(values)
    root = rotations(poses)
    yaw = np.arctan2(root.as_matrix()[0, 1, 0], root.as_matrix()[0, 0, 0])
    inverse = Rotation.from_euler("z", -yaw)
    origin = np.r_[poses[0, :2], 0.0]
    poses[:, :3] = inverse.apply(poses[:, :3] - origin)
    quaternion = (inverse * root).as_quat()[:, [3, 0, 1, 2]]
    if quaternion[0, np.argmax(np.abs(quaternion[0]))] < 0:
        quaternion[0] *= -1
    for i in range(1, len(quaternion)):
        if np.dot(quaternion[i - 1], quaternion[i]) < 0:
            quaternion[i] *= -1
    poses[:, 3:7] = quaternion
    return poses


def world_poses(values, anchor_xy, anchor_yaw):
    """Invert the declared training frame without changing height or joints."""
    poses = validate_poses(values)
    xy = np.asarray(anchor_xy, np.float64)
    if xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite(anchor_yaw):
        raise ValueError("Reference anchor must contain finite XY and yaw")
    heading = Rotation.from_euler("z", anchor_yaw)
    poses[:, :3] = heading.apply(poses[:, :3]) + np.r_[xy, 0.0]
    poses[:, 3:7] = (heading * rotations(poses)).as_quat()[:, [3, 0, 1, 2]]
    return poses


def sample_poses(values, source_times, target_times):
    """Interpolate only inside the provided physical reference interval."""
    poses = validate_poses(values)
    source, target = np.asarray(source_times, np.float64), np.asarray(target_times, np.float64)
    if (source.shape != (len(poses),) or len(poses) < 2 or np.any(np.diff(source) <= 0)
            or target.ndim != 1 or not len(target) or not np.isfinite(source).all()
            or not np.isfinite(target).all() or target.min() < source[0] - 1e-9
            or target.max() > source[-1] + 1e-9):
        raise ValueError("Reference samples must stay inside a finite increasing timeline")
    target = np.clip(target, source[0], source[-1])
    result = np.column_stack([np.interp(target, source, column) for column in poses.T]).astype(np.float32)
    result[:, 3:7] = Slerp(source, rotations(poses))(target).as_quat()[:, [3, 0, 1, 2]]
    return result


def _reference_parts(values):
    values = np.asarray(values, np.float32)
    if values.ndim != 2 or values.shape[1] not in (36, 48) or not np.isfinite(values).all():
        raise ValueError("G1 pose references require finite [T,36] or [T,48]")
    return values[:, :36], values[:, 36:].copy()


def reference_body_and_hands(values):
    """Keep the frozen body ABI at 36; fingers never enter its command tensor."""
    body, hands = _reference_parts(values)
    return validate_poses(body), hands


def relative_reference(values):
    body, hands = _reference_parts(values)
    return np.concatenate((relative_poses(body), hands), axis=1)


def world_reference(values, anchor_xy, anchor_yaw):
    body, hands = _reference_parts(values)
    return np.concatenate((world_poses(body, anchor_xy, anchor_yaw), hands), axis=1)
