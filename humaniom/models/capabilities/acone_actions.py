"""Acone robot-frame action decoding shared by native and portable inference."""

import numpy as np


def _unit_quaternion(values):
    values = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("Acone quaternions must be nonzero")
    return values / norm


def _multiply(left, right):
    w1, v1 = left[..., :1], left[..., 1:]
    w2, v2 = right[..., :1], right[..., 1:]
    return np.concatenate((w1 * w2 - np.sum(v1 * v2, axis=-1, keepdims=True),
                           w1 * v2 + w2 * v1 + np.cross(v1, v2)), axis=-1)


def _from_rotvec(values):
    values = np.asarray(values, dtype=np.float64)
    angle = np.linalg.norm(values, axis=-1, keepdims=True)
    scale = 0.5 * np.sinc(angle / (2.0 * np.pi))
    return np.concatenate((np.cos(angle / 2.0), values * scale), axis=-1)


def _to_rotvec(values):
    values = _unit_quaternion(values)
    values = np.where(values[..., :1] < 0, -values, values)
    length = np.linalg.norm(values[..., 1:], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(length, values[..., :1])
    scale = np.divide(angle, length, out=np.full_like(length, 2.0), where=length > 1e-12)
    return values[..., 1:] * scale


def encode_acone_ltx_action(raw, state):
    """Re-anchor absolute raw30 targets to one current state in canonical162."""
    raw = np.asarray(raw, dtype=np.float32)
    state = np.asarray(state, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 30 or state.shape != (30,):
        raise ValueError("Expected raw [T,30] and state [30]")
    if not np.isfinite(raw).all() or not np.isfinite(state).all():
        raise ValueError("Expected finite Acone actions and state")
    encoded = np.zeros((len(raw), 162), dtype=np.float32)
    for pose, joint, target_pose, target_joint in ((0, 16, 0, 14), (8, 23, 7, 21)):
        encoded[:, target_pose:target_pose + 3] = raw[:, pose:pose + 3] - state[pose:pose + 3]
        current_inverse = _unit_quaternion(state[pose + 3:pose + 7]) * [1, -1, -1, -1]
        target = _unit_quaternion(raw[:, pose + 3:pose + 7])
        encoded[:, target_pose + 3:target_pose + 6] = _to_rotvec(_multiply(target, current_inverse))
        encoded[:, target_pose + 6] = raw[:, pose + 7]
        encoded[:, target_joint:target_joint + 6] = raw[:, joint:joint + 6] - state[joint:joint + 6]
    return encoded


def decode_acone_ltx_action(encoded, state):
    """Return absolute raw30 targets, with wxyz quaternions and six joints/arm."""
    encoded = np.asarray(encoded, dtype=np.float32)
    state = np.asarray(state, dtype=np.float32)
    if encoded.ndim != 2 or encoded.shape[1] != 162 or state.shape != (30,):
        raise ValueError("Expected encoded [T,162] and state [30]")
    if not np.isfinite(encoded).all() or not np.isfinite(state).all():
        raise ValueError("Expected finite Acone actions and state")
    raw = np.empty((len(encoded), 30), dtype=np.float32)
    for pose, joint, source_pose, source_joint in ((0, 16, 0, 14), (8, 23, 7, 21)):
        raw[:, pose:pose + 3] = state[pose:pose + 3] + encoded[:, source_pose:source_pose + 3]
        current = _unit_quaternion(state[pose + 3:pose + 7])
        delta = _from_rotvec(encoded[:, source_pose + 3:source_pose + 6])
        target = _unit_quaternion(_multiply(delta, current))
        raw[:, pose + 3:pose + 7] = target
        raw[:, pose + 7] = encoded[:, source_pose + 6]
        raw[:, joint:joint + 6] = state[joint:joint + 6] + encoded[:, source_joint:source_joint + 6]
        raw[:, joint + 6] = raw[:, pose + 7]
    return raw
