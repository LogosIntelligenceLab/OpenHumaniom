"""Measured and recorded G1 state layouts for policy observations."""

import numpy as np


class CameraObservationUnavailable(TimeoutError):
    """No fresh camera snapshot aligned with the measured state is ready yet."""


def household_state44(raw_state):
    from humaniom.data.action.unitree_g1_motion import compact_motion, motion_state

    return compact_motion(motion_state(raw_state, 'body64_revo2_12'))


def model_fields(state, profile, hands=None):
    """Preserve hardware29 order and raw physical units used during training."""
    if profile.model_state_dim == 34:
        from .live import measured_observation
        native, _ = measured_observation(state, np.zeros((1, 1, 3), np.uint8), "measured", 0)
        return {"model_state": native["state"], "model_state_mask": np.ones(34, bool)}
    if profile.model_state_dim == 44:
        if hands is None:
            raise TimeoutError("Measured Revo2 feedback is required by this checkpoint")
        raw = np.zeros(92, np.float32)
        raw[:29] = state["body_q_measured"]
        raw[58:62] = state["base_quat_measured"]
        raw[62:65] = state["base_ang_vel"]
        raw[68:74], raw[80:86] = hands[0][0], hands[1][0]
        return {"model_state": household_state44(raw), "model_state_mask": np.ones(44, bool)}
    raise ValueError(f"Unsupported G1 model state width: {profile.model_state_dim}")


def recorded_fields(row, profile=None):
    state = np.asarray(row["observation.state"], np.float32)
    if profile is None or profile.model_state_dim == 34:
        return {"state": state}
    if profile.model_state_dim == 44:
        values = household_state44(state) if state.shape == (92,) else state
        if values.shape != (44,) or not np.isfinite(values).all():
            raise ValueError("Recorded State44 must follow the frozen household layout")
        native = np.zeros(34, np.float32)
        native[np.r_[0:7, 8:15, 16:34]] = values[:32]
        return {"state": native, "model_state": values.copy(), "model_state_mask": np.ones(44, bool)}
    raise ValueError(f"Unsupported G1 model state width: {profile.model_state_dim}")
