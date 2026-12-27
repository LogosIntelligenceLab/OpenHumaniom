"""Observation and action validation shared by robot-independent transports."""

import numpy as np
from humaniom.contracts.humaniom_robot_state import raw_state_vector, validate_rgb_images
from humaniom.runtime.rtc import rtc_request as _rtc_request, rtc_settings as rtc_settings
from .config import CAMERAS, LAYOUT

LAYOUTS = {LAYOUT: {"state_dim": 30, "action_dim": 30, "cameras": CAMERAS,
                   "quaternion_starts": (3, 11)}}
LAYOUTS['ur_sharpa_tcp12_hands44_absolute'] = {
    'state_dim': 68, 'action_dim': 56,
    'cameras': ('top', 'wrist_l', 'wrist_r'), 'quaternion_starts': ()}


class PreparedObservationExpired(ValueError):
    """A prepared observation became unavailable before model evaluation."""


class PreparedObservationExpiredBeforeSend(PreparedObservationExpired):
    """Local freshness check rejected a prepared request before any send."""


def observation(value, layout=LAYOUT):
    contract = LAYOUTS[layout]
    if value.get("layout") != layout:
        raise ValueError("Observation layout mismatch")
    state = raw_state_vector(value.get("state"), contract["state_dim"])
    for start in contract["quaternion_starts"]:
        norm = np.linalg.norm(state[start:start + 4])
        if not 0.8 < norm < 1.2:
            raise ValueError(f"state[{start}:{start+4}] must be a WXYZ quaternion with unit norm, got {norm:.6g}")
    images = value.get("images")
    validate_rgb_images(images, contract["cameras"], require_arrays=True)
    if not isinstance(value.get("prompt"), str) or not value["prompt"].strip():
        raise ValueError("A non-empty task prompt is required")
    result = {"state": state, "images": images, "prompt": value["prompt"]}
    if "sharpa_tactile" in value:
        raise ValueError("Unsupported tactile observation")
    if "history" in value:
        raise ValueError("Observation history is no longer supported")
    if "timing" in value:
        if not isinstance(value["timing"], dict):
            raise ValueError("Observation timing must be an explicit mapping")
        result["timing"] = value["timing"]
    return result


def actions(value, horizon, layout=LAYOUT):
    dimension = LAYOUTS[layout]["action_dim"]
    array = np.asarray(value, dtype=np.float32)
    if array.shape != (horizon, dimension) or not np.isfinite(array).all():
        raise ValueError(f"Expected finite actions [{horizon},{dimension}], got {array.shape}")
    return array


def rtc_request(value, horizon, support, layout=LAYOUT):
    """Validate a committed prefix in physical action units, not model units."""
    return _rtc_request(value, horizon, support, action_dim=LAYOUTS[layout]["action_dim"])
