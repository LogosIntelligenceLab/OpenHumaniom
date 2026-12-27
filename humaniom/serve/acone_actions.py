"""Acone physical gripper bounds and LTX robot-frame action decoding."""

import numpy as np
from humaniom.models.capabilities.acone_actions import (
    decode_acone_ltx_action as decode_ltx_action,
)


def bound_acone_grippers(targets):
    """Match the Acone servo's physical range without altering joint targets."""
    raw = np.array(targets, dtype=np.float32, copy=True)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] != 30 or not np.isfinite(raw).all():
        raise ValueError("Expected non-empty finite Acone raw30 targets")
    grippers = [7, 15, 22, 29]
    raw[:, grippers] = np.clip(raw[:, grippers], 0.0, 3.5)
    return raw
