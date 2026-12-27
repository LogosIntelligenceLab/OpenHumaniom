"""Owned copies of small numeric control/state buffers."""

import numpy as np


def copy_small_array(value, dtype=None):
    """Copy a small buffer without NumPy's array-to-array GIL handoff.

    NumPy 1.26 releases the GIL even when copying 29 joint values. With a
    busy ROS thread, reacquiring it can cost milliseconds. Constructing from
    Python scalars keeps these small copies together and still owns the data.
    Use ordinary NumPy copies for large arrays; this is a control-path helper.
    """
    array = np.asarray(value)
    return np.array(array.tolist(), dtype=array.dtype if dtype is None else dtype).reshape(array.shape)
