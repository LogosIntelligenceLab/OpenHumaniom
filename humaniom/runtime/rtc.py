"""Task-neutral validation for committed physical action prefixes."""

import numpy as np

TRAINED_PREFIX_SAMPLERS = {"training_flow", "clean_action_prefix_v1"}


def rtc_request(value, horizon, support, *, action_dim):
    """Validate a committed prefix in physical action units, not model units."""
    if not support or not support.get("trained") or support.get("sampler") not in TRAINED_PREFIX_SAMPLERS:
        raise ValueError("Checkpoint does not support training-time RTC")
    timed = bool(support.get("physical_time"))
    keys = {"prefix", "action_times_ns"} if timed else {"prefix"}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError("RTC request requires a committed prefix and its declared time contract")
    prefix = np.asarray(value["prefix"], dtype=np.float32)
    minimum = max(1, support.get("min_prefix_steps", 1))
    if (prefix.ndim != 2 or prefix.shape[1] != action_dim
            or not minimum <= len(prefix) <= min(support["max_prefix_steps"], horizon - 1)
            or not np.isfinite(prefix).all()):
        raise ValueError("Invalid RTC prefix shape, length or values")
    result = {"prefix": prefix.copy()}
    if timed:
        times = np.asarray(value["action_times_ns"])
        if (times.dtype != np.int64 or times.shape != (horizon,) or (times < 0).any()
                or (np.diff(times) <= 0).any()):
            raise ValueError("RTC action schedule requires increasing int64 physical timestamps")
        result["action_times_ns"] = times.copy()
    return result


def rtc_settings(settings, metadata, execution_steps):
    """Reject an unsupported RTC schedule before hardware is initialized."""
    if not settings.get("rtc", False):
        if settings.get("rtc_mode", "chunk") == "continuous":
            raise ValueError("Continuous scheduling requires RTC")
        return 0
    support = metadata.get("rtc_support")
    prefix = settings.get("rtc_prefix_steps", 7)
    minimum = max(1, support.get("min_prefix_steps", 1)) if support else 1
    if (not support or not support.get("trained") or support.get("sampler") not in TRAINED_PREFIX_SAMPLERS
            or type(prefix) is not int or not minimum <= prefix <= support["max_prefix_steps"]
            or prefix >= min(execution_steps, metadata["horizon"])):
        raise ValueError("RTC schedule exceeds the checkpoint's trained prefix/execution budget")
    if settings.get("rtc_mode", "chunk") == "continuous":
        if not metadata.get("observation_stream"):
            raise ValueError("Continuous RTC requires an observation-stream server")
        if execution_steps > metadata["horizon"]:
            raise ValueError("Continuous RTC execution steps exceed the model horizon")
    return prefix
