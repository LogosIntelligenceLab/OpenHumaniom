"""Validate the field layout of prepared G1 reference48/state92 sources."""

from .unitree_g1_joints import BODY29, HAND6


PROFILE = "unitree_g1_compact_native_v1"
RECOVERED_PROFILE = "unitree_g1_compact_recovered_feedback_v1"
RECOVERED_REPORT = "g1_recorded_feedback92_v1"
REPORT_SCHEMAS = ("g1_compact_v1", RECOVERED_REPORT)
LAYOUT = "unitree_g1_compact_reference48"
ACTION_NAMES = ["q." + joint for joint in BODY29] + ["root." + axis for axis in ("x", "y", "z", "qw", "qx", "qy", "qz")] + [
    f"q.{side}_{joint}" for side in ("left", "right") for joint in HAND6]
STATE_NAMES = [prefix + joint for prefix in ("q.", "dq.") for joint in BODY29] + [
    "root." + axis for axis in ("qw", "qx", "qy", "qz")] + [
    prefix + axis for prefix in ("ang_vel.", "gravity.") for axis in "xyz"] + [
    f"{prefix}.{side}_{joint}" for side in ("left", "right") for prefix in ("q", "dq") for joint in HAND6]


def profile(report):
    """Keep recovered feedback explicitly distinct from producer-native state92."""
    schema = report.get("schema")
    if schema not in REPORT_SCHEMAS:
        raise ValueError("Unreviewed compact source report schema")
    return RECOVERED_PROFILE if schema == RECOVERED_REPORT else PROFILE
