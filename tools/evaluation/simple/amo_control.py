"""Keep AMO body commands separate from predicted waist joint targets."""

from contextlib import contextmanager
import importlib
import math


def _rpy(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 3 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        raise ValueError("AMO body RPY must contain three finite numbers")
    return [float(v) for v in value]


def validate_profile(profile):
    if (not isinstance(profile, dict) or
            set(profile) != {"version", "body_rpy", "initial_rpy"} or
            type(profile["version"]) is not int or profile["version"] != 1):
        raise ValueError("Expected AMO body-command profile version 1")
    return dict(version=1, body_rpy=_rpy(profile["body_rpy"]),
                initial_rpy=_rpy(profile["initial_rpy"]))


def task_profiles(config):
    """Resolve explicit per-task initialization without changing legacy plans."""
    if "amo_body_command" not in config:
        return {}
    settings = config["amo_body_command"]
    expected = {name for name, controller in config["tasks"].items() if controller == "amo"}
    if (set(settings) != {"version", "body_rpy", "initial_rpy_by_task"} or
            set(settings["initial_rpy_by_task"]) != expected):
        raise ValueError("AMO initialization must specify exactly the AMO task set")
    return {name: validate_profile(dict(version=settings["version"],
                                       body_rpy=settings["body_rpy"], initial_rpy=initial))
            for name, initial in settings["initial_rpy_by_task"].items()}


def make_agent_class(base, profile):
    """Adapt only body commands; retain the official queue and state feedback."""
    import numpy as np

    profile = validate_profile(profile)

    class BodyCommandAgent(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._last_cmd_torso_rpyh = np.array([*profile["initial_rpy"], 0.75], dtype=np.float32)

        def reset(self):
            super().reset()
            self._last_cmd_torso_rpyh = np.array([*profile["initial_rpy"], 0.75], dtype=np.float32)

        def queue_action(self, action_cmd):
            if action_cmd.type != "eval_move_actuators":
                raise ValueError("AMO body-command adapter expects eval_move_actuators")
            command = list(action_cmd["action_command"])
            if len(command) != 8:
                raise ValueError("Expected the official eight-entry AMO command")
            # Waist targets remain in waist_qpos. The AMO adapter consumes body YPR.
            command[4:7] = profile["body_rpy"][::-1]
            action_cmd = action_cmd.copy()
            action_cmd.parameters["action_command"] = command
            super().queue_action(action_cmd)

    return BodyCommandAgent


@contextmanager
def agent_profile(job):
    """Scope the official agent override to one single-process evaluator call."""
    if "amo_body_command" not in job:
        yield
        return
    if (job.get("controller"), job.get("module"), job.get("policy")) != (
            "amo", "simple.cli.eval", "psi0"):
        raise ValueError("AMO body-command profile cannot be applied to another controller")
    profile = validate_profile(job["amo_body_command"])
    module = importlib.import_module("simple.baselines.psi0")
    original = module.Psi0Agent
    module.Psi0Agent = make_agent_class(original, profile)
    print(f"AMO body-command profile: {profile}", flush=True)
    try:
        yield
    finally:
        module.Psi0Agent = original
