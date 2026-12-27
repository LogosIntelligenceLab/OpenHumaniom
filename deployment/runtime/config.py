"""Load a dual-arm policy server without device or station settings."""

from pathlib import Path

import yaml

CAMERAS = ("head", "wrist_l", "wrist_r")
LAYOUT = "acone_raw30_quat_wxyz_absolute"
PROFILES = {
    "acone": (LAYOUT, "acone_tcp14", 6),
    "ur_sharpa": ("ur_sharpa_tcp12_hands44_absolute", "sharpa_humaniom", 12),
}


def load_config(path, task):
    from humaniom.contracts.robot_identity import HUMANIOM_ROBOTS
    from .checkpoint import TASKS

    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or set(config) != {"tasks", "launch", "robot", "workflow", "models"}:
        raise ValueError("Expected a standalone server profile")
    robot, workflow, launch = config["robot"], config["workflow"], config["launch"]
    key = robot["key"]
    if key not in PROFILES:
        raise ValueError(f"Unknown policy server: {key}")
    layout, loader, prefix = PROFILES[key]
    if (robot != dict(key=key, layout=layout, fps=30, execution_steps=48)
            or type(robot["fps"]) is not int or type(robot["execution_steps"]) is not int):
        raise ValueError("Unexpected robot layout, rate or horizon")
    if (set(launch) != {"gpu", "port"} or type(launch["gpu"]) is not int or launch["gpu"] < 0
            or type(launch["port"]) is not int or not 0 < launch["port"] <= 65535):
        raise ValueError("Expected a GPU index and TCP port")
    age = workflow["rtc_max_observation_age_s"]
    if (set(workflow) != {"rtc", "rtc_mode", "rtc_prefix_steps", "rtc_max_observation_age_s"}
            or workflow["rtc"] is not True or workflow["rtc_mode"] != "continuous"
            or type(workflow["rtc_prefix_steps"]) is not int or workflow["rtc_prefix_steps"] != prefix
            or type(age) not in (int, float) or not 0 < age < float("inf")):
        raise ValueError(f"Expected continuous RTC with {prefix} committed steps and a finite age limit")
    model = config["models"]["unified_native"]
    expected = {"loader", "native_robot", "dataset_mlp_name", "horizon", "denoise_steps", "seed",
                "cpu_threads", "prepared_observations", "rtc_supported", "warmup_in_handler"}
    expected.add("acone_tcp_urdf" if key == "acone" else "ur_sharpa_control_variant")
    if (set(config["models"]) != {"unified_native"} or set(model) != expected
            or model["loader"] != f"humaniom.serve.loaders.{loader}:load"
            or model["native_robot"] != (HUMANIOM_ROBOTS["ACone"] if key == "acone" else "ur_sharpa")
            or model["dataset_mlp_name"] != TASKS[key] or model["horizon"] != 48
            or model["denoise_steps"] != 2 or any(type(model[k]) is not int for k in ("seed", "horizon", "denoise_steps"))
            or type(model["cpu_threads"]) is not int or model["cpu_threads"] < 1
            or any(model[k] is not True for k in ("prepared_observations", "rtc_supported", "warmup_in_handler"))
            or (key == "ur_sharpa" and model["ur_sharpa_control_variant"] != "c")):
        raise ValueError(f"Invalid {key} server model profile")
    tasks = config.pop("tasks")
    if not isinstance(tasks, dict) or task not in tasks or not isinstance(tasks[task], str) or not tasks[task].strip():
        raise ValueError(f"Unknown or empty {key} task: {task}")
    robot["warmup_prompt"] = model["task_prompt"] = tasks[task]
    return config
