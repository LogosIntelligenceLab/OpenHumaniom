"""Validate the local inference assets of a completed robot Trainer checkpoint."""

import json
from pathlib import Path

from humaniom.contracts.artifacts import robot_checkpoint_files, rtc_prefix_batches, training_contract
from humaniom.contracts.humaniom_robot_state import validate_robot_clock
from humaniom.contracts.robot_identity import HUMANIOM_ROBOTS


def require_rtc_training(plan, config):
    """Reject non-RTC policies before loading an RTC-only robot profile."""
    bounds = plan.get("rtc")
    if plan.get("rtc_enabled") is not True or not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("The robot deployment profile requires an RTC-trained checkpoint")
    rtc_prefix_batches(
        config.get("rtc_training"), probability=plan.get("rtc_probability"), minimum=bounds[0],
        maximum=bounds[1], step=plan.get("steps"), require_trained=True,
    )
    validate_robot_clock(config["generator_config"])


def trainer_files(root: Path, task: str):
    """Check the Trainer receipt and return file names for the native policy."""
    receipt = json.loads((root / "verified.json").read_bytes())
    plan = json.loads((root / "plan.json").read_bytes())
    config = json.loads((root / "config.json").read_bytes())
    require_rtc_training(plan, config)
    step = receipt["step"]
    gen = config["generator_config"]
    if not (plan["task"] == task and type(step) is int and type(plan["steps"]) is int
            and step == plan["steps"] > 0 and type(plan["epochs"]) is int and plan["epochs"] > 0
            and plan["layout"] == gen["motion_action_layout"]
            and (plan["height"], plan["width"]) == (gen["video_height"], gen["video_width"])
            and (plan["state"], plan["action"]) == (gen["state_dim"], gen["action_dim"])):
        raise ValueError(f"Expected a matching final {task} Trainer checkpoint")
    if task in ("ACone", "Sharpa") and (
        plan.get("expert_channels") != [gen["action_dim"], 0] or gen.get("disable_motion_expert") is not True
    ):
        raise ValueError(f"{task} requires a manipulation-only checkpoint")
    files = robot_checkpoint_files(root, task, published=True)
    from humaniom.models.checkpointing.inspection import checkpoint_robot_identity

    if checkpoint_robot_identity(root) != HUMANIOM_ROBOTS[task]:
        raise ValueError("Unexpected policy identity")
    validate_receipt(plan, receipt)
    return files


def validate_receipt(plan, receipt):
    """Match every semantic setting, excluding only the launcher's derived fields."""
    contract = receipt.get("contract")
    if not isinstance(contract, dict):
        raise ValueError("Expected a structured Trainer receipt")
    inputs, root = contract.get("inputs"), contract.get("root")
    if (not isinstance(inputs, dict) or not inputs or not isinstance(root, str) or not root.strip()
            or type(receipt.get("step")) is not int or receipt["step"] != plan.get("steps")
            or contract != training_contract(plan, inputs, root)):
        raise ValueError("Deployment plan differs from the Trainer receipt")
