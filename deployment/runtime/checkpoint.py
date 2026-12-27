"""Validate arm checkpoints and pin the G1 model for the two-machine packager."""

import argparse
import json
from pathlib import Path

import yaml

from humaniom.serve.robot_checkpoint import trainer_files

TASKS = {"acone": "ACone", "ur_sharpa": "Sharpa", "g1": "G1"}


def local_path(name):
    path = Path(name).expanduser().resolve(strict=True)
    if "\n" in str(path) or "\r" in str(path):
        raise ValueError("Deployment paths must be single-line")
    return path


def register(robot, checkpoint, output):
    """Write the selected paths. Never change the training output."""
    root = local_path(checkpoint)
    if output.resolve().is_relative_to(root):
        raise ValueError("Keep the deployment selection outside the checkpoint")
    if robot != "g1":
        raise ValueError("Only G1 uses a deployment selection file")
    trainer_files(root, TASKS[robot])
    selection = dict(robot=robot, checkpoint=str(root))
    with output.open("x") as stream:
        yaml.safe_dump(selection, stream, sort_keys=False)


def selection(path, robot):
    data = yaml.safe_load(path.read_text())
    fields = {"robot", "checkpoint"}
    if (not isinstance(data, dict) or set(data) != fields or data["robot"] != robot
            or not Path(data["checkpoint"]).is_absolute()):
        raise ValueError(f"Expected a pinned {robot} checkpoint configuration")
    return data


def validate_arm(root, robot, prompt):
    trainer_files(root, TASKS[robot])
    if robot == "acone":
        from humaniom.serve.loaders.acone_tcp14 import validate
    else:
        from humaniom.serve.loaders.sharpa_humaniom import validate
    mean, std = validate(root)
    policy = json.loads((root / "humaniom_inference.json").read_bytes())
    if (policy["layout"] != json.loads((root / "plan.json").read_bytes())["layout"]
            or policy["mean"] != mean.tolist() or policy["std"] != std.tolist()):
        raise ValueError("Inference profile or normalization differs from the robot loader")
    if not isinstance(policy["prompts"], list) or not all(isinstance(p, str) for p in policy["prompts"]):
        raise ValueError("Expected a list of training prompts")
    if prompt not in policy["prompts"]:
        raise ValueError("Task prompt is absent from this checkpoint")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=["g1"])
    parser.add_argument("--checkpoint", required=True, type=Path, help="Final Trainer directory")
    parser.add_argument("--output", required=True, type=Path, help="New local deployment YAML")
    args = parser.parse_args(argv)
    try:
        register(args.robot, args.checkpoint, args.output)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
