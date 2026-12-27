"""Compute real-robot LeRobot v2.1 statistics and the expected training step count."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from humaniom.data.sources.lerobot.robot_v21 import adapter, steps_for_groups
from humaniom.tasks.joint_vlm_video_action.humaniom.launch import resolve
from humaniom.training.config.training import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Robot training YAML")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Training override")
    parser.add_argument("--output", required=True, type=Path, help="New JSON file for state and action statistics")
    args = parser.parse_args()
    output = args.output
    if output.exists() or output.is_symlink():
        parser.error(f"Output already exists: {output}")
    config = load_config(args.config, args.set)
    if config["data"].get("format") != "prepared_robot":
        parser.error("Expected a real-robot training configuration")
    recipe, _ = resolve(config)
    data = recipe["data"]
    if data["reader"] != "lerobot_v21":
        parser.error("Select a real-robot LeRobot v2.1 manifest with --set data.manifest=...")
    root = Path(config["data"]["root"]) / data["root"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        cache = Path(tmp)
        counts = adapter(data["task"]).prepare(root, data, cache)
        episodes = json.loads((cache / "episodes.json").read_text())
        frames = sum(row["n"] for row in episodes)
        steps = steps_for_groups(counts.values(), recipe["batch"], recipe["epochs"])
        output.hardlink_to(cache / "norm.json")
    if recipe["warmup"] > steps:
        print(
            f"Warning: optimizer.warmup_steps={recipe['warmup']} exceeds {steps} total updates. "
            "Reduce it in the training YAML before launching.",
            file=sys.stderr,
        )
    print(
        json.dumps(
            {
                "output": str(output),
                "train_episodes": len(episodes),
                "train_frames": frames,
                "train_anchors": sum(counts.values()),
                "max_steps": steps,
                "warmup_steps": recipe["warmup"],
            }
        )
    )


if __name__ == "__main__":
    main()
