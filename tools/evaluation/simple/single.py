"""Prepare, run or summarize one humaniom SIMPLE policy across the three official levels."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import uuid

import yaml

from .__main__ import CONTROLLERS, validate_resets
from .amo_control import validate_profile
from .durable import read, save
from .elastic import load_manifest, manifest_identity, snapshot_code, summarize
from .node import interrupted, run_task
from .runtime import simulator_source
from .server import validate_checkpoint
from .xmove_input import XMovePolicy, single_task_stats

RECIPE = Path(__file__).resolve().parents[3] / "experiments/simple/humaniom-single/tasks.yaml"


def build_jobs(recipe, key, data_root):
    spec = recipe["tasks"][key]
    task, count = spec["repo_id"], recipe["episodes_per_level"]
    module, policy, _ = CONTROLLERS[spec["controller"]]
    jobs = []
    for level in range(3):
        root = data_root / task / f"dr-level-{level}"
        resets = validate_resets(root, count)
        job = dict(task=task, level=level, controller=spec["controller"], module=module,
                   policy=policy, success_criteria=spec["success_criteria"], sim_mode="mujoco_isaac",
                   data_dir=str(root.resolve()), num_episodes=count, reset_states=resets)
        for option in ("max_episode_steps", "trailing_episode_steps"):
            if option in spec:
                job[option] = spec[option]
        if job["controller"] == "amo":
            job["amo_body_command"] = validate_profile(recipe["amo_body_command"])
        jobs.append(job)
    return jobs


def prepare(args, recipe):
    spec = recipe["tasks"][args.task]
    run = args.run.resolve()
    checkpoint = args.checkpoint.resolve()
    simulator = args.simple_root.resolve()
    source = simulator_source(simulator, CONTROLLERS[spec["controller"]][0])
    # Resolving the Python symlink would bypass the simulator's virtual environment.
    simulator_python = (args.simulator_python or simulator / ".venv/bin/python").absolute()
    if not os.access(simulator_python, os.X_OK):
        raise FileNotFoundError(simulator_python)
    if read(checkpoint / "checkpoint_complete.json")["global_step"] != 10000:
        raise ValueError("This recipe requires a completed 10k single-task checkpoint")
    metadata = validate_checkpoint(checkpoint, native=True)
    if spec.get("xmove_input"):
        XMovePolicy(None, spec["repo_id"], checkpoint, metadata)
    else:
        single_task_stats(checkpoint, metadata, spec["repo_id"])
    for relative in ("unified_processor.json", "reasoner_processor"):
        if not (checkpoint / relative).exists():
            raise FileNotFoundError(checkpoint / relative)
    stat = (checkpoint / "model.safetensors").stat()
    jobs = build_jobs(recipe, args.task, args.data_root)
    code = snapshot_code(run)
    snapshot = code / "experiments/simple/humaniom-single/tasks.yaml"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_bytes(RECIPE.read_bytes())
    manifest = dict(protocol="SIMPLE-humaniom-single-10", single_task=args.task, jobs=jobs,
                    expected_trials=sum(job["num_episodes"] for job in jobs),
                    xmove_input=spec.get("xmove_input", False), action_exec_horizon=spec["action_exec_horizon"],
                    steps=recipe["denoising_steps"], seed=recipe["seed"], startup_timeout=900,
                    checkpoint=str(checkpoint), checkpoint_metadata=metadata,
                    weight_stat=dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns),
                    model_python=sys.executable,
                    simulator_python=str(simulator_python), **source)
    manifest["run_id"] = manifest_identity(manifest)
    save(run / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "run", "summary"):
        sub = commands.add_parser(command)
        sub.add_argument("--run", type=Path, required=True)
        if command == "run":
            sub.add_argument("--checkpoint", type=Path, help="Verify the prepared checkpoint path")
            sub.add_argument("--simple-root", type=Path, help="Verify the prepared simulator path")
        if command == "prepare":
            recipe = yaml.safe_load(RECIPE.read_text())
            sub.add_argument("--task", required=True, choices=list(recipe["tasks"]))
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--data-root", type=Path, required=True)
            sub.add_argument("--simple-root", type=Path, default=Path("../SIMPLE"),
                             help="Local SIMPLE checkout (default: ../SIMPLE)")
            sub.add_argument("--simulator-python", type=Path,
                             help="SIMPLE interpreter (default: <simple-root>/.venv/bin/python)")
    args = parser.parse_args()
    run = args.run.resolve()
    manifest = prepare(args, recipe) if args.command == "prepare" else load_manifest(run)
    if not manifest.get("single_task"):
        parser.error("Expected a SIMPLE single-task run")
    if args.command == "run":
        for field in ("checkpoint", "simple_root"):
            supplied = getattr(args, field)
            if supplied is not None and supplied.resolve() != Path(manifest[field]):
                parser.error(f"{field} differs from the prepared run. Use a new run directory.")
    result = summarize(run, manifest)
    if args.command == "run" and not result["complete"]:
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, interrupted)
        task = manifest["jobs"][0]["task"]
        attempt = uuid.uuid4().hex
        save(run / "attempts" / task / attempt / "intent.json", {"run_id": manifest["run_id"]})
        try:
            run_task(run, task, attempt)
        finally:
            result = summarize(run, manifest)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
