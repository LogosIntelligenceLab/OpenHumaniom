"""Run the official SIMPLE multi-task protocol in isolated simulator processes."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

from .amo_control import agent_profile, task_profiles


CONTROLLERS = {
    "amo": ("simple.cli.eval", "psi0", 0.9),
    "sonic": ("simple.cli.eval_decoupled_wbc", "psi0_decoupled_wbc", None),
}


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_resets(root: Path, count: int) -> list[dict]:
    """Return the selected initial scenes for comparison when resuming."""
    info_bytes = (root / "meta/info.json").read_bytes()
    episode_bytes = (root / "meta/episodes.jsonl").read_bytes()
    info = json.loads(info_bytes)
    episodes = [json.loads(line) for line in episode_bytes.splitlines() if line.strip()]
    if info["total_episodes"] != len(episodes) or len(episodes) < count:
        raise ValueError(f"requires {count} recorded resets; found {len(episodes)}")
    selected = episodes[:count]
    if [entry["episode_index"] for entry in selected] != list(range(count)):
        raise ValueError("Expected consecutive episode indices starting at zero")
    resets = [json.loads(entry["environment_config"]) for entry in selected]
    if any("dr_state_dict" not in reset for reset in resets):
        raise ValueError("Missing official environment reset state")
    return resets


def build_plan(config: dict, data_root: Path, *, smoke: bool = False, episodes: int | None = None) -> dict:
    """Validate every official reset dataset before starting any simulator."""
    if config["version"] != 1 or set(config["levels"]) != {0, 1, 2}:
        raise ValueError("Expected version 1 and exactly levels 0, 1, 2")
    if len(config["levels"]) != 3:
        raise ValueError("Duplicate evaluation levels are not allowed")
    if len(config["tasks"]) != 16:
        raise ValueError("The multi-task protocol requires 16 tasks")
    jobs, errors = [], []
    profiles = task_profiles(config)
    action_exec_horizon = config["action_exec_horizon"]
    if type(action_exec_horizon) is not int or not 1 <= action_exec_horizon <= 80:
        raise ValueError("action_exec_horizon must be an integer in [1, 80]")
    if episodes is None:
        episodes = config["episodes_per_task_level"]
    if type(episodes) is not int or episodes not in (10, 20):
        raise ValueError("Supported trial counts are 10 and 20")
    count = 1 if smoke else episodes
    for name, controller in config["tasks"].items():
        module, policy, criterion = CONTROLLERS[controller]
        task = f"G1Wholebody{name}-v0"
        for level in config["levels"]:
            candidates = [data_root / task / f"{prefix}{level}"
                          for prefix in ("level-", "dr-level-")]
            existing = [path for path in candidates if path.is_dir()]
            if len(existing) != 1:
                errors.append(f"{task}/level-{level}: expected one dataset, found {existing}")
                continue
            root = existing[0]
            try:
                validate_resets(root, count)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"{task}/level-{level}: {exc}")
                continue
            jobs.append(dict(task=task, level=level, controller=controller,
                             module=module, policy=policy, success_criteria=criterion,
                             data_dir=str(root.resolve()),
                             num_episodes=count))
            if name in profiles:
                jobs[-1]["amo_body_command"] = profiles[name]
    protocol = "SIMPLE-A.5-multitask-20" if count == 20 else "SIMPLE-published-resets-10"
    if profiles:
        protocol += "-amo-body-command-v1"
    return {"protocol": "smoke" if smoke else protocol,
            "action_exec_horizon": action_exec_horizon,
            "expected_trials": 48 * count, "jobs": jobs, "errors": errors}


def validate_stats(stats: dict, count: int) -> dict:
    expected = {f"episode_{index}" for index in range(count)}
    if set(stats) != expected or any(type(value) is not bool for value in stats.values()):
        raise ValueError("Official evaluator returned incomplete or malformed episode results")
    return {"episodes": stats, "successes": sum(stats.values()), "trials": count,
            "success_rate": sum(stats.values()) / count}


def run_worker(job_path: Path) -> None:
    """Import only one official simulator backend per process."""
    job = json.loads(job_path.read_text())
    if "resume_dir" in job:
        from .durable import run_resumable

        run_resumable(job)
        return
    from simple.evals.api import EvalConfig

    evaluator = importlib.import_module(job["module"])
    config = EvalConfig(
        env_id="simple/" + job["task"], policy=job["policy"],
        split="train", host=job["host"], port=job["port"],
        data_format="lerobot", data_dir=job["data_dir"],
        sim_mode="mujoco_isaac", headless=True,
        eval_dir=job["output"], num_episodes=job["num_episodes"],
        episode_start=0, num_workers=1, max_episode_steps=None,
        success_criteria=job["success_criteria"], save_video=True,
    )
    with agent_profile(job):
        result = evaluator.run_eval(config, show_progress=False)
    stats = {key: bool(value) for key, value in result.stats.items()}
    write_json(Path(job["output"]) / "result.json", validate_stats(stats, job["num_episodes"]))


def run_plan(plan: dict, args: argparse.Namespace) -> None:
    if plan["errors"]:
        raise ValueError("Reset preflight failed:\n" + "\n".join(plan["errors"]))
    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    with urlopen(f"http://{args.host}:{args.port}/health", timeout=10) as response:
        server = json.load(response)
    if server.get("protocol") != "humaniom.simple.action36.v1":
        raise ValueError("Expected the humaniom SIMPLE policy server")
    if server.get("action_exec_horizon") != plan["action_exec_horizon"]:
        raise ValueError("Server action execution horizon differs from the evaluation config")
    source = args.simple_root.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True)
    args.output.mkdir(parents=True)
    plan.update(server=server, simple_revision=revision, simple_dirty=bool(dirty))
    write_json(args.output / "plan.json", plan)
    env = dict(os.environ, SIMPLE_DISABLE_TUI="1", PYTHONDONTWRITEBYTECODE="1")
    repo = Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = os.pathsep.join([str(repo), str(source / "src"), env.get("PYTHONPATH", "")])
    results = []
    for job in plan["jobs"]:
        output = (args.output / job["task"] / f"level-{job['level']}").resolve()
        output.mkdir(parents=True)
        job = dict(job, output=str(output), host=args.host, port=args.port)
        write_json(output / "job.json", job)
        print(f"Evaluating {job['task']} level {job['level']}", flush=True)
        with (output / "launcher.log").open("w") as log:
            subprocess.run([args.simple_python, "-m", "tools.evaluation.simple", "worker",
                            "--job", str(output / "job.json")], cwd=source,
                           env=dict(env, TASK_NAME=job["task"]), stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        result = json.loads((output / "result.json").read_text())
        validate_stats(result["episodes"], job["num_episodes"])
        results.append(dict(task=job["task"], level=job["level"], **result))
        summary = {"protocol": plan["protocol"], "action_exec_horizon": plan["action_exec_horizon"],
                   "complete": len(results) == 48,
                   "results": results}
        if summary["complete"]:
            summary["level_mean_success_rate"] = {
                str(level): sum(row["success_rate"] for row in results if row["level"] == level) / 16
                for level in (0, 1, 2)}
        write_json(args.output / "summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "run"):
        child = sub.add_parser(command)
        child.add_argument("--config", type=Path, default=Path("configs/evaluation/simple16.yaml"))
        child.add_argument("--data-root", type=Path, required=True)
        child.add_argument("--smoke", action="store_true", help="One trial per task/level; not a benchmark score")
        child.add_argument("--episodes-per-task-level", type=int, choices=(10, 20),
                           help="Override the configured count per task and level (default config uses 10)")
        if command == "run":
            child.add_argument("--simple-root", type=Path, required=True)
            child.add_argument("--simple-python", default=sys.executable)
            child.add_argument("--output", type=Path, required=True)
            child.add_argument("--host", default="127.0.0.1")
            child.add_argument("--port", type=int, default=21000)
    worker = sub.add_parser("worker", help="Internal simulator subprocess entrypoint")
    worker.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "worker":
        run_worker(args.job)
        return
    import yaml

    plan = build_plan(yaml.safe_load(args.config.read_text()), args.data_root,
                      smoke=args.smoke, episodes=args.episodes_per_task_level)
    if args.command == "plan":
        print(json.dumps(plan, indent=2))
        if plan["errors"]:
            raise SystemExit(1)
    else:
        run_plan(plan, args)


if __name__ == "__main__":
    main()
