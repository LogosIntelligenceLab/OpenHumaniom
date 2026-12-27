"""Run the official HUMANO suites sequentially against one Joint policy server."""

import argparse
import json
import os
from pathlib import Path
import shlex
from statistics import fmean
import subprocess

SUITES = ("basic", "advanced", "spatial", "object", "movement", "goal", "long", "condition")
CONDITIONS = ("id", "ood/background", "ood/camera", "ood/distractor", "ood/language",
              "ood/lighting", "ood/robot_initial", "ood/sensor_noise")


def suite_tasks(config):
    tasks = json.loads(config.read_text())["tasks"]
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError(f"Empty or duplicate task list in {config}")
    return tasks


def suite_commands(args):
    """Check each requested reset pool before starting a simulator process."""
    root = args.repo.resolve(strict=True)
    python = args.python.absolute() if args.python else root / ".venv/bin/python"
    if not python.is_file():
        raise FileNotFoundError(python)
    conditions = CONDITIONS if args.condition == "all" else (args.condition,)
    suites = SUITES if args.suite == "all" else (args.suite,)
    for condition in conditions:
        data = args.data_root.resolve() / condition
        for suite in suites:
            config = root / "configs/suites" / f"{suite}.json"
            for task in suite_tasks(config):
                info = data / suite / task / "meta/info.json"
                if not info.exists():
                    info = data / suite / f"{task}-v0" / "meta/info.json"
                if json.loads(info.read_text())["total_episodes"] != 25:
                    raise ValueError(f"Expected 25 evaluation resets in {info}")
            output = args.output.resolve() / condition / suite
            yield [str(python), "-m", "humano.cli.eval_suite", "--policy", "remote",
                   "--host", args.host, "--port", str(args.port), "--suite-config", str(config),
                   "--data-root", str(data), "--data-format", "lerobot", "--num-episodes", "25",
                   "--episode-start", "0", "--num-workers", "1", "--sim-mode", "mujoco_isaac",
                   "--wbc-controller", "sonic", "--hand-type", "dex3", "--seed", "42",
                   "--success-criteria", "0.9", "--headless", "--save-video", "--eval-dir", str(output),
                   *(["--resume"] if args.resume else [])]


def summarize(repo, output, condition):
    """Score complete Joint runs by task and report the separate ID suite mean."""
    scores = {}
    for name in CONDITIONS if condition == "all" else (condition,):
        suites = {}
        task_rates = []
        for suite in SUITES:
            tasks = suite_tasks(repo / "configs/suites" / f"{suite}.json")
            folder = output / name / suite
            health = json.loads((folder / "evaluation_health.json").read_text())
            summary = json.loads((folder / "summary.json").read_text())
            rows = summary["tasks"]
            if (health["is_complete"] is not True or type(health.get("completed_episodes")) is not int
                    or health["completed_episodes"] != 25 * len(tasks)
                    or summary["suite"] != suite or summary["failed_tasks"]
                    or sorted(row["task"] for row in rows) != sorted(tasks)
                    or any(row["status"] != "completed" or type(row.get("episodes")) is not int
                           or row["episodes"] != 25 or type(row.get("successful_episodes")) is not int
                           or not 0 <= row["successful_episodes"] <= 25 for row in rows)):
                raise ValueError(f"Incomplete or inconsistent HUMANO results in {folder}")
            rates = [row["successful_episodes"] / 25 for row in rows]
            suites[suite] = fmean(rates)
            task_rates.extend(rates)
        scores[name] = {"suites": suites, "success_rate": fmean(task_rates)}
        if name == "id":
            scores[name]["suite_average"] = fmean(suites.values())
    if condition == "all":
        scores["HUMANO-Plus"] = {"success_rate": fmean(scores[name]["success_rate"] for name in CONDITIONS[1:])}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Official HUMANO checkout")
    parser.add_argument("--data-root", type=Path, default=Path("datasets/humano/eval"),
                        help="Evaluation directory containing id/ and ood/")
    parser.add_argument("--python", type=Path, help="Simulator Python (default: HUMANO .venv)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="id")
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=22085)
    parser.add_argument("--resume", action="store_true", help="Resume the same evaluation via HUMANO")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summarize", action="store_true", help="Compute task-weighted Joint scores for all eight suites")
    mode.add_argument("--dry-run", action="store_true", help="Check metadata and print commands only")
    args = parser.parse_args()
    if args.summarize:
        if args.suite != "all" or args.resume:
            parser.error("--summarize requires all suites and cannot resume an evaluation")
        print(json.dumps(summarize(args.repo, args.output, args.condition), indent=2))
        return
    commands = list(suite_commands(args))
    env = dict(os.environ, HUMANO_EVAL_INSTRUCTION_SOURCE="data", HUMANO_SONIC_MODE="native",
               HUMANO_SONIC_PROVIDER="cpu")
    for command in commands:
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=args.repo, env=env, check=True)


if __name__ == "__main__":
    main()
