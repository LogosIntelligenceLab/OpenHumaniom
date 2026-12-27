"""SIMPLE evaluation snapshots, manifest identity and resumable results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

from .durable import completed, read, save


def manifest_identity(manifest: dict) -> str:
    return hashlib.blake2s(json.dumps({key: value for key, value in manifest.items() if key != "run_id"},
                                     sort_keys=True).encode()).hexdigest()


def load_manifest(run: Path) -> dict:
    manifest = read(run / "manifest.json")
    if manifest["run_id"] != manifest_identity(manifest):
        raise ValueError("Prepared run manifest changed; create a new run instead of mixing results")
    return manifest


def task_jobs(manifest: dict, task: str) -> list[dict]:
    return [job for job in manifest["jobs"] if job["task"] == task]


def summarize(run: Path, manifest: dict) -> dict:
    results, done = [], []
    tasks = sorted({job["task"] for job in manifest["jobs"]})
    for task in tasks:
        task_complete = True
        for job in task_jobs(manifest, task):
            stats = completed(run, manifest["run_id"], job)
            finished = len(stats) == job["num_episodes"]
            task_complete &= finished
            results.append({"task": task, "level": job["level"], "completed": len(stats),
                            "expected": job["num_episodes"], "successes": sum(stats.values()),
                            "success_rate": sum(stats.values()) / len(stats) if stats else None,
                            "complete": finished})
        if task_complete:
            done.append(task)
    result = {"protocol": manifest["protocol"], "run_id": manifest["run_id"],
              "action_exec_horizon": manifest["action_exec_horizon"],
              "completed_tasks": done, "complete": len(done) == len(tasks), "results": results}
    if result["complete"]:
        result["level_mean_success_rate"] = {
            str(level): sum(row["success_rate"] for row in results if row["level"] == level) / len(tasks)
            for level in (0, 1, 2)}
    save(run / "summary.json", result)
    return result


def snapshot_code(run: Path) -> Path:
    root = Path(__file__).resolve().parents[3]
    run.mkdir(parents=True)
    code = run / "code"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for relative in ("humaniom", "deployment", "tools/evaluation/simple"):
        shutil.copytree(root / relative, code / relative, ignore=ignore)
    for relative in ("tools/__init__.py", "tools/evaluation/__init__.py",
                     "configs/inference/simple/unified_training_checkpoint.yaml"):
        target = code / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)
    return code
