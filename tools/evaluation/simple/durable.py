"""Durable episode commits for preemptible official SIMPLE evaluation."""

import inspect
import json
import os
from pathlib import Path
import tempfile

from .amo_control import agent_profile


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def episode_path(run: Path, task: str, level: int, episode: int) -> Path:
    return run / "results" / task / f"level-{level}" / f"episode-{episode:04d}.json"


def completed(run: Path, identity: str, job: dict) -> dict:
    stats = {}
    for index in range(job["num_episodes"]):
        path = episode_path(run, job["task"], job["level"], index)
        if not path.exists():
            continue
        record = read(path)
        if (record["run_id"], record["task"], record["level"], record["episode"]) != (
            identity, job["task"], job["level"], index
        ) or type(record["success"]) is not bool:
            raise ValueError(f"Incompatible episode commit: {path}")
        stats[f"episode_{index}"] = record["success"]
    return stats


class EpisodeCommitter:
    """Convert the official cumulative success counter to durable episode results."""

    def __init__(self, job: dict, start: int):
        self.job = job
        self.start = start
        self.count = 0
        self.successes = 0

    def __call__(self, event: dict) -> None:
        if event["event"] != "episode_end":
            return
        index = self.start + self.count
        successes = int(event["successes"])
        delta = successes - self.successes
        if (event["episode"] != f"episode_{index}" or
                int(event["completed_episodes"]) != self.count + 1 or delta not in (0, 1)):
            raise ValueError("Official evaluator progress contract changed")
        path = episode_path(Path(self.job["resume_dir"]), self.job["task"], self.job["level"], index)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite a committed episode: {path}")
        save(path, {"run_id": self.job["run_id"], "task": self.job["task"],
                    "level": self.job["level"], "episode": index,
                    "success": bool(delta), "attempt": self.job["attempt"],
                    "steps": event["step"], "episode_seconds": event["episode_seconds"]})
        self.count += 1
        self.successes = successes


def run_resumable(job: dict) -> None:
    import importlib

    root = Path(job["resume_dir"])
    stats = completed(root, job["run_id"], job)
    start = len(stats)
    if set(stats) != {f"episode_{index}" for index in range(start)}:
        raise ValueError("Episode commits are not a contiguous prefix; refusing to guess resume position")
    if start == job["num_episodes"]:
        return
    evaluator = importlib.import_module(job["module"])
    callback = EpisodeCommitter(job, start)
    options = {}
    if "trailing_episode_steps" in job:
        parameters = inspect.signature(evaluator._run_eval_worker).parameters
        if "trailing_episode_steps" in parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        ):
            options["trailing_episode_steps"] = job["trailing_episode_steps"]
        elif job["trailing_episode_steps"] != 0:
            raise ValueError("This SIMPLE evaluator cannot append post-episode steps")
    # The launcher verifies the prepared SIMPLE source before starting the worker.
    with agent_profile(job):
        result = evaluator._run_eval_worker(
            env_id="simple/" + job["task"], policy=job["policy"], split="train",
            host=job["host"], port=job["port"], data_format="lerobot",
            data_dir=job["data_dir"], sim_mode=job.get("sim_mode", "mujoco_isaac"), headless=True,
            eval_dir=job["output"], num_episodes=job["num_episodes"] - start,
            episode_start=start, num_workers=1, max_episode_steps=job.get("max_episode_steps"),
            success_criteria=job["success_criteria"], save_video=True,
            progress_reporter=callback,
            **options,
        )
    committed = completed(root, job["run_id"], job)
    if len(committed) != job["num_episodes"] or any(
        committed[key] != bool(value) for key, value in result.items()
    ):
        raise ValueError("Official results disagree with durable episode commits")
