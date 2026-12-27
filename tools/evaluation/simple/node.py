"""Run one SIMPLE task on one allocated GPU, resuming committed episodes."""

import fcntl
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
from urllib.request import urlopen
import json

from .durable import completed, save
from .elastic import load_manifest, task_jobs
from .runtime import simulator_source


def stop(process) -> None:
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def interrupted(signum, frame):
    del frame
    raise SystemExit(128 + signum)


def check_inputs(manifest: dict, jobs: list[dict]) -> None:
    from .__main__ import validate_resets
    from .server import validate_checkpoint

    source = simulator_source(Path(manifest["simple_root"]), jobs[0]["module"])
    if any(manifest.get(key) != value for key, value in source.items()):
        raise ValueError("SIMPLE source differs or was not recorded. Prepare a new run.")
    for job in jobs:
        resets = validate_resets(Path(job["data_dir"]), job["num_episodes"])
        if resets != job.get("reset_states"):
            raise ValueError(f"Level {job['level']} reset metadata differs or was not recorded. Prepare a new run.")

    metadata = validate_checkpoint(Path(manifest["checkpoint"]), native=True)
    if metadata != manifest["checkpoint_metadata"]:
        raise ValueError("Checkpoint contract changed since preparation")
    stat = (Path(manifest["checkpoint"]) / "model.safetensors").stat()
    if {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns} != manifest["weight_stat"]:
        raise ValueError("Checkpoint weights changed since preparation")


def isolated_simulator_root(source: Path, output: Path) -> Path:
    """Keep relative SIMPLE video writes in the current evaluation attempt."""
    runtime = output / "runtime"
    runtime.mkdir()
    for child in source.iterdir():
        if child.name not in {"data", ".git"}:
            (runtime / child.name).symlink_to(child)
    data = runtime / "data"
    (data / "evals").mkdir(parents=True)
    if (source / "data").is_dir():
        for child in (source / "data").iterdir():
            if child.name != "evals":
                (data / child.name).symlink_to(child)
    return runtime


def run_task(run: Path, task: str, attempt: str) -> None:
    from .server import checkpoint_id

    manifest = load_manifest(run)
    jobs = task_jobs(manifest, task)
    if len(jobs) != 3:
        raise ValueError("Expected one task with three levels")
    folder = run / "attempts" / task / attempt
    if not (folder / "intent.json").exists():
        raise ValueError("Allocation has no durable submission intent")
    folder.mkdir(parents=True, exist_ok=True)
    server = worker = None
    with (folder.parent / ".task.lock").open("a") as lock:
        # A surviving old worker must release ownership before its replacement proceeds.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            check_inputs(manifest, jobs)
            import torch

            if torch.cuda.device_count() != 1:
                raise RuntimeError("Expected exactly one scheduler-visible GPU; use a one-GPU resource spec")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            env["PYTHONPATH"] = os.pathsep.join([str(run / "code"), str(Path(manifest["simple_root"]) / "src")])
            env["TASK_NAME"] = task
            env["SIMPLE_DISABLE_TUI"] = "1"
            env["NO_PROXY"] = "127.0.0.1,localhost," + env.get("NO_PROXY", "")
            env["no_proxy"] = env["NO_PROXY"]
            def heartbeat(phase):
                save(folder / "heartbeat.json", {"time": time.time(), "phase": phase, "task": task})

            with (folder / "server.log").open("a") as log:
                server = subprocess.Popen([
                    manifest["model_python"], "-B", "-m", "tools.evaluation.simple.server",
                    "--checkpoint", manifest["checkpoint"], "--training-checkpoint",
                    "--device", "cuda:0", "--steps", str(manifest["steps"]),
                    "--seed", str(manifest["seed"]), "--port", str(port),
                    "--action-exec-horizon", str(manifest["action_exec_horizon"]),
                    *(["--xmove-task", task] if manifest.get("xmove_input") else []),
                ], cwd=run / "code", env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + manifest["startup_timeout"]
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"Policy server exited with {server.returncode}; see server.log")
                heartbeat("loading_model")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                        health = json.load(response)
                    if health["checkpoint_id"] != checkpoint_id(Path(manifest["checkpoint"])):
                        raise ValueError("Unexpected model server on allocated port")
                    if health["action_exec_horizon"] != manifest["action_exec_horizon"]:
                        raise ValueError("Model server execution horizon differs from the prepared run")
                    save(folder / "server_metadata.json", health)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Policy server startup timed out")
                    time.sleep(2)
            for job in jobs:
                if len(completed(run, manifest["run_id"], job)) == job["num_episodes"]:
                    continue
                output = folder / f"level-{job['level']}"
                output.mkdir()
                spec = dict(job, run_id=manifest["run_id"], resume_dir=str(run),
                            attempt=attempt, output=str(output), host="127.0.0.1", port=port)
                save(output / "job.json", spec)
                worker_env = dict(env)
                cwd = Path(manifest["simple_root"])
                if manifest.get("single_task"):
                    cwd = isolated_simulator_root(cwd, output)
                if job.get("sim_mode") == "mujoco":
                    worker_env["MUJOCO_GL"] = "egl"
                    worker_env["PYOPENGL_PLATFORM"] = "egl"
                with (output / "simulator.log").open("w") as log:
                    worker = subprocess.Popen([
                        manifest["simulator_python"], "-B", "-m", "tools.evaluation.simple",
                        "worker", "--job", str(output / "job.json"),
                    ], cwd=cwd, env=worker_env, stdout=log,
                        stderr=subprocess.STDOUT, start_new_session=True)
                while worker.poll() is None:
                    heartbeat(f"level-{job['level']}")
                    if server.poll() is not None:
                        raise RuntimeError(f"Policy server exited with {server.returncode}")
                    time.sleep(2)
                if worker.returncode != 0:
                    raise RuntimeError(f"Official evaluator exited with {worker.returncode}; see {output}")
            save(folder / "complete.json", {"time": time.time(), "run_id": manifest["run_id"]})
        except Exception as exc:
            killed = any(process is not None and process.poll() in (-9, -15) for process in (server, worker))
            if not killed:
                save(folder / "error.json", {"time": time.time(), "error": str(exc)})
            raise
        finally:
            stop(worker)
            stop(server)
