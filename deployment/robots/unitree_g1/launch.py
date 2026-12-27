"""Same-host G1 model server process ownership."""

from contextlib import contextmanager
from pathlib import Path
import subprocess
import shutil
import tempfile
import time

from deployment.model_server.native_service import NativeClient


@contextmanager
def owned_model_process(args, config):
    """Own one model process, without occupying its single-client connection."""
    from .application import ROOT, absolute, worker_environment, task_arguments
    spec = config["models"][args.backend]
    command = [str(absolute(spec["python"])), "-B", "-m", "deployment", "g1", "server",
               args.backend, "--config", str(absolute(args.config)), "--device", args.device,
               "--port", str(args.port), "--gpu", args.gpu]
    command += task_arguments(args)
    if getattr(args, "robot_ssh", None) or getattr(args, "publish_client_identity", False):
        command.append("--publish-client-identity")
    for item in args.set:
        command += ["--set", item]
    with tempfile.TemporaryDirectory(prefix="g1-server-") as directory:
        log_path = Path(directory) / "server.log"
        with log_path.open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT,
                env=worker_environment(spec["source_paths"], args.gpu), stdout=log, stderr=log,
                start_new_session=True)
            try:
                deadline = time.monotonic() + 900
                while "NATIVE_READY " not in log_path.read_text(errors="replace"):
                    if process.poll() is not None:
                        raise RuntimeError(f"Owned model server exited:\n{log_path.read_text(errors='replace')[-6000:]}")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Owned model server readiness timed out")
                    time.sleep(.2)
                if process.poll() is not None:
                    raise RuntimeError("Owned model server exited after readiness")
                yield process
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(10)
                if not getattr(args, 'execute', False):
                    try:
                        retained = ROOT / 'runs/inference/unitree_g1/server_logs'
                        retained.mkdir(parents=True, exist_ok=True)
                        retained = retained / (args.backend + '-' + str(time.time_ns()) + '.log')
                        shutil.copy2(log_path, retained)
                        print('G1_SERVER_LOG ' + str(retained), flush=True)
                    except OSError as error:
                        print('G1_SERVER_LOG_UNAVAILABLE ' + str(error), flush=True)


@contextmanager
def owned_server(args, config, request_timeout_s=None):
    """Use a verified external model or own a same-host child, explicitly."""
    timeout = config["max_response_age_s"] if request_timeout_s is None else request_timeout_s
    playback_config = config.get("online", {}) if 'online' in config else config
    sequential = playback_config.get("chunk_mode", "replan") in ("sequential", "rtc")
    if getattr(args, "client_contract", None):
        from .remote import external_policy
        with external_policy(args, config, timeout) as client:
            if sequential:
                client.inference_timeout = None
            yield client
        return
    with owned_model_process(args, config):
        with NativeClient("127.0.0.1", args.port, timeout=timeout) as client:
            if sequential:
                client.inference_timeout = None
            yield client
