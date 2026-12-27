"""Worker-local subprocess isolation for lazy video decoding."""

from __future__ import annotations

import atexit
import json
import os
import pickle
import random
import select
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from humaniom.utils.env import get_project_env


_MESSAGE_HEADER = struct.Struct(">Q")
_CLIENTS: dict[tuple[int, str], "LazyDecodeSubprocessClient"] = {}


def _worker_log_context() -> tuple[str, str]:
    rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or "?"
    try:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = str(worker_info.id) if worker_info is not None else "main"
    except Exception:
        worker_id = "main"
    return str(rank), worker_id



def _isolate_cuda_decoder_environment(env: dict[str, str]) -> None:
    """Expose only this rank's device to the standalone CUDA decoder."""
    device = env.get("HUMANIOM_LAZY_DECORD_DEVICE", env.get("LAZY_DECORD_DEVICE", "cpu"))
    nvcodec = env.get("HUMANIOM_RENDERED_VIDEO_BACKEND", "").lower() == "nvcodec"
    if device.lower() != "cuda" and not nvcodec:
        return
    visible = [item.strip() for item in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if item.strip()]
    local_rank = int(env.get("LOCAL_RANK", "0"))
    if local_rank < 0 or (len(visible) > 1 and local_rank >= len(visible)) or visible == ["-1"]:
        raise ValueError("CUDA decoder LOCAL_RANK does not select a visible GPU")
    selected = visible[0] if len(visible) == 1 else visible[local_rank] if visible else str(local_rank)
    env["CUDA_VISIBLE_DEVICES"] = selected
    # This changes only the helper's copied environment, never the trainer.
    env["LOCAL_RANK"] = "0"


class LazyDecodeSubprocessClient:
    """Persistent helper that can be killed when native decode gets stuck."""

    def __init__(self, *, worker_script: Path, ipc_timeout_s: float) -> None:
        self.worker_script = Path(worker_script)
        self.ipc_timeout_s = max(float(ipc_timeout_s), 1.0)
        self.base_max_requests = max(
            int(get_project_env("LAZY_DECODE_PROCESS_MAX_REQUESTS", "0") or 0),
            0,
        )
        self.max_requests_jitter = max(
            int(get_project_env("LAZY_DECODE_PROCESS_MAX_REQUESTS_JITTER", "0") or 0),
            0,
        )
        self.max_requests = self._sample_max_requests()
        self.request_count = 0
        self.process: subprocess.Popen[bytes] | None = None

    def _sample_max_requests(self) -> int:
        if self.base_max_requests <= 0:
            return 0
        if self.max_requests_jitter <= 0:
            return int(self.base_max_requests)
        jitter = random.randint(-self.max_requests_jitter, self.max_requests_jitter)
        return max(int(self.base_max_requests) + int(jitter), 1)

    @property
    def pid(self) -> int | None:
        process = self.process
        if process is None or process.poll() is not None:
            return None
        return int(process.pid)

    def close(self) -> None:
        process = self.process
        self.process = None
        if process is None:
            return
        try:
            if process.stdin is not None and process.poll() is None:
                self._write_message({"cmd": "close"}, process=process)
        except Exception:
            pass
        try:
            process.wait(timeout=0.5)
        except Exception:
            self._kill_process(process, reason="close_timeout")
        else:
            self._close_streams(process)

    def restart(self, *, reason: str) -> None:
        process = self.process
        self.process = None
        if process is not None:
            self._kill_process(process, reason=reason)

    def decode(self, request: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        retries = max(0, int(get_project_env("LAZY_DECODE_REQUEST_RETRIES", "0") or 0))
        initialization_budget = max(0.0, float(
            get_project_env("LAZY_DECODE_INITIALIZATION_TIMEOUT", "0") or 0))
        initialization_deadline = time.monotonic() + initialization_budget
        for attempt in range(retries + 1):
            try:
                response = self._decode_once(request, timeout_s=timeout_s)
                while (response.get("status") == "initializing"
                       and response.get("phase") == "import_queue"):
                    remaining = initialization_deadline - time.monotonic()
                    if remaining <= 0:
                        response = dict(response, status="err")
                        if initialization_budget > 0:
                            self._log("initialization_timeout", budget_s=f"{initialization_budget:.1f}",
                                video_path=str(request.get("video_path", "")),
                                request_json=json.dumps(request, separators=(",", ":"), default=str))
                            response.update(exc_type="DecoderInitializationTimeout",
                                message=(f"decoder import admission exceeded {initialization_budget:.1f}s "
                                         f"backend={request.get('backend', 'decord')}: "
                                         f"{response.get('message', '')}"))
                        break
                    self._log("wait_initialization", remaining_s=f"{remaining:.1f}",
                        budget_s=f"{initialization_budget:.1f}",
                        video_path=str(request.get("video_path", "")),
                        backend=str(request.get("backend", "decord")))
                    response = self._decode_once(request, timeout_s=timeout_s)
            except TimeoutError:
                if attempt >= retries:
                    raise
                reason = "timeout"
            else:
                if attempt and response.get("status") == "ok":
                    self._log("recovered_exact_request", retries=str(attempt),
                        video_path=str(request.get("video_path", "")))
                if (response.get("status") != "err"
                    or response.get("exc_type") != "TransientDecordPressureError"
                    or attempt >= retries):
                    return response
                reason = "node_pressure"
            self._log("retry_exact_request", retry=f"{attempt+1}/{retries}",
                reason=reason, video_path=str(request.get("video_path", "")),
                request_json=json.dumps(request, separators=(",", ":"), default=str))

    def _decode_once(self, request: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        self._ensure_started()
        try:
            self._write_message(request)
            response = self._read_message(timeout_s=max(float(timeout_s), 0.1))
        except Exception as exc:
            self.restart(reason=f"protocol_{type(exc).__name__}")
            raise
        if response is None:
            self._log(
                "timeout",
                timeout_s=f"{float(timeout_s):.1f}",
                pid=str(self.pid),
                video_path=str(request.get("video_path", "")),
                request_json=json.dumps(request, separators=(",", ":"), default=str),
            )
            self.restart(reason="timeout")
            raise TimeoutError(
                f"decode subprocess timed out after {float(timeout_s):.1f}s"
            )
        self.request_count += 1
        if self.max_requests > 0 and self.request_count >= self.max_requests:
            self.restart(reason=f"max_requests_{self.request_count}")
        return response

    def _ensure_started(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        self.request_count = 0
        self.max_requests = self._sample_max_requests()
        env = os.environ.copy()
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        _isolate_cuda_decoder_environment(env)
        # Filename-launched workers must use the caller's package search path.
        env["PYTHONPATH"] = os.pathsep.join(str(Path(path or os.getcwd()).resolve()) for path in sys.path)
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(self.worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            env=env,
            bufsize=0,
            start_new_session=True,
        )
        self._log(
            "start",
            pid=str(self.process.pid),
            ipc_timeout_s=f"{self.ipc_timeout_s:.1f}",
            max_requests=str(self.max_requests),
        )

    def _write_message(
        self,
        message: dict[str, Any],
        *,
        process: subprocess.Popen[bytes] | None = None,
    ) -> None:
        process = self.process if process is None else process
        if process is None or process.stdin is None or process.poll() is not None:
            raise RuntimeError("decode subprocess is not running")
        payload = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
        process.stdin.write(_MESSAGE_HEADER.pack(len(payload)))
        process.stdin.write(payload)
        process.stdin.flush()

    @staticmethod
    def _read_exact(fd: int, nbytes: int, *, deadline: float) -> bytes | None:
        chunks: list[bytes] = []
        remaining = int(nbytes)
        while remaining > 0:
            timeout = max(float(deadline - time.monotonic()), 0.0)
            if timeout <= 0.0:
                return None
            ready, _, _ = select.select([fd], [], [], timeout)
            if not ready:
                return None
            chunk = os.read(fd, remaining)
            if not chunk:
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _read_message(self, *, timeout_s: float) -> dict[str, Any] | None:
        process = self.process
        if process is None or process.stdout is None:
            return None
        fd = process.stdout.fileno()
        header = self._read_exact(
            fd,
            _MESSAGE_HEADER.size,
            deadline=time.monotonic() + max(float(timeout_s), 0.1),
        )
        if header is None:
            return None
        (size,) = _MESSAGE_HEADER.unpack(header)
        if size <= 0:
            return None
        payload = self._read_exact(
            fd,
            int(size),
            deadline=time.monotonic() + self.ipc_timeout_s,
        )
        if payload is None:
            return None
        response = pickle.loads(payload)
        if not isinstance(response, dict):
            raise TypeError(
                f"decode subprocess returned {type(response).__name__}, expected dict"
            )
        return response

    @staticmethod
    def response_tensor(response: dict[str, Any]) -> torch.Tensor:
        dtype = np.dtype(str(response.get("dtype", "uint8")))
        shape = tuple(int(value) for value in response["shape"])
        array = np.frombuffer(response["data"], dtype=dtype).reshape(shape).copy()
        return torch.from_numpy(array)

    @staticmethod
    def _kill_process(process: subprocess.Popen[bytes], *, reason: str) -> None:
        pid = getattr(process, "pid", None)
        try:
            if process.poll() is None:
                try:
                    os.killpg(int(pid), signal.SIGTERM)
                except Exception:
                    process.terminate()
                try:
                    process.wait(timeout=0.5)
                except Exception:
                    try:
                        os.killpg(int(pid), signal.SIGKILL)
                    except Exception:
                        process.kill()
                    process.wait(timeout=1.0)
        except Exception:
            pass
        LazyDecodeSubprocessClient._close_streams(process)
        LazyDecodeSubprocessClient._log("kill", pid=str(pid), reason=reason)

    @staticmethod
    def _close_streams(process: subprocess.Popen[bytes]) -> None:
        for stream in (process.stdin, process.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    @staticmethod
    def _log(action: str, **fields: str) -> None:
        rank, worker_id = _worker_log_context()
        pieces = [
            "[lazy_lerobot][decode_process]",
            f"action={action}",
            f"rank={rank}",
            f"worker={worker_id}",
        ]
        pieces.extend(f"{key}={value}" for key, value in fields.items() if value)
        print(" ".join(pieces), flush=True)


def get_shared_decode_process_client(
    worker_script: Path,
    *,
    ipc_timeout_s: float,
) -> LazyDecodeSubprocessClient:
    # A forked child must never reuse a client object created in its parent.
    key = (os.getpid(), str(Path(worker_script).resolve()))
    client = _CLIENTS.get(key)
    if client is None:
        client = LazyDecodeSubprocessClient(
            worker_script=worker_script,
            ipc_timeout_s=ipc_timeout_s,
        )
        _CLIENTS[key] = client
    return client


def close_shared_decode_process_clients() -> None:
    clients = list(_CLIENTS.values())
    _CLIENTS.clear()
    for client in clients:
        try:
            client.close()
        except Exception:
            pass


atexit.register(close_shared_decode_process_clients)
