"""Binary-protocol worker for isolated lazy video decoding."""

from __future__ import annotations

import ctypes
import os
import pickle
import random
import signal
import struct
import sys
import time
import traceback
from functools import lru_cache
from importlib import import_module
from typing import Any

try:
    import fcntl
except Exception:  # pragma: no cover - non-Linux fallback
    fcntl = None


_HEADER = struct.Struct(">Q")
_PR_SET_PDEATHSIG = 1
_READY_BACKENDS: set[str] = set()


class TransientDecordPressureError(RuntimeError):
    """Raised when node-local decode concurrency is saturated."""


def _env(name: str, default: str) -> str:
    return str(
        os.environ.get(f"HUMANIOM_{name}", os.environ.get(name, default))
        or default
    )


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except Exception:
        return int(default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except Exception:
        return float(default)


def _configure_parent_death_signal() -> None:
    if not sys.platform.startswith("linux"):
        return
    parent_pid = os.getppid()
    if parent_pid <= 1:
        os.kill(os.getpid(), signal.SIGKILL)
        return
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        result = libc.prctl(
            _PR_SET_PDEATHSIG,
            int(signal.SIGKILL),
            0,
            0,
            0,
        )
    except Exception:
        return
    if result == 0 and os.getppid() != parent_pid:
        os.kill(os.getpid(), signal.SIGKILL)


def _safe_key(value: str) -> str:
    return "".join(
        char if char.isalnum() or char in {"-", "_", "."} else "_"
        for char in str(value)
    )[:160] or "default"


class _NodeSemaphore:
    def __init__(self, *, max_concurrent: int | None = None, namespace: str = "") -> None:
        limit = max_concurrent
        if limit is None:
            limit = _env_int("LAZY_DECORD_NODE_MAX_CONCURRENT", 0)
            if limit <= 0:
                limit = _env_int("LAZY_DECORD_MAX_CONCURRENT", 0)
        self.limit = max(int(limit), 0)
        self.timeout_s = max(
            _env_float("LAZY_DECORD_SEMAPHORE_TIMEOUT", 2.0),
            0.0,
        )
        base_dir = _env("LAZY_DECORD_SEMAPHORE_DIR", "/tmp/lazy_decord_semaphore")
        default_key = f"uid{os.getuid()}_port{os.environ.get('MASTER_PORT', 'default')}"
        key = _safe_key(_env("LAZY_DECORD_SEMAPHORE_KEY", default_key))
        if namespace:
            key += "_" + _safe_key(namespace)[:32]
        self.directory = os.path.join(base_dir, key)

    def acquire(self) -> tuple[int | None, float]:
        if self.limit <= 0 or fcntl is None:
            return None, 0.0
        os.makedirs(self.directory, exist_ok=True)
        start = time.monotonic()
        deadline = start + self.timeout_s
        while True:
            for slot in range(self.limit):
                path = os.path.join(self.directory, f"slot_{slot:04d}.lock")
                fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return fd, time.monotonic() - start
                except BlockingIOError:
                    os.close(fd)
                except OSError:
                    os.close(fd)
                    raise
            now = time.monotonic()
            if self.timeout_s <= 0.0 or now >= deadline:
                raise TransientDecordPressureError(
                    "decord node semaphore acquire timed out "
                    f"after {self.timeout_s:.2f}s limit={self.limit} "
                    f"dir={self.directory}"
                )
            time.sleep(min(0.05 + random.random() * 0.02, deadline - now))

    @staticmethod
    def release(fd: int | None) -> None:
        if fd is None or fcntl is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            os.close(fd)
        except Exception:
            pass


def _read_exact(stream: Any, nbytes: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = int(nbytes)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_message(stream: Any) -> dict[str, Any] | None:
    header = _read_exact(stream, _HEADER.size)
    if header is None:
        return None
    (size,) = _HEADER.unpack(header)
    payload = _read_exact(stream, int(size))
    return None if payload is None else pickle.loads(payload)


def _write_message(stream: Any, message: dict[str, Any]) -> None:
    payload = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(_HEADER.pack(len(payload)))
    stream.write(payload)
    stream.flush()


def read_decord_batch(reader: Any, indices: list[int], *, cuda: bool) -> Any:
    """Read exact frames, using CPU only for CUDA's unreliable EOF requests."""
    if not cuda or not indices or max(indices) < len(reader) - 3:
        return reader.get_batch(indices)
    import numpy as np

    value = reader._humaniom_cpu_reader_factory().get_batch(indices)
    if hasattr(value, "asnumpy"):
        return value.asnumpy()
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


@lru_cache(maxsize=4)
def _decoder_modules(require_torch: bool = True, backend: str | None = None):
    """Bound expensive cold imports separately from active video decoding."""
    limit = max(0, _env_int("LAZY_DECODE_IMPORT_MAX_CONCURRENT", 0))
    semaphore = _NodeSemaphore(max_concurrent=limit, namespace="imports")
    descriptor, _ = semaphore.acquire()
    started = time.monotonic()
    try:
        modules = import_module("numpy"), import_module("torch") if require_torch else None
        if backend not in (None, "nvcodec"):
            dependency = {"torchcodec": "torchcodec.decoders", "video_reader": "video_reader"}.get(
                backend, "decord"
            )
            import_module(dependency)
    finally:
        semaphore.release(descriptor)
    if limit:
        print(f"[lazy_lerobot][decode_init] rank={os.environ.get('RANK', '?')} "
              f"pid={os.getpid()} import_s={time.monotonic()-started:.3f} limit={limit}",
              file=sys.stderr, flush=True)
    return modules


def _decode_request(request: dict[str, Any]) -> dict[str, Any]:
    initialized = time.monotonic()
    backend = str(request.get("backend", "decord"))
    calls = _decoder_modules.cache_info()
    trace = backend not in _READY_BACKENDS or calls.hits + calls.misses < _env_int("LAZY_DECODE_TRACE_REQUESTS", 0)

    def phase(name):
        if trace:
            print(f"[lazy_lerobot][decode_stage] rank={os.environ.get('RANK', '?')} "
                  f"pid={os.getpid()} phase={name} elapsed_s={time.monotonic()-initialized:.3f} "
                  f"video_path={request['video_path']}", file=sys.stderr, flush=True)

    phase("initialize_begin")
    # A fresh Decord helper uses its native NDArray bridge. Importing Torch
    # there adds cold-start latency and memory without participating in decode.
    try:
        np, torch = _decoder_modules(require_torch=backend != "decord", backend=backend)
    except TransientDecordPressureError as exc:
        return {"status": "initializing", "phase": "import_queue",
                "exc_type": type(exc).__name__, "message": str(exc)}
    initialize_s = time.monotonic() - initialized
    _READY_BACKENDS.add(backend)
    phase("initialize_complete")

    video_path = str(request["video_path"])
    frame_indices = [int(value) for value in request["frame_indices"]]
    height = request.get("height")
    width = request.get("width")
    semaphore = _NodeSemaphore()
    lock_fd: int | None = None
    try:
        lock_fd, wait_s = semaphore.acquire()
        phase("decode_slot_acquired")
        start = time.monotonic()
        if backend == "nvcodec":
            from humaniom.data.vision.nvcodec import read_normalized_nvcodec_frames

            array = read_normalized_nvcodec_frames(request)
            return {
                "status": "ok", "shape": tuple(array.shape), "dtype": str(array.dtype),
                "data": array.tobytes(order="C"),
                "timings": {"semaphore_wait": float(wait_s), "open": 0.0,
                            "batch": time.monotonic() - start, "tensor": 0.0},
            }
        if backend == "video_reader":
            from video_reader import PyVideoReader

            kwargs: dict[str, Any] = {
                "log_level": str(request.get("log_level", "panic")),
                "threads": int(request.get("num_threads", 1) or 1),
            }
            if height is not None and width is not None:
                kwargs.update(target_height=int(height), target_width=int(width))
            resize_algo = str(request.get("resize_algo", "") or "")
            if resize_algo:
                kwargs["resize_algo"] = resize_algo
            oob_mode = str(request.get("oob_mode", "") or "")
            if oob_mode:
                kwargs["oob_mode"] = oob_mode
            reader = PyVideoReader(video_path, **kwargs)
        elif backend == "torchcodec":
            reader = None
        else:
            import decord

            kwargs = {"num_threads": int(request.get("num_threads", 1) or 1)}
            if height is not None and width is not None:
                kwargs.update(height=int(height), width=int(width))
            device = _env("LAZY_DECORD_DEVICE", "cpu").lower()
            if device == "cuda":
                kwargs["ctx"] = decord.gpu(int(os.environ.get("LOCAL_RANK", "0")))
            elif device != "cpu":
                raise ValueError("LAZY_DECORD_DEVICE must be cpu or cuda")
            reader = decord.VideoReader(video_path, **kwargs)
            if device == "cuda":
                reader._humaniom_cpu_reader_factory = lambda: decord.VideoReader(
                    video_path, **dict(kwargs, ctx=decord.cpu(0))
                )
        open_s = time.monotonic() - start
        phase("open_complete")

        start = time.monotonic()
        if backend == "torchcodec":
            from humaniom.data.vision.video_frames import read_torchcodec_frames

            size = (int(height), int(width)) if height is not None and width is not None else None
            frames = read_torchcodec_frames(video_path, frame_indices, output_size=size,
                                           expected_fps=request.get("expected_fps"),
                                           pts_origin=request.get("pts_origin", "zero"),
                                           allow_pts_rounding=request.get("allow_pts_rounding", False))
            batch = frames.permute(0, 2, 3, 1)
        else:
            max_frame = len(reader) - 1
            clamped = [min(max(index, 0), max_frame) for index in frame_indices]
            if backend == "video_reader":
                with_fallback = request.get("with_fallback")
                batch = reader.get_batch(clamped, with_fallback=with_fallback)
            else:
                batch = read_decord_batch(
                    reader, clamped, cuda=_env("LAZY_DECORD_DEVICE", "cpu").lower() == "cuda"
                )
        batch_s = time.monotonic() - start
        phase("batch_complete")

        start = time.monotonic()
        # Decord returns an NDArray; importing Torch in every isolated worker
        # needlessly delays CUDA startup. TorchCodec supplies Tensor methods.
        if hasattr(batch, "detach") and hasattr(batch, "cpu"):
            array = batch.detach().cpu().numpy()
        elif hasattr(batch, "asnumpy"):
            array = batch.asnumpy()
        else:
            array = np.asarray(batch)
        if array.ndim != 4:
            raise RuntimeError(
                f"decoded frames must be [T,H,W,C], got {tuple(array.shape)}"
            )
        array = np.ascontiguousarray(array.transpose(0, 3, 1, 2))
        tensor_s = time.monotonic() - start
    finally:
        semaphore.release(lock_fd)

    return {
        "status": "ok",
        "shape": tuple(int(value) for value in array.shape),
        "dtype": str(array.dtype),
        "data": array.tobytes(order="C"),
        "timings": {
            "initialize": float(initialize_s),
            "semaphore_wait": float(wait_s),
            "open": float(open_s),
            "batch": float(batch_s),
            "tensor": float(tensor_s),
        },
    }


def main() -> int:
    _configure_parent_death_signal()
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        request = _read_message(stdin)
        if request is None or request.get("cmd") == "close":
            return 0
        try:
            response = _decode_request(request)
        except BaseException as exc:  # noqa: BLE001
            response = {
                "status": "err",
                "exc_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
        _write_message(stdout, response)


if __name__ == "__main__":
    raise SystemExit(main())
