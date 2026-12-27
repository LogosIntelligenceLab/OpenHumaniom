"""Shared-filesystem lock with stale-owner recovery and heartbeat."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

from humaniom.training.runtime.coordination import (
    DEFAULT_POLL_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    CoordinationError,
    CoordinationTimeout,
    atomic_write_json,
    read_json,
)


DEFAULT_LOCK_TTL_SECONDS = 1800.0


class FileLock:
    """Small shared-filesystem lock with timeout and stale-owner recovery."""

    def __init__(
        self,
        path: Path,
        *,
        owner: Mapping[str, Any],
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        ttl_seconds: float = DEFAULT_LOCK_TTL_SECONDS,
        poll_seconds: float = DEFAULT_POLL_SECONDS,
    ) -> None:
        self.path = path
        self.owner = dict(owner)
        self.timeout_seconds = float(timeout_seconds)
        self.ttl_seconds = float(ttl_seconds)
        self.poll_seconds = float(poll_seconds)
        self._token = uuid.uuid4().hex
        self._acquired = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def acquire(self) -> "FileLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout_seconds
        payload = {
            "schema": "humaniom.file_lock.v1",
            "token": self._token,
            "owner": self.owner,
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "created_at": time.time(),
            "heartbeat_at": time.time(),
        }
        encoded = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
        while True:
            try:
                descriptor = os.open(
                    self.path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o644,
                )
            except FileExistsError:
                if self._is_stale():
                    try:
                        self.path.unlink()
                    except FileNotFoundError:
                        pass
                    continue
                if time.monotonic() >= deadline:
                    raise CoordinationTimeout(
                        f"timed out waiting for lock: {self.path}"
                    )
                time.sleep(self.poll_seconds)
                continue
            try:
                os.write(descriptor, encoded)
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            self._acquired = True
            self._start_heartbeat()
            return self

    def release(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None
        if not self._acquired:
            return
        try:
            payload = read_json(self.path)
        except FileNotFoundError:
            self._acquired = False
            return
        if payload.get("token") == self._token:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
        self._acquired = False

    def _is_stale(self) -> bool:
        try:
            payload = read_json(self.path)
            if self._same_host_process_is_alive(payload):
                return False
            timestamp = float(
                payload.get("heartbeat_at", payload.get("created_at", 0.0))
            )
        except (FileNotFoundError, CoordinationError, TypeError, ValueError):
            try:
                timestamp = self.path.stat().st_mtime
            except FileNotFoundError:
                return False
        return time.time() - timestamp > self.ttl_seconds

    @staticmethod
    def _same_host_process_is_alive(payload: Mapping[str, Any]) -> bool:
        """Protect a live local owner from scheduler-delayed heartbeats."""

        if str(payload.get("hostname", "")) != socket.gethostname():
            return False
        try:
            pid = int(payload.get("pid", 0))
        except (TypeError, ValueError):
            return False
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _start_heartbeat(self) -> None:
        interval = max(min(self.ttl_seconds / 3.0, 30.0), 0.05)

        def _heartbeat_loop() -> None:
            while not self._stop_event.wait(interval):
                try:
                    payload = read_json(self.path)
                    if payload.get("token") != self._token:
                        return
                    payload["heartbeat_at"] = time.time()
                    atomic_write_json(self.path, payload)
                except Exception:
                    return

        self._thread = threading.Thread(
            target=_heartbeat_loop,
            name="humaniom-file-lock",
            daemon=True,
        )
        self._thread.start()

    def __enter__(self) -> "FileLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
