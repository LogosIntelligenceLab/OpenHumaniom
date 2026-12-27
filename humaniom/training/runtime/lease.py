"""Active-run output-directory lease maintained for a training attempt."""

from __future__ import annotations

import os
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

from humaniom.training.runtime.context import RuntimeContext
from humaniom.training.runtime.coordination import (
    DEFAULT_POLL_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    CoordinationError,
    atomic_write_json,
    read_json,
)
from humaniom.training.runtime.locks import FileLock


DEFAULT_LEASE_TTL_SECONDS = 300.0


class ActiveRunLease:
    """Cross-attempt output-dir lease maintained through the training lifetime."""

    def __init__(
        self,
        path: Path,
        *,
        runtime: RuntimeContext,
        ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        poll_seconds: float = DEFAULT_POLL_SECONDS,
    ) -> None:
        self.path = path
        self.runtime = runtime
        self.ttl_seconds = float(ttl_seconds)
        self.timeout_seconds = float(timeout_seconds)
        self.poll_seconds = float(poll_seconds)
        self._token = uuid.uuid4().hex
        self._acquired = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def owner_identity(self) -> tuple[str, int, str]:
        return (
            self.runtime.attempt.attempt_id,
            self.runtime.attempt.generation,
            self._token,
        )

    def acquire(self) -> "ActiveRunLease":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        guard = FileLock(
            self.path.with_name(f"{self.path.name}.guard"),
            owner=self.runtime.attempt.to_dict(),
            timeout_seconds=self.timeout_seconds,
            ttl_seconds=max(self.ttl_seconds, 60.0),
            poll_seconds=self.poll_seconds,
        )
        with guard:
            existing = None
            try:
                existing = read_json(self.path)
            except FileNotFoundError:
                pass
            if existing is not None and not self._may_replace(existing):
                owner = existing.get("owner") or {}
                raise CoordinationError(
                    "output_dir already has an active training lease: "
                    f"attempt_id={owner.get('attempt_id')!r}, "
                    f"generation={owner.get('generation')!r}, path={self.path}"
                )
            self._write_heartbeat(created_at=time.time())
            self._acquired = True
        self.start_heartbeat()
        return self

    def start_heartbeat(self) -> None:
        if not self._acquired or self._thread is not None:
            return
        interval = max(min(self.ttl_seconds / 3.0, 30.0), 0.05)

        def _heartbeat_loop() -> None:
            while not self._stop_event.wait(interval):
                try:
                    self.refresh()
                except Exception:
                    return

        self._thread = threading.Thread(
            target=_heartbeat_loop,
            name="humaniom-active-run-lease",
            daemon=True,
        )
        self._thread.start()

    def refresh(self) -> None:
        if not self._acquired:
            return
        try:
            existing = read_json(self.path)
        except FileNotFoundError as exc:
            raise CoordinationError(
                f"active-run lease disappeared: {self.path}"
            ) from exc
        if not self._is_current_owner(existing):
            raise CoordinationError(
                f"active-run lease ownership changed unexpectedly: {self.path}"
            )
        created_at = float(existing.get("created_at", time.time()))
        self._write_heartbeat(created_at=created_at)

    def release(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None
        if not self._acquired:
            return
        try:
            existing = read_json(self.path)
        except FileNotFoundError:
            self._acquired = False
            return
        if self._is_current_owner(existing):
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
        self._acquired = False

    def _may_replace(self, existing: Mapping[str, Any]) -> bool:
        if self._is_current_owner(existing):
            return True
        owner_pid = self._owner_pid_on_this_host(existing)
        if owner_pid is not None:
            return not self._pid_is_alive(owner_pid)
        heartbeat = float(existing.get("heartbeat_at", 0.0) or 0.0)
        return time.time() - heartbeat > self.ttl_seconds

    def _is_current_owner(self, existing: Mapping[str, Any]) -> bool:
        owner = existing.get("owner") or {}
        return (
            str(owner.get("attempt_id")) == self.runtime.attempt.attempt_id
            and int(owner.get("generation", -1))
            == self.runtime.attempt.generation
            and str(existing.get("token")) == self._token
        )

    @staticmethod
    def _owner_pid_on_this_host(existing: Mapping[str, Any]) -> int | None:
        owner = existing.get("owner") or {}
        if str(owner.get("hostname", "")) != socket.gethostname():
            return None
        try:
            pid = int(owner.get("pid", 0))
        except (TypeError, ValueError):
            return None
        return pid if pid > 0 else None

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _write_heartbeat(self, *, created_at: float) -> None:
        atomic_write_json(
            self.path,
            {
                "schema": "humaniom.active_run_lease.v1",
                "token": self._token,
                "owner": {
                    "attempt_id": self.runtime.attempt.attempt_id,
                    "generation": self.runtime.attempt.generation,
                    "rank": self.runtime.rank,
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                },
                "created_at": created_at,
                "heartbeat_at": time.time(),
                "ttl_seconds": self.ttl_seconds,
            },
        )

    def __enter__(self) -> "ActiveRunLease":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
