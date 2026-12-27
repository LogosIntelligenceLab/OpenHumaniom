"""Mirror Python output and persist rank-local training outcomes."""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TextIO

from humaniom.training.runtime.context import RuntimeContext
from humaniom.training.runtime.coordination import atomic_write_json


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _one_line(value: object, *, limit: int = 4000) -> str:
    normalized = " ".join(str(value).replace("\r", "\n").splitlines())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        view = view[written:]


class _FailureSummaryPublisher:
    """Claim and append the first Python failure without redirecting process FDs."""

    def __init__(self, *, log_dir: Path, runtime: RuntimeContext) -> None:
        self._runtime = runtime
        self._train_log_path = log_dir / "train.log"
        self._claim_path = runtime.attempt.directory / "training-failure-summary.json"

    def publish(self, *, exc: BaseException, traceback_text: str) -> bool:
        self._claim_path.parent.mkdir(parents=True, exist_ok=True)
        rank_log_name = (
            "train.log"
            if self._runtime.is_global_rank0
            else f"train-rank-{self._runtime.rank:05d}.log"
        )
        detail = _one_line(
            "".join(traceback.format_exception_only(type(exc), exc)).strip()
        )
        value = {
            "schema": "humaniom.training_failure_summary.v1",
            "time": _timestamp(),
            "attempt_id": self._runtime.attempt.attempt_id,
            "generation": self._runtime.attempt.generation,
            "rank": self._runtime.rank,
            "local_rank": self._runtime.local_rank,
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "rank_log": rank_log_name,
            "kind": "python_exception",
            "exception_type": type(exc).__name__,
            "detail": detail,
        }
        payload = (json.dumps(value, indent=2) + "\n").encode(
            "utf-8", errors="replace"
        )
        try:
            claim_fd = os.open(
                self._claim_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o644,
            )
        except FileExistsError:
            return False
        try:
            _write_all(claim_fd, payload)
            os.fsync(claim_fd)
        finally:
            os.close(claim_fd)

        summary = (
            "\n"
            "[training-failure-summary] "
            f"time={value['time']} "
            f"attempt={value['attempt_id']} "
            f"generation={value['generation']} "
            f"rank={value['rank']} "
            f"local_rank={value['local_rank']} "
            f"pid={value['pid']} "
            f"host={value['hostname']} "
            f"rank_log={rank_log_name} "
            "kind=python_exception "
            f"detail={detail}\n"
        )
        if not self._runtime.is_global_rank0:
            summary += (
                "\n[training-failure-traceback]\n"
                f"{traceback_text.rstrip()}\n"
            )
        append_fd = os.open(
            self._train_log_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o644,
        )
        try:
            _write_all(append_fd, summary.encode("utf-8", errors="replace"))
        finally:
            os.close(append_fd)
        return True


class _TeeStream:
    def __init__(
        self,
        original: TextIO,
        log_file: TextIO,
        lock: threading.RLock,
    ) -> None:
        self._original = original
        self._log_file = log_file
        self._lock = lock

    def write(self, value: str) -> int:
        with self._lock:
            self._original.write(value)
            self._log_file.write(value)
        return len(value)

    def flush(self) -> None:
        with self._lock:
            self._original.flush()
            self._log_file.flush()

    def isatty(self) -> bool:
        return bool(self._original.isatty())

    def fileno(self) -> int:
        return self._original.fileno()

    @property
    def encoding(self) -> str | None:
        return self._original.encoding

    @property
    def errors(self) -> str | None:
        return self._original.errors

    def __getattr__(self, name: str):
        return getattr(self._original, name)


@dataclass
class TrainingLogSession:
    """Installed Python tee plus persistent rank outcome metadata."""

    path: Path
    _file: TextIO
    _lock: threading.RLock
    _runtime: RuntimeContext
    _publisher: _FailureSummaryPublisher
    _status_path: Path
    _started_at: str
    _original_stdout: TextIO
    _original_stderr: TextIO
    _tee_stdout: _TeeStream
    _tee_stderr: _TeeStream
    _outcome_recorded: bool = False
    _closed: bool = False

    @property
    def status_path(self) -> Path:
        return self._status_path

    def record_exception(self, exc: BaseException) -> None:
        """Persist an uncaught Python failure before Elastic tears workers down."""

        if isinstance(exc, SystemExit) and exc.code in (None, 0):
            self.record_success()
            return
        formatted = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )
        marker = (
            "\n"
            "[training-rank-failure] "
            f"rank={self._runtime.rank} "
            f"local_rank={self._runtime.local_rank} "
            f"pid={os.getpid()} "
            f"host={socket.gethostname()}\n"
            f"{formatted}"
        )
        with self._lock:
            self._file.write(marker)
            self._file.flush()
        self._write_status(
            "failed",
            exception_type=type(exc).__name__,
            detail=_one_line(
                "".join(traceback.format_exception_only(type(exc), exc)).strip()
            ),
        )
        self._outcome_recorded = True
        self._publisher.publish(exc=exc, traceback_text=formatted)

    def record_success(self) -> None:
        """Mark this rank complete after the training lifecycle exits cleanly."""

        self._write_status("succeeded")
        self._outcome_recorded = True

    def _write_status(self, state: str, **values: object) -> None:
        atomic_write_json(
            self._status_path,
            {
                "schema": "humaniom.training_rank_status.v1",
                "attempt_id": self._runtime.attempt.attempt_id,
                "generation": self._runtime.attempt.generation,
                "rank": self._runtime.rank,
                "local_rank": self._runtime.local_rank,
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "state": state,
                "started_at": self._started_at,
                "updated_at": _timestamp(),
                "rank_log": self.path.name,
                **values,
            },
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._outcome_recorded:
            try:
                self._write_status("closed_without_outcome")
            except Exception:
                pass
        try:
            self._tee_stdout.flush()
            self._tee_stderr.flush()
        finally:
            if sys.stdout is self._tee_stdout:
                sys.stdout = self._original_stdout
            if sys.stderr is self._tee_stderr:
                sys.stderr = self._original_stderr
            self._file.close()


def install_training_log_tee(
    output_dir: str | Path,
    runtime: RuntimeContext,
) -> TrainingLogSession:
    """Install append-only rank logs after rank-aware preflight succeeds."""

    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = (
        log_dir / "train.log"
        if runtime.is_global_rank0
        else log_dir / f"train-rank-{runtime.rank:05d}.log"
    )
    log_file = path.open("a", encoding="utf-8", buffering=1)
    timestamp = _timestamp()
    try:
        log_file.write(
            "\n"
            f"=== training attempt={runtime.attempt.attempt_id} "
            f"generation={runtime.attempt.generation} rank={runtime.rank} "
            f"started_at={timestamp} ===\n"
        )
    except Exception:
        log_file.close()
        raise
    lock = threading.RLock()
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    tee_stdout = _TeeStream(original_stdout, log_file, lock)
    tee_stderr = _TeeStream(original_stderr, log_file, lock)
    status_path = (
        log_dir
        / "attempts"
        / runtime.attempt.attempt_id
        / f"generation-{runtime.attempt.generation}"
        / f"rank-{runtime.rank:05d}.json"
    )
    session = TrainingLogSession(
        path=path,
        _file=log_file,
        _lock=lock,
        _runtime=runtime,
        _publisher=_FailureSummaryPublisher(log_dir=log_dir, runtime=runtime),
        _status_path=status_path,
        _started_at=timestamp,
        _original_stdout=original_stdout,
        _original_stderr=original_stderr,
        _tee_stdout=tee_stdout,
        _tee_stderr=tee_stderr,
    )
    try:
        session._write_status("running")
    except Exception:
        log_file.close()
        raise
    sys.stdout = tee_stdout
    sys.stderr = tee_stderr
    return session
