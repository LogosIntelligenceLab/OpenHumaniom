"""Explicit, bounded numeric action traces; servo producers never write files."""

import atexit
import json
import logging
import os
from pathlib import Path
import queue
import socket
import threading
import time
import uuid

import numpy as np

_writer = None


def _snapshot(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_snapshot(item) for item in value]
    return value


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class ActionTrace:
    """One asynchronous JSONL stream per process, with explicit completeness."""

    def __init__(self, directory, metadata, capacity=8192, *, best_effort=False):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"actions-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.path = directory / (stem + ".jsonl")
        self.status_path = directory / (stem + ".status.json")
        self.file = self.path.open("x", buffering=1)
        self.pending = queue.Queue(maxsize=capacity)
        self.stopped = threading.Event()
        self.error = None
        self.written = 0
        self.closed = False
        self.best_effort = best_effort
        self.dropped = 0
        self._status(False)
        self.thread = threading.Thread(target=self._run, name="action-trace-writer", daemon=True)
        self.thread.start()
        self.record("trace_start", schema="humaniom.action_trace.v1", host=socket.gethostname(),
                    wall_time_ns=time.time_ns(), metadata=metadata)

    def _status(self, complete):
        value = dict(complete=complete, written=self.written, dropped=self.dropped, error=str(self.error) if self.error else None,
                     stream=str(self.path), pid=os.getpid())
        temp = self.status_path.with_suffix(".tmp")
        temp.write_text(json.dumps(value, indent=2) + "\n")
        temp.replace(self.status_path)

    def record(self, event, **fields):
        if self.error is not None:
            if self.best_effort:
                self.dropped += 1
                return
            raise RuntimeError("Action trace writer failed") from self.error
        if self.closed:
            raise RuntimeError("Action trace was closed")
        row = dict(event=event, monotonic_ns=time.monotonic_ns(), pid=os.getpid(),
                   thread=threading.current_thread().name, **_snapshot(fields))
        try:
            self.pending.put_nowait(row)
        except queue.Full as error:
            if self.best_effort:
                self.dropped += 1
                return
            self.error = error
            raise RuntimeError("Action trace queue full; complete recording cannot continue") from error

    def _run(self):
        try:
            while not self.stopped.is_set() or not self.pending.empty():
                try:
                    row = self.pending.get(timeout=.1)
                except queue.Empty:
                    continue
                self.file.write(json.dumps(row, default=_json, allow_nan=False, separators=(",", ":")) + "\n")
                self.written += 1
                self.pending.task_done()
        except BaseException as error:
            self.error = error
        finally:
            self.file.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stopped.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive() and not self.best_effort:
            raise RuntimeError("Action trace writer did not drain")
        complete = not self.thread.is_alive() and self.error is None and self.pending.empty() and self.dropped == 0
        try:
            self._status(complete)
        except OSError:
            if not self.best_effort:
                raise
            logging.exception("Could not write trace status")
        if not complete and self.best_effort:
            logging.warning("Action trace incomplete: %s (dropped=%d, error=%s)",
                            self.path, self.dropped, self.error)
        elif self.error is not None:
            raise RuntimeError("Action trace is incomplete") from self.error


def configure(directory, metadata, *, best_effort=False):
    global _writer
    if _writer is not None:
        raise RuntimeError("Only one action trace per process")
    _writer = ActionTrace(directory, metadata, best_effort=best_effort)
    atexit.register(close)
    print(f"ACTION_TRACE={_writer.path} (numeric records only; no image copies)", flush=True)


def enabled():
    return _writer is not None


def detailed():
    return _writer is not None and not _writer.best_effort


def record(event, **fields):
    if _writer is not None:
        _writer.record(event, **fields)


def close():
    global _writer
    writer, _writer = _writer, None
    if writer is not None:
        writer.close()
