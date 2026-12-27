"""Shared-filesystem markers and rank consensus primitives."""

from __future__ import annotations

import json
import os
import socket
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

from humaniom.training.runtime.context import LaunchAttemptContext, RuntimeContext


DEFAULT_TIMEOUT_SECONDS = 600.0
DEFAULT_POLL_SECONDS = 0.1
_RANK_CLAIM_SCHEMA = "humaniom.launch_rank_claim.v1"
_DUPLICATE_LAUNCH_ERROR_NAME = "duplicate-launch-control-error"
_CONTROL_STATE_NAMES = frozenset(
    {
        "expected-config-digest",
        "preflight-complete",
        "preflight-error",
        "runtime_decision.json",
        "training_projection.json",
        "config-consensus-complete",
        "config-consensus-error",
        "consensus-complete",
        "consensus-error",
        "bootstrap-error",
        _DUPLICATE_LAUNCH_ERROR_NAME,
    }
)


class CoordinationError(RuntimeError):
    """Raised when rank startup cannot reach a safe shared decision."""


class CoordinationTimeout(CoordinationError):
    """Raised when a shared marker or rank acknowledgement never arrives."""


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Publish one complete JSON document with an atomic rename."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(
        f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    )
    payload = json.dumps(value, indent=2, sort_keys=False) + "\n"
    try:
        with temp_path.open("x", encoding="utf-8") as file_obj:
            file_obj.write(payload)
            file_obj.flush()
            os.fsync(file_obj.fileno())
        os.replace(temp_path, path)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def claim_launch_rank(attempt: LaunchAttemptContext, rank: int) -> str:
    claim_id = uuid.uuid4().hex
    claim_path = attempt.directory / _rank_claim_name(rank)
    claim = {
        "schema": _RANK_CLAIM_SCHEMA,
        "attempt_id": attempt.attempt_id,
        "generation": attempt.generation,
        "rank": rank,
        "claim_id": claim_id,
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "created_at": time.time(),
    }
    try:
        _write_json_exclusive(claim_path, claim)
    except FileExistsError as exc:
        message = _duplicate_launch_control_message(attempt, claim_path.name)
        _publish_duplicate_launch_control_error(attempt, rank, message)
        raise CoordinationError(message) from exc
    return claim_id


def _publish_duplicate_launch_control_error(
    attempt: LaunchAttemptContext,
    rank: int,
    message: str,
) -> None:
    atomic_write_json(
        attempt.directory / _DUPLICATE_LAUNCH_ERROR_NAME,
        {
            "schema": "humaniom.launch_marker.v1",
            "attempt_id": attempt.attempt_id,
            "generation": attempt.generation,
            "rank": rank,
            "stage": "duplicate_launch_control",
            "error": message,
        },
    )


def _write_json_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as file_obj:
            file_obj.write(payload)
            file_obj.flush()
            os.fsync(file_obj.fileno())
    except Exception:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def _rank_claim_name(rank: int) -> str:
    return f"launch-rank-{rank}.claim"


def _duplicate_launch_control_message(
    attempt: LaunchAttemptContext,
    marker_name: str,
) -> str:
    return (
        "duplicate/reused launch-control state for "
        f"HUMANIOM_RUN_ATTEMPT_ID={attempt.attempt_id!r} "
        f"generation={attempt.generation} in {attempt.directory}: "
        f"found existing {marker_name}. Use a fresh HUMANIOM_RUN_ATTEMPT_ID "
        "or inspect the existing control directory."
    )


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise CoordinationError(f"could not read coordination file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CoordinationError(f"coordination file must contain an object: {path}")
    return value


class AttemptCoordinator:
    def __init__(
        self,
        runtime: RuntimeContext,
        *,
        timeout_seconds: float,
        poll_seconds: float,
    ) -> None:
        self.runtime = runtime
        self.directory = runtime.attempt.directory
        self.timeout_seconds = float(timeout_seconds)
        self.poll_seconds = float(poll_seconds)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rank_claim_id = claim_launch_rank(runtime.attempt, runtime.rank)
        self.reject_reused_control_state()

    def payload(self, **values: Any) -> dict[str, Any]:
        payload = {
            "schema": "humaniom.launch_marker.v1",
            "attempt_id": self.runtime.attempt.attempt_id,
            "generation": self.runtime.attempt.generation,
            "rank": self.runtime.rank,
            "rank_claim_id": self.rank_claim_id,
            "created_at": time.time(),
        }
        payload.update(values)
        return payload

    def write(self, name: str, **values: Any) -> Path:
        path = self.directory / name
        atomic_write_json(path, self.payload(**values))
        return path

    def read(self, name: str) -> dict[str, Any]:
        payload = read_json(self.directory / name)
        self._validate_marker(payload, name)
        return payload

    def wait_for_any(self, *names: str) -> tuple[str, dict[str, Any]]:
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            self.raise_duplicate_error_if_present()
            for name in names:
                path = self.directory / name
                if not path.is_file():
                    continue
                payload = read_json(path)
                self._validate_marker(payload, name)
                return name, payload
            if time.monotonic() >= deadline:
                raise CoordinationTimeout(
                    f"timed out waiting for {names} in {self.directory}"
                )
            time.sleep(self.poll_seconds)

    def wait_for_rank_acks(self, prefix: str) -> list[dict[str, Any]]:
        deadline = time.monotonic() + self.timeout_seconds
        expected = [f"{prefix}{rank}.ack" for rank in range(self.runtime.topology.world_size)]
        while True:
            self.raise_duplicate_error_if_present()
            if all((self.directory / name).is_file() for name in expected):
                return [self.read(name) for name in expected]
            error_path = self.directory / "consensus-error"
            if error_path.is_file():
                payload = self.read("consensus-error")
                raise CoordinationError(format_coordination_error(payload))
            if time.monotonic() >= deadline:
                missing = [
                    name for name in expected if not (self.directory / name).is_file()
                ]
                raise CoordinationTimeout(
                    f"timed out waiting for rank acknowledgements: {missing}"
                )
            time.sleep(self.poll_seconds)

    def _validate_marker(self, payload: Mapping[str, Any], name: str) -> None:
        if payload.get("schema") != "humaniom.launch_marker.v1":
            raise CoordinationError(f"invalid marker schema in {name}")
        if payload.get("attempt_id") != self.runtime.attempt.attempt_id:
            raise CoordinationError(f"stale attempt marker in {name}")
        if int(payload.get("generation", -1)) != self.runtime.attempt.generation:
            raise CoordinationError(f"stale generation marker in {name}")
        self._validate_marker_claim(payload, name)

    def _validate_marker_claim(self, payload: Mapping[str, Any], name: str) -> None:
        try:
            marker_rank = int(payload.get("rank", -1))
        except (TypeError, ValueError) as exc:
            raise CoordinationError(
                _duplicate_launch_control_message(self.runtime.attempt, name)
            ) from exc
        marker_claim_id = str(payload.get("rank_claim_id", "") or "")
        if not marker_claim_id:
            raise CoordinationError(
                _duplicate_launch_control_message(self.runtime.attempt, name)
            )
        claim_name = _rank_claim_name(marker_rank)
        try:
            claim = read_json(self.directory / claim_name)
        except FileNotFoundError as exc:
            raise CoordinationError(
                _duplicate_launch_control_message(self.runtime.attempt, name)
            ) from exc
        if not self._claim_matches_marker(claim, marker_rank, marker_claim_id):
            raise CoordinationError(
                _duplicate_launch_control_message(self.runtime.attempt, name)
            )

    def _claim_matches_marker(
        self,
        claim: Mapping[str, Any],
        marker_rank: int,
        marker_claim_id: str,
    ) -> bool:
        try:
            claim_generation = int(claim.get("generation", -1))
            claim_rank = int(claim.get("rank", -1))
        except (TypeError, ValueError):
            return False
        return (
            claim.get("schema") == _RANK_CLAIM_SCHEMA
            and claim.get("attempt_id") == self.runtime.attempt.attempt_id
            and claim_generation == self.runtime.attempt.generation
            and claim_rank == marker_rank
            and claim.get("claim_id") == marker_claim_id
        )

    def reject_reused_control_state(self) -> None:
        for path in self.directory.iterdir():
            name = path.name
            if name.startswith(".") or name.startswith("launch-rank-"):
                continue
            if name == _DUPLICATE_LAUNCH_ERROR_NAME:
                self.raise_duplicate_error_if_present()
            if name in _CONTROL_STATE_NAMES or _is_rank_ack_name(name):
                if name in {"runtime_decision.json", "training_projection.json"}:
                    raise CoordinationError(
                        _duplicate_launch_control_message(self.runtime.attempt, name)
                    )
                payload = read_json(path)
                self._validate_marker(payload, name)

    def raise_duplicate_error_if_present(self) -> None:
        path = self.directory / _DUPLICATE_LAUNCH_ERROR_NAME
        if not path.is_file():
            return
        payload = read_json(path)
        if payload.get("schema") != "humaniom.launch_marker.v1":
            raise CoordinationError(
                _duplicate_launch_control_message(
                    self.runtime.attempt,
                    _DUPLICATE_LAUNCH_ERROR_NAME,
                )
            )
        if payload.get("attempt_id") != self.runtime.attempt.attempt_id:
            raise CoordinationError(
                _duplicate_launch_control_message(
                    self.runtime.attempt,
                    _DUPLICATE_LAUNCH_ERROR_NAME,
                )
            )
        try:
            marker_generation = int(payload.get("generation", -1))
        except (TypeError, ValueError) as exc:
            raise CoordinationError(
                _duplicate_launch_control_message(
                    self.runtime.attempt,
                    _DUPLICATE_LAUNCH_ERROR_NAME,
                )
            ) from exc
        if marker_generation != self.runtime.attempt.generation:
            raise CoordinationError(
                _duplicate_launch_control_message(
                    self.runtime.attempt,
                    _DUPLICATE_LAUNCH_ERROR_NAME,
                )
            )
        raise CoordinationError(format_coordination_error(payload))


def _is_rank_ack_name(name: str) -> bool:
    return (
        (name.startswith("config-rank-") or name.startswith("rank-"))
        and name.endswith(".ack")
    )


def coordinate_config_consensus(
    runtime: RuntimeContext,
    config_digest: str,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
) -> AttemptCoordinator:
    """Require every actual worker to resolve the same static training config."""

    coordinator = AttemptCoordinator(
        runtime,
        timeout_seconds=timeout_seconds,
        poll_seconds=poll_seconds,
    )
    expected_name = "expected-config-digest"
    if runtime.is_global_rank0:
        coordinator.write(expected_name, config_digest=config_digest)
    else:
        name, payload = coordinator.wait_for_any(
            expected_name,
            "config-consensus-error",
            "bootstrap-error",
        )
        if name.endswith("error"):
            raise CoordinationError(format_coordination_error(payload))

    expected = coordinator.read(expected_name)
    success = expected.get("config_digest") == config_digest
    coordinator.write(
        f"config-rank-{runtime.rank}.ack",
        success=success,
        config_digest=config_digest,
        expected_config_digest=expected.get("config_digest"),
    )

    if runtime.is_global_rank0:
        try:
            acks = _wait_for_named_acks(
                coordinator,
                [
                    f"config-rank-{rank}.ack"
                    for rank in range(runtime.topology.world_size)
                ],
            )
            failures = [ack for ack in acks if not bool(ack.get("success"))]
            if failures:
                payload = coordinator.payload(
                    stage="config_consensus",
                    error="resolved config digest mismatch",
                    failures=failures,
                )
                atomic_write_json(
                    coordinator.directory / "config-consensus-error", payload
                )
                raise CoordinationError("resolved config digest mismatch across ranks")
            coordinator.write(
                "config-consensus-complete",
                config_digest=config_digest,
                world_size=runtime.topology.world_size,
            )
        except Exception as exc:
            if not (coordinator.directory / "config-consensus-error").exists():
                coordinator.write(
                    "config-consensus-error",
                    stage="config_consensus",
                    error=f"{type(exc).__name__}: {exc}",
                )
            raise
    else:
        name, payload = coordinator.wait_for_any(
            "config-consensus-complete",
            "config-consensus-error",
        )
        if name.endswith("error"):
            raise CoordinationError(format_coordination_error(payload))
    return coordinator


def _wait_for_named_acks(
    coordinator: AttemptCoordinator,
    names: list[str],
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + coordinator.timeout_seconds
    while True:
        coordinator.raise_duplicate_error_if_present()
        if all((coordinator.directory / name).is_file() for name in names):
            return [coordinator.read(name) for name in names]
        bootstrap_error = coordinator.directory / "bootstrap-error"
        if bootstrap_error.is_file():
            payload = coordinator.read("bootstrap-error")
            raise CoordinationError(format_coordination_error(payload))
        if time.monotonic() >= deadline:
            missing = [
                name for name in names if not (coordinator.directory / name).is_file()
            ]
            raise CoordinationTimeout(
                f"timed out waiting for config acknowledgements: {missing}"
            )
        time.sleep(coordinator.poll_seconds)


def format_coordination_error(payload: Mapping[str, Any]) -> str:
    return str(payload.get("error") or payload.get("message") or payload)
