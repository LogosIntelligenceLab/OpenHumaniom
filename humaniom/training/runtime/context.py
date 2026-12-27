"""Immutable process and topology facts for the training application."""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


PROTECTED_LAUNCH_ENV_KEYS = frozenset(
    {
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "TORCHELASTIC_RUN_ID",
        "TORCHELASTIC_RESTART_COUNT",
        "CUDA_VISIBLE_DEVICES",
        "HUMANIOM_LAUNCH_CONTROL_ROOT",
        "HUMANIOM_RUN_ATTEMPT_ID",
        "HUMANIOM_PREFLIGHT_TIMEOUT_SECONDS",
        "HUMANIOM_PREFLIGHT_POLL_SECONDS",
        "HUMANIOM_PREFLIGHT_LOCK_TTL_SECONDS",
        "HUMANIOM_ACTIVE_RUN_LEASE_TTL_SECONDS",
    }
)

_ATTEMPT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,191}$")


class RuntimeContextError(ValueError):
    """Raised when launcher-provided process facts are missing or inconsistent."""


def snapshot_process_environment(
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Copy the bootstrap environment before a training config can mutate it."""

    source = os.environ if environ is None else environ
    return {str(key): str(value) for key, value in source.items()}


def validate_worker_env_overrides(worker_env: Mapping[str, object] | None) -> None:
    """Reject config attempts to overwrite launcher or process identity facts."""

    keys = {str(key) for key in (worker_env or {})}
    protected = sorted(keys & PROTECTED_LAUNCH_ENV_KEYS)
    if protected:
        raise RuntimeContextError(
            "training runtime.worker_env cannot override launcher/process environment: "
            + ", ".join(protected)
        )


def _parse_int(snapshot: Mapping[str, str], key: str, default: int) -> int:
    raw = snapshot.get(key)
    if raw is None or str(raw).strip() == "":
        return int(default)
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeContextError(f"{key} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class TopologySpec:
    """Rank-independent topology used to derive Trainer batch semantics."""

    world_size: int
    local_world_size: int
    nnodes: int

    def __post_init__(self) -> None:
        if self.world_size < 1:
            raise RuntimeContextError("WORLD_SIZE must be positive")
        if self.local_world_size < 1:
            raise RuntimeContextError("LOCAL_WORLD_SIZE must be positive")
        if self.world_size % self.local_world_size != 0:
            raise RuntimeContextError(
                "heterogeneous local world sizes are not supported: "
                f"WORLD_SIZE={self.world_size}, LOCAL_WORLD_SIZE={self.local_world_size}"
            )
        expected_nodes = self.world_size // self.local_world_size
        if self.nnodes != expected_nodes:
            raise RuntimeContextError(
                f"nnodes={self.nnodes} does not match WORLD_SIZE/LOCAL_WORLD_SIZE={expected_nodes}"
            )

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, str]) -> "TopologySpec":
        world_size = _parse_int(snapshot, "WORLD_SIZE", 1)
        local_world_size = _parse_int(snapshot, "LOCAL_WORLD_SIZE", 1)
        return cls(
            world_size=world_size,
            local_world_size=local_world_size,
            nnodes=world_size // local_world_size if local_world_size > 0 else 0,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "world_size": self.world_size,
            "local_world_size": self.local_world_size,
            "nnodes": self.nnodes,
        }


@dataclass(frozen=True)
class LaunchAttemptContext:
    """Shared-filesystem namespace for one launch attempt and elastic generation."""

    control_root: Path
    attempt_id: str
    generation: int

    def __post_init__(self) -> None:
        if not _ATTEMPT_ID_RE.fullmatch(self.attempt_id):
            raise RuntimeContextError(
                "HUMANIOM_RUN_ATTEMPT_ID must be path-safe and contain only "
                "letters, digits, '.', '_' or '-' (max 192 characters)"
            )
        if self.generation < 0:
            raise RuntimeContextError("TORCHELASTIC_RESTART_COUNT must be non-negative")

    @property
    def directory(self) -> Path:
        return self.control_root / self.attempt_id / f"generation-{self.generation}"

    def to_dict(self) -> dict[str, object]:
        return {
            "control_root": str(self.control_root),
            "attempt_id": self.attempt_id,
            "generation": self.generation,
            "directory": str(self.directory),
        }


@dataclass(frozen=True)
class RuntimeContext:
    """Immutable launcher facts consumed by application bootstrap and preflight."""

    rank: int
    local_rank: int
    topology: TopologySpec
    master_addr: str | None
    master_port: str | None
    attempt: LaunchAttemptContext

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, str],
        *,
        output_dir: str | Path | None = None,
        uuid_factory=uuid.uuid4,
    ) -> "RuntimeContext":
        topology = TopologySpec.from_snapshot(snapshot)
        rank = _parse_int(snapshot, "RANK", 0)
        local_rank = _parse_int(snapshot, "LOCAL_RANK", 0)
        if rank < 0 or rank >= topology.world_size:
            raise RuntimeContextError(
                f"RANK={rank} is outside [0, WORLD_SIZE={topology.world_size})"
            )
        if local_rank < 0 or local_rank >= topology.local_world_size:
            raise RuntimeContextError(
                "LOCAL_RANK=%d is outside [0, LOCAL_WORLD_SIZE=%d)"
                % (local_rank, topology.local_world_size)
            )

        control_root_value = str(
            snapshot.get("HUMANIOM_LAUNCH_CONTROL_ROOT", "") or ""
        ).strip()
        if not control_root_value:
            if topology.world_size > 1:
                raise RuntimeContextError(
                    "WORLD_SIZE>1 requires HUMANIOM_LAUNCH_CONTROL_ROOT to point "
                    "to a directory shared by every rank"
                )
            if output_dir is None:
                raise RuntimeContextError(
                    "output_dir is required to derive the direct-mode launch control root"
                )
            control_root = Path(output_dir) / ".launch-control"
        else:
            control_root = Path(control_root_value)

        explicit_attempt = str(
            snapshot.get("HUMANIOM_RUN_ATTEMPT_ID", "") or ""
        ).strip()
        elastic_attempt = str(snapshot.get("TORCHELASTIC_RUN_ID", "") or "").strip()
        attempt_id = explicit_attempt or elastic_attempt
        if not attempt_id:
            if topology.world_size > 1:
                raise RuntimeContextError(
                    "WORLD_SIZE>1 requires HUMANIOM_RUN_ATTEMPT_ID or a non-empty "
                    "TORCHELASTIC_RUN_ID shared by every rank"
                )
            attempt_id = f"direct-{uuid_factory().hex}"

        generation = _parse_int(snapshot, "TORCHELASTIC_RESTART_COUNT", 0)
        attempt = LaunchAttemptContext(
            control_root=control_root,
            attempt_id=attempt_id,
            generation=generation,
        )
        return cls(
            rank=rank,
            local_rank=local_rank,
            topology=topology,
            master_addr=snapshot.get("MASTER_ADDR"),
            master_port=snapshot.get("MASTER_PORT"),
            attempt=attempt,
        )

    @property
    def is_global_rank0(self) -> bool:
        return self.rank == 0

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "local_rank": self.local_rank,
            "topology": self.topology.to_dict(),
            "master_addr": self.master_addr,
            "master_port": self.master_port,
            "attempt": self.attempt.to_dict(),
        }
