from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from humaniom.config.structured import safe_dump_yaml

if TYPE_CHECKING:
    from humaniom.serve.config import ResolvedInferenceConfig


@dataclass(frozen=True, slots=True)
class ServingRuntimeSupport:
    supported_keys: tuple[str, ...]
    default: str | None = None

    @classmethod
    def none(cls) -> "ServingRuntimeSupport":
        return cls(supported_keys=(), default=None)


@dataclass(frozen=True, slots=True)
class ServeRequest:
    runtime_key: str
    model_path: Path
    config_path: Path | None = None
    overrides: tuple[str, ...] = field(default_factory=tuple)
    checkpoint: str | None = None
    host: str = "0.0.0.0"
    port: int = 10097
    runtime_settings: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_resolved_config(cls, config: Any) -> "ServeRequest":
        runtime_settings = config.settings.get("runtime", {})
        if not isinstance(runtime_settings, dict):
            runtime_settings = {}
        return cls(
            runtime_key=str(config.runtime_key),
            model_path=Path(config.package.root),
            config_path=config.source_config,
            checkpoint=None,
            host=str(config.server.host),
            port=int(config.server.port),
            runtime_settings=dict(runtime_settings),
        )


@dataclass(frozen=True, slots=True)
class ServeLaunchPlan:
    runtime_key: str
    command: tuple[str, ...]
    environment: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    working_directory: Path | None = None
    generated_files: tuple[Path, ...] = field(default_factory=tuple)
    config_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "runtime_key": self.runtime_key,
            "command": list(self.command),
            "environment": [list(item) for item in self.environment],
            "working_directory": None if self.working_directory is None else str(self.working_directory),
            "generated_files": [str(path) for path in self.generated_files],
            "config_digest": self.config_digest,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def to_yaml(self) -> str:
        return safe_dump_yaml(self.to_dict())


@dataclass(frozen=True, slots=True)
class HealthCheckResult:
    ready: bool
    message: str = ""
    details: tuple[tuple[str, str], ...] = field(default_factory=tuple)


@runtime_checkable
class ServingRuntimeProtocol(Protocol):
    key: str

    def support(self) -> ServingRuntimeSupport: ...

    def prepare(self, request: ServeRequest) -> ServeLaunchPlan: ...

    def health_check(self, request: ServeRequest) -> HealthCheckResult: ...

    def print_summary(self, config: ResolvedInferenceConfig) -> None: ...

    def serve_foreground(self, config: ResolvedInferenceConfig) -> int | None: ...
