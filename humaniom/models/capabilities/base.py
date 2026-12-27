"""Versioned model capability descriptors and runtime ports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class CapabilityDescriptor:
    """Static description used before loading model weights."""

    name: str
    version: int = 1
    properties: Mapping[str, object] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.name}@{self.version}"


@dataclass(frozen=True)
class CapabilityRequirement:
    """One task requirement for a versioned model behavior."""

    name: str
    min_version: int = 1
    required_properties: Mapping[str, object] = field(default_factory=dict)

    def validate(self, descriptor: CapabilityDescriptor) -> None:
        if descriptor.name != self.name or descriptor.version < self.min_version:
            raise ValueError(
                "Capability mismatch: "
                f"required={self.name}@>={self.min_version}, "
                f"actual={descriptor.key}"
            )
        mismatches = {
            name: (expected, descriptor.properties.get(name))
            for name, expected in self.required_properties.items()
            if descriptor.properties.get(name) != expected
        }
        if mismatches:
            raise ValueError(
                f"Capability {descriptor.key} property mismatch: {mismatches}"
            )


class CapabilityRegistry:
    """Bind static descriptors to typed runtime port objects."""

    def __init__(
        self,
        descriptors: tuple[CapabilityDescriptor, ...],
        ports: Mapping[str, object] | None = None,
    ) -> None:
        self._descriptors = {item.name: item for item in descriptors}
        self._ports = dict(ports or {})

    @property
    def descriptors(self) -> tuple[CapabilityDescriptor, ...]:
        return tuple(self._descriptors[name] for name in sorted(self._descriptors))

    def require(self, requirement: CapabilityRequirement) -> CapabilityDescriptor:
        try:
            descriptor = self._descriptors[requirement.name]
        except KeyError as exc:
            raise ValueError(
                f"Model does not provide capability {requirement.name!r}"
            ) from exc
        requirement.validate(descriptor)
        return descriptor

    def port(self, name: str) -> Any:
        try:
            return self._ports[name]
        except KeyError as exc:
            raise ValueError(f"Capability {name!r} has no bound runtime port") from exc
