"""Serializable descriptions of checkpoint-owning model families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from humaniom.models.capabilities.base import CapabilityDescriptor


@dataclass(frozen=True)
class ModelDescriptor:
    """Static family and variant contract available before weight loading."""

    family: str
    variant: str
    capabilities: tuple["CapabilityDescriptor", ...]
    supported_qualifications: tuple[str, ...]
    def qualification_key(
        self,
        *,
        task: str,
        execution_profile: str,
        data_execution: str,
    ) -> str:
        return (
            f"{task}:{execution_profile}:{data_execution}"
        )

    def require_qualification(
        self,
        *,
        task: str,
        execution_profile: str,
        data_execution: str,
    ) -> None:
        key = self.qualification_key(
            task=task,
            execution_profile=execution_profile,
            data_execution=data_execution,
        )
        if key not in self.supported_qualifications:
            raise ValueError(
                "Unsupported qualified training combination: "
                f"family={self.family} variant={self.variant} "
                f"task={task} execution_profile={execution_profile} "
                f"data_execution={data_execution}"
            )


@dataclass(frozen=True)
class TextEmbeddingRequirement:
    """Family-owned inputs for the shared text-embedding cache builder."""

    encoder_root: str
    tokenizer_root: str
    encoder_class: str


@dataclass(frozen=True)
class ModelRuntimeRequirements:
    """Optional helper requirements declared without shared family dispatch."""

    text_embedding: TextEmbeddingRequirement | None = None


@dataclass(frozen=True)
class ServingRuntimeDescriptor:
    key: str


@dataclass(frozen=True)
class ServingRuntimeSupport:
    supported: tuple[ServingRuntimeDescriptor, ...]
    default: str | None = None

    def __post_init__(self) -> None:
        keys = tuple(item.key for item in self.supported)
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate serving runtime key")
        if self.default is not None and self.default not in keys:
            raise ValueError("default runtime must be one of the supported keys")

    @classmethod
    def none(cls) -> "ServingRuntimeSupport":
        return cls(supported=())

    @property
    def supported_keys(self) -> tuple[str, ...]:
        return tuple(item.key for item in self.supported)

    @property
    def has_external_runtime(self) -> bool:
        return bool(self.supported)


@dataclass(frozen=True)
class ModelTrainingRequirements:
    """Optional canonical-runner services required by a model family."""

    robot_embedding: bool = False


@dataclass(frozen=True)
class ModelTrainingBuild:
    """A model plus family-private metadata needed during finalization."""

    model: Any
    finalization_metadata: Mapping[str, Any]
