"""Lazy registry for complete checkpoint-owning model families."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from typing import Any, Iterator, Mapping, Protocol

from humaniom.models.descriptors import (
    ModelDescriptor,
    ModelRuntimeRequirements,
    ModelTrainingBuild,
    ModelTrainingRequirements,
    ServingRuntimeSupport,
)
from humaniom.models.checkpointing.spec import PortablePackageSpec


class ModelProvider(Protocol):
    """Static and runtime contract owned by one checkpoint family."""

    family: str

    def supported_variants(self) -> tuple[str, ...]: ...

    def descriptor(self, variant: str) -> ModelDescriptor: ...

    def validate_config(
        self,
        resolved_config: Mapping[str, Any],
        *,
        phase: str,
    ) -> None: ...

    def config_leaves(self) -> tuple[str, ...]: ...

    def required_config_fields(
        self,
        resolved_config: Mapping[str, Any],
    ) -> tuple[str, ...]: ...

    def project_training_arguments(
        self,
        resolved_config: Mapping[str, Any],
    ) -> Mapping[str, Any]: ...

    def runtime_requirements(
        self,
        resolved_config: Mapping[str, Any],
    ) -> ModelRuntimeRequirements: ...

    def training_requirements(self) -> ModelTrainingRequirements: ...

    def requires_text_embedding_cache_manifest(self) -> bool: ...

    def validate_text_embedding_cache_manifest(
        self,
        manifest: Mapping[str, Any],
        *,
        expected_dim: int,
    ) -> tuple[str, ...]: ...

    def serving_model_dependencies(
        self,
        resolved_config: Mapping[str, Any],
        artifacts: Mapping[str, str],
    ) -> Mapping[str, Any]: ...

    def serving_model_metadata(
        self,
        resolved_config: Mapping[str, Any],
    ) -> Mapping[str, Any]: ...

    def serving_runtime_support(
        self,
        model_config: Mapping[str, Any],
    ) -> ServingRuntimeSupport: ...

    def recognizes_model_config(
        self,
        model_config: Mapping[str, Any],
    ) -> bool: ...

    def portable_package_spec(
        self,
        model_config: Mapping[str, Any],
        *,
        finetune_base: bool = False,
    ) -> PortablePackageSpec: ...

    def prepare_checkpoint_arguments(
        self,
        training_args: Any,
        checkpoint_path: str | None,
        *,
        variant_explicit: bool,
    ) -> None: ...

    def prepare_runtime_settings(self, training_args: Any) -> Any: ...

    def build_training_model(
        self,
        training_args: Any,
        *,
        runtime_settings: Any,
        pretrained_path: Any,
        variant_explicit: bool,
        task_model_inputs: Mapping[str, Any],
        robot_condition: Any,
    ) -> ModelTrainingBuild: ...

    def finalize_training_model(
        self,
        model: Any,
        training_args: Any,
        *,
        runtime_settings: Any,
        task_model_inputs: Mapping[str, Any],
        finalization_metadata: Mapping[str, Any],
    ) -> None: ...

    def startup_summary(self, config: Any) -> dict[str, Any]: ...

    def bind_capabilities(
        self,
        model: Any,
        *,
        variant: str,
    ) -> Any: ...


_FAMILY_PROVIDERS = {
    "unified": "humaniom.models.families.unified.provider:get_provider",
}
_SCOPED_FAMILY_PROVIDERS: ContextVar[Mapping[str, str]] = ContextVar(
    "humaniom_scoped_family_providers",
    default={},
)


def _provider_specs() -> dict[str, str]:
    return {
        **_FAMILY_PROVIDERS,
        **dict(_SCOPED_FAMILY_PROVIDERS.get()),
    }


def get_model_provider(family: str) -> ModelProvider:
    """Resolve one provider without importing unrelated model families."""

    normalized = str(family).strip().lower()
    try:
        spec = _provider_specs()[normalized]
    except KeyError as exc:
        raise ValueError(f"Unknown model family {family!r}") from exc
    module_name, attribute = spec.split(":", 1)
    provider = getattr(import_module(module_name), attribute)()
    if str(provider.family) != normalized:
        raise TypeError(
            f"Provider {spec} declares family={provider.family!r}, "
            f"expected {normalized!r}"
        )
    return provider


def get_provider_serving_runtime_support(
    provider: ModelProvider,
    model_config: Mapping[str, Any],
) -> ServingRuntimeSupport:
    if hasattr(provider, "serving_runtime_support"):
        return provider.serving_runtime_support(model_config)
    return ServingRuntimeSupport.none()


def registered_model_families() -> tuple[str, ...]:
    return tuple(sorted(_provider_specs()))


@contextmanager
def temporary_model_provider(
    family: str,
    provider_path: str,
) -> Iterator[None]:
    """Install a context-local provider entry for canonical integration tests."""

    normalized = str(family).strip().lower()
    if not normalized:
        raise ValueError("Temporary model family must be non-empty")
    if normalized in _FAMILY_PROVIDERS:
        raise ValueError(
            f"Cannot replace production model provider {normalized!r}"
        )
    current = dict(_SCOPED_FAMILY_PROVIDERS.get())
    if normalized in current:
        raise ValueError(
            f"Temporary model provider {normalized!r} is already registered"
        )
    token = _SCOPED_FAMILY_PROVIDERS.set(
        {**current, normalized: str(provider_path)}
    )
    try:
        yield
    finally:
        _SCOPED_FAMILY_PROVIDERS.reset(token)


def get_model_provider_for_config(
    model_config: Mapping[str, Any],
) -> ModelProvider:
    """Resolve checkpoint ownership without hardcoding model types in callers."""

    providers = [
        get_model_provider(family)
        for family in registered_model_families()
    ]
    matches = [
        provider
        for provider in providers
        if provider.recognizes_model_config(model_config)
    ]
    if len(matches) != 1:
        raise ValueError(
            "Portable checkpoint config must resolve to exactly one model "
            f"provider; matches={[provider.family for provider in matches]}"
        )
    return matches[0]
