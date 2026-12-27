"""Lazy loader registry for unified policy construction."""

from __future__ import annotations

from importlib import import_module
from typing import Callable

from .config import ResolvedInferenceConfig


PolicyLoader = Callable[[ResolvedInferenceConfig], tuple[object, dict]]

_BUILTIN_LOADERS = {
    "arena_sonic_v31": "humaniom.serve.loaders.arena_sonic:load_registered_policy",
    "simple_unified_training_checkpoint_v1": (
        "humaniom.serve.loaders.simple_unified:load_policy"
    ),
    "humano_g1_sonic_dex3_v1": "humaniom.serve.loaders.humano_sonic:load_registered_policy",
    "transformers_auto": (
        "humaniom.serve.loaders.transformers_auto:load_policy"
    ),
}
_REGISTERED_LOADERS: dict[str, PolicyLoader] = {}


def register_policy_loader(key: str, loader: PolicyLoader) -> None:
    """Register a policy loader without modifying the generic serve entrypoint."""

    normalized = _normalize_key(key)
    if normalized in _REGISTERED_LOADERS:
        raise ValueError(f"Policy loader is already registered: {normalized}")
    _REGISTERED_LOADERS[normalized] = loader


def get_policy_loader(key: str) -> PolicyLoader:
    """Resolve a registered or built-in loader lazily."""

    normalized = _normalize_key(key)
    registered = _REGISTERED_LOADERS.get(normalized)
    if registered is not None:
        return registered
    import_path = _BUILTIN_LOADERS.get(normalized)
    if import_path is None:
        available = sorted(set(_BUILTIN_LOADERS).union(_REGISTERED_LOADERS))
        raise KeyError(f"Unknown policy loader {normalized!r}; available={available}")
    module_name, attribute = import_path.split(":", 1)
    loader = getattr(import_module(module_name), attribute)
    return loader


def _normalize_key(key: str) -> str:
    normalized = str(key).strip().lower().replace("-", "_")
    if not normalized:
        raise ValueError("Policy loader key cannot be empty")
    return normalized
