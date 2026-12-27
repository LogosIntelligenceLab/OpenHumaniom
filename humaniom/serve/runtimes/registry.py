from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from typing import Callable, Iterator, Mapping

from .contracts import ServingRuntimeProtocol


RuntimeLoader = Callable[[], ServingRuntimeProtocol]

_BUILTIN_RUNTIMES = {
    "policy_websocket": "humaniom.serve.runtimes.policy_websocket:load_runtime",
}
_SCOPED_RUNTIMES: ContextVar[Mapping[str, str]] = ContextVar(
    "humaniom_scoped_runtimes",
    default={},
)
_REGISTERED_RUNTIMES: dict[str, RuntimeLoader] = {}


def register_runtime(key: str, loader: RuntimeLoader) -> None:
    normalized = _normalize_key(key)
    if normalized in _REGISTERED_RUNTIMES:
        raise ValueError(f"Runtime loader is already registered: {normalized}")
    _REGISTERED_RUNTIMES[normalized] = loader


def get_runtime(key: str) -> ServingRuntimeProtocol:
    normalized = _normalize_key(key)
    registered = _REGISTERED_RUNTIMES.get(normalized)
    if registered is not None:
        return registered()
    import_path = _runtime_specs().get(normalized)
    if import_path is None:
        available = sorted(_runtime_specs())
        raise ValueError(
            f"Unknown serving runtime {normalized!r}; available={available}"
        )
    module_name, attribute = import_path.split(":", 1)
    loader = getattr(import_module(module_name), attribute)
    return loader()


def registered_runtimes() -> tuple[str, ...]:
    return tuple(sorted(_runtime_specs()))


@contextmanager
def temporary_runtime(key: str, loader_path: str) -> Iterator[None]:
    normalized = _normalize_key(key)
    if normalized in _BUILTIN_RUNTIMES:
        raise ValueError(f"Cannot replace production runtime {normalized!r}")
    current = dict(_SCOPED_RUNTIMES.get())
    if normalized in current:
        raise ValueError(f"Temporary runtime {normalized!r} is already registered")
    token = _SCOPED_RUNTIMES.set({**current, normalized: str(loader_path)})
    try:
        yield
    finally:
        _SCOPED_RUNTIMES.reset(token)


def _runtime_specs() -> dict[str, str]:
    return {**_BUILTIN_RUNTIMES, **dict(_SCOPED_RUNTIMES.get())}


def _normalize_key(key: str) -> str:
    normalized = str(key).strip().lower().replace("-", "_")
    if not normalized:
        raise ValueError("Serving runtime key cannot be empty")
    return normalized
