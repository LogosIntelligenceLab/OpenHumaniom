"""Runtime dependency gate shared by native Qwen3.5 model owners."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from importlib import metadata as importlib_metadata
from typing import Any, Final

from packaging.specifiers import SpecifierSet


QWEN35_TRANSFORMERS_SPECIFIER: Final = ">=5.14.1,<6.0"
_QWEN35_TRANSFORMERS_SPECIFIER: Final = SpecifierSet(QWEN35_TRANSFORMERS_SPECIFIER)
_REQUIRED_EXPORTS: Final = (
    "AutoModelForMultimodalLM",
    "Qwen3_5Config",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3VLProcessor",
)


class Qwen35DependencyError(RuntimeError):
    """Raised before processor or weight loading when Qwen3.5 is unavailable."""


@lru_cache(maxsize=1)
def require_qwen35_transformers() -> Any:
    """Return the qualified Transformers module or fail before loading weights."""

    try:
        installed = importlib_metadata.version("transformers")
    except importlib_metadata.PackageNotFoundError as exc:
        raise Qwen35DependencyError(
            "QWEN35_TRANSFORMERS_MISSING: install the unified "
            "optional dependency profile"
        ) from exc
    if installed not in _QWEN35_TRANSFORMERS_SPECIFIER:
        raise Qwen35DependencyError(
            "QWEN35_TRANSFORMERS_VERSION_MISMATCH: "
            f"expected={QWEN35_TRANSFORMERS_SPECIFIER} actual={installed}; "
            "activate an environment installed with .[unified]"
        )
    module = import_module("transformers")
    missing = tuple(name for name in _REQUIRED_EXPORTS if not hasattr(module, name))
    if missing:
        raise Qwen35DependencyError(
            "QWEN35_TRANSFORMERS_EXPORT_MISSING: "
            f"version={installed} missing={list(missing)}"
        )
    return module


__all__ = (
    "QWEN35_TRANSFORMERS_SPECIFIER",
    "Qwen35DependencyError",
    "require_qwen35_transformers",
)
