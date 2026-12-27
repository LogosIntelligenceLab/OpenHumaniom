"""Canonical project environment variable helpers."""

from __future__ import annotations

import os


PROJECT_ENV_PREFIX = "HUMANIOM_"


def project_env_name(suffix: str) -> str:
    """Return the canonical environment variable name for a project suffix."""

    normalized = str(suffix).strip().upper()
    if not normalized or not normalized.replace("_", "").isalnum():
        raise ValueError(f"Invalid project environment suffix: {suffix!r}")
    return f"{PROJECT_ENV_PREFIX}{normalized}"


def get_project_env(suffix: str, default: str | None = None) -> str | None:
    """Return a canonical project variable or ``default`` when it is unset."""

    return os.environ.get(project_env_name(suffix), default)


def require_project_env(suffix: str) -> str:
    """Return a required launch variable, raising KeyError if it is missing."""
    return os.environ[project_env_name(suffix)]


def set_project_env(suffix: str, value: object, *, overwrite: bool = True) -> str:
    """Set the canonical variable and return its string value."""

    canonical_name = project_env_name(suffix)
    if not overwrite:
        existing = os.environ.get(canonical_name)
        if existing is not None:
            return existing
    resolved = str(value)
    os.environ[canonical_name] = resolved
    return resolved
