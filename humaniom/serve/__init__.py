"""Unified checkpoint-to-policy serving API."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .policy import Policy

__all__ = ["Policy"]


def __getattr__(name: str) -> type[Policy]:
    if name == "Policy":
        from .policy import Policy

        globals()[name] = Policy
        return Policy
    raise AttributeError(name)
