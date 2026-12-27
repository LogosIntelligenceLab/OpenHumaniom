"""Self-description helpers for offline text embedding caches."""

from __future__ import annotations

from pathlib import Path


SCHEMA = "humaniom.text_embedding_cache.v1"


def cache_manifest_path(cache_path: Path) -> Path:
    """Return the producer manifest inside the indexed cache."""
    return cache_path / "producer_manifest.json"
