"""Text feature helpers for Wan video-action samples.

This module preserves the existing offline text embedding contract. It accepts
embedding tensors already present in the sample first, then optionally looks up
the task text in an external cache, and finally either raises or returns a zero
placeholder depending on ``require_text_embeddings``.
"""

from __future__ import annotations

import difflib
import torch

from humaniom.data.text.embeddings import normalize_text_embedding
from humaniom.data.video_action.text_aliases import TEXT_EMBEDDING_KEYS


def lookup_precomputed_text_embedding(text_embedding_store, task_text: str) -> torch.Tensor | None:
    """Lookup one stripped task prompt in the configured text embedding store."""

    if text_embedding_store is None:
        return None
    task_text = str(task_text or "").strip()
    return text_embedding_store.lookup_candidates([task_text] if task_text else [])


def extract_text_embedding(
    item: dict,
    *,
    text_embedding_store,
    use_precomputed_text_embeddings: bool,
    require_text_embeddings: bool,
    fallback_text_prompt: str,
    text_embed_dim: int,
    text_embedding_cache_path,
) -> torch.Tensor:
    """Resolve a sample text embedding without changing fallback semantics.

    Args:
        item: A dataset sample. Existing ``text_emb``/T5 fields win.
        text_embedding_store: Optional external cache with ``lookup_candidates``.
        use_precomputed_text_embeddings: Whether cache lookup is enabled.
        require_text_embeddings: Whether missing embeddings should raise.
        fallback_text_prompt: Prompt used only when the sample task text is empty.
        text_embed_dim: Width of the zero placeholder when embeddings are optional.
        text_embedding_cache_path: Reported in the missing-embedding error.

    Returns:
        A contiguous ``[L, D]`` text embedding tensor.
    """

    for key in TEXT_EMBEDDING_KEYS:
        value = item.get(key, None)
        if value is None:
            continue
        return normalize_text_embedding(value)

    task_text = str(item.get("task", "") or "").strip()
    lookup_text = task_text if task_text else fallback_text_prompt
    if use_precomputed_text_embeddings and lookup_text:
        embedding = lookup_precomputed_text_embedding(text_embedding_store, lookup_text)
        if embedding is not None:
            return embedding

    if require_text_embeddings:
        store_keys = list(text_embedding_store.keys()) if text_embedding_store is not None else []
        close_matches = difflib.get_close_matches(lookup_text, store_keys, n=3, cutoff=0.5)
        raise ValueError(
            "Offline text embedding is required but missing. "
            "Please populate sample fields (`text_emb` / `t5_text_embeddings`) "
            "or supply a prepared text embedding cache. "
            f"task={task_text!r}, lookup_text={lookup_text!r}, cache_path={text_embedding_cache_path!r}, "
            f"cache_keys={len(text_embedding_store) if text_embedding_store is not None else 0}, "
            f"close_matches={close_matches}"
        )

    return torch.zeros((1, int(text_embed_dim)), dtype=torch.float32)
