from __future__ import annotations

from typing import Any


def _iter_close_children(obj: Any):
    for attr in (
        "base_dataset",
        "dataset",
        "lerobot_dataset",
        "text_embedding_store",
        "reader",
        "_reader",
        "source_store",
        "action_transform",
        "state_transform",
        "_humaniom_source_store",
    ):
        child = getattr(obj, attr, None)
        if child is not None:
            yield child
    for attr in ("datasets", "_datasets"):
        children = getattr(obj, attr, None)
        if children:
            yield from list(children)


def close_dataset_tree(root: Any) -> int:
    """Best-effort post-order close for a dataset tree."""

    stack = [(root, False)]
    seen: set[int] = set()
    ordered: list[Any] = []
    while stack:
        obj, expanded = stack.pop()
        if obj is None:
            continue
        obj_id = id(obj)
        if expanded:
            ordered.append(obj)
            continue
        if obj_id in seen:
            continue
        seen.add(obj_id)
        stack.append((obj, True))
        for child in _iter_close_children(obj):
            stack.append((child, False))

    closed = 0
    for obj in ordered:
        for attr in (
            "_video_reader_cache",
            "_reader_cache",
            "_all_arrays",
            "_episodes_cache",
            "_bad_episode_ids",
            "_bad_video_paths",
            "_bad_parquet_paths",
        ):
            cache = getattr(obj, attr, None)
            if cache is not None and hasattr(cache, "clear"):
                try:
                    cache.clear()
                except Exception:
                    pass
        for method_name in ("shutdown", "close"):
            method = getattr(obj, method_name, None)
            if not callable(method):
                continue
            try:
                method()
                closed += 1
            except Exception:
                pass
            break
    return int(closed)
