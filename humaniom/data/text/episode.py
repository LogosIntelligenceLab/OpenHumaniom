"""Shared episode instruction lookup for static coverage and LeRobot readers."""

from collections.abc import Mapping, Sequence
from typing import Any


def _lookup_task(index, task_index):
    try:
        return str(task_index[int(index)]).strip()
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing task index {index!r} in episode metadata") from exc


def episode_task(row: Mapping[str, Any], task_index: Mapping[int, str]) -> str:
    values = normalize_task_values(row.get("tasks"), task_index)
    if values:
        text = values[0]
        if text.isdecimal() and int(text) in task_index:
            return str(task_index[int(text)]).strip()
        return text
    text = str(row.get("task", "") or "").strip()
    if text:
        return text
    if "task_index" in row:
        return _lookup_task(row["task_index"], task_index)
    return str(task_index.get(0, "") or "").strip()


def normalize_task_values(
    values: Any,
    task_index: Mapping[int, str],
) -> list[str]:
    if values is None:
        return []
    if isinstance(values, (str, int)):
        values = [values]
    if not isinstance(values, Sequence) or isinstance(values, (bytes, bytearray)):
        return []
    result: list[str] = []
    for value in values:
        if isinstance(value, Mapping):
            text = str(value.get("task", value.get("text", "")) or "").strip()
            if not text and value.get("task_index") is not None:
                text = _lookup_task(value["task_index"], task_index)
        elif isinstance(value, int):
            text = _lookup_task(value, task_index)
        else:
            text = str(value or "").strip()
        if text:
            result.append(text)
    return result
