"""Lazy registry for training and evaluation tasks."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from typing import Any, Iterator, Mapping


_TASK_PLUGINS = {
    "joint_vlm_video_action": (
        "humaniom.tasks.joint_vlm_video_action.plugin:get_task_plugin"
    ),
}
_SCOPED_TASK_PLUGINS: ContextVar[Mapping[str, str]] = ContextVar(
    "humaniom_scoped_task_plugins",
    default={},
)


def _plugin_specs() -> dict[str, str]:
    return {
        **_TASK_PLUGINS,
        **dict(_SCOPED_TASK_PLUGINS.get()),
    }


def get_task_plugin(name: str) -> Any:
    normalized = str(name).strip().lower()
    spec = _plugin_specs().get(normalized)
    if spec is None:
        raise ValueError(f"Unknown task {name!r}")
    module_name, attribute = spec.split(":", 1)
    plugin = getattr(import_module(module_name), attribute)()
    if str(plugin.name) != normalized:
        raise TypeError(
            f"Task plugin {spec} declares name={plugin.name!r}, "
            f"expected {normalized!r}"
        )
    return plugin


def task_artifact_requirements(name: str, config=None):
    """Resolve checkpoint metadata from a registered task."""
    normalized = str(name).strip().lower()
    plugin = get_task_plugin(normalized)
    resolve = getattr(plugin, "resolve_artifact_requirements", None)
    if config is not None and resolve is not None:
        return resolve(config)
    return plugin.artifact_requirements()


def registered_tasks() -> tuple[str, ...]:
    return tuple(sorted(_plugin_specs()))


@contextmanager
def temporary_task_plugin(
    name: str,
    plugin_path: str,
) -> Iterator[None]:
    """Install a context-local task entry for canonical integration tests."""

    normalized = str(name).strip().lower()
    if not normalized:
        raise ValueError("Temporary task name must be non-empty")
    if normalized in _TASK_PLUGINS:
        raise ValueError(
            f"Cannot replace production task plugin {normalized!r}"
        )
    current = dict(_SCOPED_TASK_PLUGINS.get())
    if normalized in current:
        raise ValueError(
            f"Temporary task plugin {normalized!r} is already registered"
        )
    token = _SCOPED_TASK_PLUGINS.set(
        {**current, normalized: str(plugin_path)}
    )
    try:
        yield
    finally:
        _SCOPED_TASK_PLUGINS.reset(token)
