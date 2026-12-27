"""Lazy public facade for stable humaniom data contracts and builders."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from humaniom.data.builder import (
        build_video_action_data_bundle,
    )
    from humaniom.data.config import (
        VideoActionDataConfig,
        WanVideoDataConfig,
    )
    from humaniom.data.contracts import (
        BatchField,
        BatchSchema,
        DataBuildContext,
        DataPipelineConfig,
        DataSourceConfig,
        data_build_context_from_config,
        video_action_v2_schema,
    )
    from humaniom.data.execution import DataExecutionDescriptor
    from humaniom.data.streams import DataStream, TrainingDataBundle

_EXPORT_MODULES = {
    "BatchField": "humaniom.data.contracts",
    "BatchSchema": "humaniom.data.contracts",
    "DataBuildContext": "humaniom.data.contracts",
    "DataPipelineConfig": "humaniom.data.contracts",
    "DataSourceConfig": "humaniom.data.contracts",
    "DataExecutionDescriptor": "humaniom.data.execution",
    "DataStream": "humaniom.data.streams",
    "TrainingDataBundle": "humaniom.data.streams",
    "VideoActionDataConfig": "humaniom.data.config",
    "WanVideoDataConfig": "humaniom.data.config",
    "build_video_action_data_bundle": "humaniom.data.builder",
    "data_build_context_from_config": "humaniom.data.contracts",
    "video_action_v2_schema": "humaniom.data.contracts",
}


def __getattr__(name: str) -> object:
    try:
        module_name = _EXPORT_MODULES[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORT_MODULES))


__all__ = sorted(_EXPORT_MODULES)
