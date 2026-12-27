"""Typed runtime configuration and source manifests."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from humaniom.data.config.dataset_plan import (
        DATASET_PLAN_KIND,
        DATASET_PLAN_VERSION,
        DataPlanError,
        DatasetPlan,
        RepoSamplingPolicy,
        SamplingPlan,
        SourceBinding,
        SourceSamplingPolicy,
        SplitPolicy,
        VideoSize,
        load_dataset_plan,
        resolve_source_sizes,
    )
    from humaniom.data.config.runtime import (
        SourceActionRuntimeProfile,
        SourceRuntimeProfile,
        SourceVideoRuntimeProfile,
        VideoActionDataConfig,
        WanVideoDataConfig,
        canonical_video_transform,
    )
    from humaniom.data.config.runtime_factory import (
        build_video_action_data_config,
    )
    from humaniom.data.config.source import (
        LeRobotSourceConfig,
        source_manifest_from_binding,
        SourceManifest,
    )

_EXPORT_MODULES = {
    "DATASET_PLAN_KIND": "humaniom.data.config.dataset_plan",
    "DATASET_PLAN_VERSION": "humaniom.data.config.dataset_plan",
    "DataPlanError": "humaniom.data.config.dataset_plan",
    "DatasetPlan": "humaniom.data.config.dataset_plan",
    "RepoSamplingPolicy": "humaniom.data.config.dataset_plan",
    "SamplingPlan": "humaniom.data.config.dataset_plan",
    "SourceBinding": "humaniom.data.config.dataset_plan",
    "SourceSamplingPolicy": "humaniom.data.config.dataset_plan",
    "SplitPolicy": "humaniom.data.config.dataset_plan",
    "VideoSize": "humaniom.data.config.dataset_plan",
    "load_dataset_plan": "humaniom.data.config.dataset_plan",
    "resolve_source_sizes": "humaniom.data.config.dataset_plan",
    "SourceActionRuntimeProfile": "humaniom.data.config.runtime",
    "SourceRuntimeProfile": "humaniom.data.config.runtime",
    "SourceVideoRuntimeProfile": "humaniom.data.config.runtime",
    "VideoActionDataConfig": "humaniom.data.config.runtime",
    "WanVideoDataConfig": "humaniom.data.config.runtime",
    "canonical_video_transform": "humaniom.data.config.runtime",
    "build_video_action_data_config": "humaniom.data.config.runtime_factory",
    "SourceManifest": "humaniom.data.config.source",
    "LeRobotSourceConfig": "humaniom.data.config.source",
    "source_manifest_from_binding": "humaniom.data.config.source",
}


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value

__all__ = [
    "DATASET_PLAN_KIND",
    "DATASET_PLAN_VERSION",
    "DataPlanError",
    "DatasetPlan",
    "RepoSamplingPolicy",
    "SamplingPlan",
    "SourceManifest",
    "SourceBinding",
    "SourceActionRuntimeProfile",
    "SourceRuntimeProfile",
    "SourceSamplingPolicy",
    "SourceVideoRuntimeProfile",
    "SplitPolicy",
    "LeRobotSourceConfig",
    "VideoSize",
    "VideoActionDataConfig",
    "WanVideoDataConfig",
    "build_video_action_data_config",
    "canonical_video_transform",
    "load_dataset_plan",
    "source_manifest_from_binding",
    "resolve_source_sizes",
]
