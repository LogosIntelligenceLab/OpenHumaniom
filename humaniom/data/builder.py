"""Typed DataModule facade for registered task data backends.

The formal data package owns runtime config, contracts, collation, and the
DataModule boundary. Backend construction is kept behind this facade so callers
do not depend on source-specific dataset implementations.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import Any

from humaniom.data.config import VideoActionDataConfig
from humaniom.data.execution import DataExecutionDescriptor, uses_shape_buckets
from humaniom.data.metadata import (
    batch_schema_from_data_config,
    data_build_context_from_data_config,
    data_manifest_from_data_config,
    required_robot_identities_from_dataset,
    summarize_data_module,
    validate_data_context_against_batch_schema,
)
from humaniom.data.streams import DataStream, TrainingDataBundle

_WAN_VIDEO_ACTION_BACKENDS = {
    "dataset_plan": (
        "humaniom.data.backends.multi_source_video_action:"
        "make_dataset_plan_supervised_action_data_module"
    ),
    "indexed_multi_source": (
        "humaniom.data.backends.indexed_multi_source_video_action:"
        "build_indexed_multi_source_data_module"
    ),
}

def _resolve_backend_builder(name: str) -> Callable[..., Mapping[str, Any]]:
    try:
        spec = _WAN_VIDEO_ACTION_BACKENDS[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown Wan video-action data backend {name!r}"
        ) from exc
    module_name, attribute = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), attribute)


def _default_wan_video_action_backend_builder(
    data_config: VideoActionDataConfig,
) -> Callable[..., Mapping[str, Any]]:
    """Resolve the backend for a validated plan, including single-source plans."""

    backend = str(data_config.backend or "auto").strip()
    if data_config.dataset_plan is None:
        raise ValueError(f"data backend {backend!r} requires data.plan or data.sources")
    return _resolve_backend_builder("dataset_plan" if backend == "auto" else backend)


def build_video_action_data_bundle(
    data_config: VideoActionDataConfig,
    *,
    include_eval: bool,
    backend_builder: Callable[..., Mapping[str, Any]] | None = None,
) -> TrainingDataBundle:
    """Build the current Wan video-action DataModule through a stable facade.

    `backend_builder` is injectable so contract tests do not need to import the
    heavyweight dataset stack. Production calls use the canonical backend
    implementation under :mod:`humaniom.data.backends`.
    """

    if not isinstance(data_config, VideoActionDataConfig):
        raise TypeError(
            "build_video_action_data_bundle requires VideoActionDataConfig; "
            f"got {type(data_config).__name__}"
        )

    context = data_build_context_from_data_config(data_config)
    schema = batch_schema_from_data_config(data_config)
    validate_data_context_against_batch_schema(context, schema)

    if backend_builder is None:
        backend_builder = _default_wan_video_action_backend_builder(data_config)
    raw_module = backend_builder(args=data_config, include_eval=include_eval)
    if not isinstance(raw_module, Mapping):
        raise TypeError(f"Data backend builder must return a mapping, got {type(raw_module).__name__}")

    resolved_context = data_build_context_from_data_config(data_config)
    if resolved_context != context:
        context = resolved_context
        validate_data_context_against_batch_schema(context, schema)

    required = ("train_dataset", "eval_dataset", "data_collator")
    missing = [key for key in required if key not in raw_module]
    if missing:
        raise ValueError(f"Data backend builder is missing required fields: {missing}")

    core = {key: raw_module[key] for key in required}
    required_robot_identities = required_robot_identities_from_dataset(
        core["train_dataset"]
    )
    summary = summarize_data_module(
        core,
        context,
        schema,
        required_robot_identities,
    )
    manifest = data_manifest_from_data_config(
        data_config,
        context,
        schema,
        summary,
        required_robot_identities,
    )
    extras = {key: value for key, value in raw_module.items() if key not in required}
    for split in ("train", "eval"):
        dataset = core[f"{split}_dataset"]
        dataset_buckets = getattr(dataset, "shape_buckets", None)
        if dataset_buckets is not None:
            extras.setdefault(
                f"{split}_shape_buckets",
                tuple(dataset_buckets),
            )
    execution_kind = str(data_config.execution_kind).strip()
    sampler_kind = "none"
    if data_config.dataset_plan is not None:
        sampler_kind = str(data_config.dataset_plan.sampling.strategy)
    bucketed = uses_shape_buckets(execution_kind, has_plan=data_config.dataset_plan is not None)
    execution = DataExecutionDescriptor(
        kind=execution_kind,
        stream_names=("main",),
        sampler_kind=sampler_kind,
        exposes_shape_buckets=bucketed,
        routing_fields=(
            "sample_valid",
            "training_mode",
            "source_id",
            "shape_bucket_id",
        ),
    )
    stream = DataStream(
        name="main",
        train_dataset=core["train_dataset"],
        eval_dataset=core["eval_dataset"],
        collator=core["data_collator"],
        batch_schema=schema,
        execution=execution,
    )
    return TrainingDataBundle(
        streams={"main": stream},
        data_build_context=context,
        metadata={
            "data_module_summary": summary,
            "data_manifest": manifest,
            "required_robot_identities": required_robot_identities,
        },
        extras=extras,
    )
