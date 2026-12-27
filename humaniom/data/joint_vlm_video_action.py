"""Adapt paired visual streams for the Unified Reasoner."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from humaniom.data.collator import JointVLMVideoActionDataCollator
from humaniom.data.contracts import joint_vlm_video_action_v1_schema
from humaniom.data.streams import TrainingDataBundle


def adapt_video_action_bundle_for_joint_reasoner(
    bundle: TrainingDataBundle,
    *,
    processor_bundle: Any,
    third_view_id_start: int,
    first_view_id_start: int,
    config: dict[str, Any] | None = None,
) -> TrainingDataBundle:
    """Bind the paired stream to the visual Reasoner and generator."""
    if len(bundle.streams) != 1:
        raise ValueError("Unified-RG requires exactly one paired stream")
    source = bundle.primary_stream
    schema = joint_vlm_video_action_v1_schema(config, pad_token_id=processor_bundle.pad_token_id)
    execution = replace(
        source.execution,
        kind="paired_joint_batch",
        stream_names=(source.name,),
        routing_fields=("sample_valid", "source_id", "shape_bucket_id"),
    )
    fallback_sources = []
    reasoner_image_config = (config or {}).get("data", {}).get("reasoner", {}).get("image")
    camera_path = (config or {}).get('data', {}).get('optional_paths', {}).get('camera_info_path')
    if camera_path:
        camera_info = yaml.safe_load(Path(camera_path).read_text()) or {}
        fallback_sources = [str(row['dataset_mlp_name']) for row in camera_info.get('datasets', [])
                            if row.get('reasoner_first_view_fallback') is True]
    leaf_collator = JointVLMVideoActionDataCollator(
        schema,
        pad_token_id=processor_bundle.pad_token_id,
        processor_bundle=processor_bundle,
        third_view_id_start=third_view_id_start,
        first_view_id_start=first_view_id_start,
        first_view_fallback_sources=fallback_sources,
        unknown_view_id_start=int((config or {}).get('data', {}).get('views', {}).get('unknown_view_id_start', 128)),
        reasoner_image_config=reasoner_image_config,
    )
    collator_rebinder = getattr(source.collator, "with_base_collator", None)
    collator = collator_rebinder(leaf_collator) if callable(collator_rebinder) else leaf_collator
    reasoner_input = {
        "view_role": "all_third_person",
        "third_view_id_start": int(third_view_id_start),
        "first_view_id_start": int(first_view_id_start),
        "scope": "current_frame_only",
        "image_count_policy": "source_camera_role_v1",
        "processor": str(processor_bundle.source),
        "first_view_fallback_sources": fallback_sources,
        **({"image": dict(reasoner_image_config)} if reasoner_image_config is not None else {}),
        **({"image_source": "native_current_after_shared_augmentation",
            "private_sample_key": "_reasoner_current_images"} if reasoner_image_config is not None else {}),
    }

    stream = replace(source, collator=collator, batch_schema=schema, execution=execution)
    metadata = dict(bundle.metadata)
    for name in ("data_module_summary", "data_manifest"):
        payload = dict(metadata.get(name, {}))
        payload["batch_schema"] = schema.to_dict()
        payload["reasoner_input"] = dict(reasoner_input)
        metadata[name] = payload
    return replace(
        bundle,
        streams={source.name: stream},
        metadata=metadata,
        extras=dict(bundle.extras),
    )


__all__ = [
    "adapt_video_action_bundle_for_joint_reasoner",
]
