"""Static view, batch-video, and latent-grid contracts for shape buckets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


VIEW_CONTRACT_VERSION = "shape_bucket_view_v1"
BATCH_VIDEO_SHAPE_VERSION = "batch_video_shape_v1"
LATENT_GRID_CONTRACT_VERSION = "latent_grid_unresolved_v1"
UNRESOLVED_MODEL_GRID_SENTINEL = "__model_grid_unresolved_at_data_runtime__"


def _canonical_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return "blake2s:" + hashlib.blake2s(encoded.encode("utf-8")).hexdigest()


def _canonical_layout(value: str) -> str:
    layout = str(value or "time").strip().lower()
    if layout in {"tile", "tile_horizontal"}:
        return "tile_horizontal"
    if layout != "time":
        raise ValueError(f"Unsupported multiview_layout={value!r}")
    return layout


def _video_shape(
    *,
    channels: int,
    frames_per_view: int,
    view_count: int,
    height: int,
    width: int,
    multiview_layout: str,
) -> list[int]:
    frames = int(frames_per_view)
    views = int(view_count)
    if frames < 0 or views < 0:
        raise ValueError(
            f"Video shape requires non-negative frames/views, got frames={frames} views={views}"
        )
    if frames == 0:
        return [int(channels), 0, int(height), int(width)]
    if multiview_layout == "time":
        return [int(channels), int(frames * views), int(height), int(width)]
    return [int(channels), frames, int(height), int(width * views)]


def _field(
    *,
    dtype_category: str,
    presence: str,
    shape: Sequence[int] | None,
) -> dict[str, Any]:
    return {
        "dtype_category": str(dtype_category),
        "presence": str(presence),
        "shape": (
            [int(value) for value in shape]
            if shape is not None
            else {"status": "absent"}
        ),
    }


def _unresolved_grid_value() -> dict[str, str]:
    return {
        "status": "unresolved",
        "sentinel": UNRESOLVED_MODEL_GRID_SENTINEL,
    }


@dataclass(frozen=True)
class ShapeBucketContracts:
    """Canonical payloads and signatures attached to one shape bucket."""

    multiview_layout: str
    view_contract: Mapping[str, Any]
    view_signature: str
    batch_video_shape_contract: Mapping[str, Any]
    batch_video_shape_signature: str
    latent_grid_contract: Mapping[str, Any]
    latent_grid_signature: str


def build_shape_bucket_contracts(
    *,
    context_camera_keys: Sequence[str],
    target_camera_keys: Sequence[str],
    context_view_id_contracts: Sequence[Mapping[str, Any]],
    target_view_id_contracts: Sequence[Mapping[str, Any]],
    height: int,
    width: int,
    multiview_layout: str,
    shuffle_multiview_order: bool,
    is_train_split: bool,
    current_video_num_frames: int,
    sparse_history_video_num_frames: int,
    future_video_num_frames: int,
) -> ShapeBucketContracts:
    """Build static contracts without decoding a dataset sample.

    Model/VAE grid information is intentionally unresolved here because the
    data runtime does not own the selected model artifacts.  The explicit
    sentinel prevents a pre-VAE input shape from being presented as a resolved
    latent or transformer grid.
    """

    context_keys = [str(key) for key in context_camera_keys]
    target_keys = [str(key) for key in target_camera_keys]
    if not context_keys or len(set(context_keys)) != len(context_keys):
        raise ValueError(
            "DATA_PLAN_SHAPE_CONTRACT_CONTEXT_KEYS_INVALID: context camera keys must be non-empty and unique"
        )
    if not target_keys or len(set(target_keys)) != len(target_keys):
        raise ValueError(
            "DATA_PLAN_SHAPE_CONTRACT_TARGET_KEYS_INVALID: target camera keys must be non-empty and unique"
        )
    missing_target_keys = [key for key in target_keys if key not in set(context_keys)]
    if missing_target_keys:
        raise ValueError(
            "DATA_PLAN_SHAPE_CONTRACT_TARGET_KEYS_INVALID: "
            f"target keys are outside context keys: {missing_target_keys}"
        )
    if len(context_view_id_contracts) != len(context_keys):
        raise ValueError("Context view-id contracts must align with context camera keys")
    if len(target_view_id_contracts) != len(target_keys):
        raise ValueError("Target view-id contracts must align with target camera keys")

    layout = _canonical_layout(multiview_layout)
    context_views = len(context_keys)
    target_views = len(target_keys)
    if layout != "time" and context_views != target_views:
        raise ValueError(
            "tile_horizontal requires identical context and target view counts"
        )
    shuffle_active = bool(
        shuffle_multiview_order
        and is_train_split
        and layout == "time"
        and context_views > 1
    )
    view_contract = {
        "algorithm_version": VIEW_CONTRACT_VERSION,
        "context_camera_keys": context_keys,
        "target_camera_keys": target_keys,
        "context_view_ids": [dict(value) for value in context_view_id_contracts],
        "target_view_ids": [dict(value) for value in target_view_id_contracts],
        "view_counts": {
            "context": int(context_views),
            "target": int(target_views),
            "current": int(context_views),
            "sparse_history": (
                int(context_views) if int(sparse_history_video_num_frames) > 0 else 0
            ),
            "future": int(target_views),
        },
        "multiview_layout": layout,
        "shuffle_policy": {
            "configured": bool(shuffle_multiview_order),
            "active_for_split": shuffle_active,
            "split": "train" if is_train_split else "eval",
            "algorithm": (
                "python_random_shuffle_context_specs_v1"
                if shuffle_active
                else "static_configured_order_v1"
            ),
            "target_order_follows_context_permutation": bool(shuffle_active),
        },
    }
    view_signature = _canonical_digest(view_contract)

    current_shape = _video_shape(
        channels=3,
        frames_per_view=int(current_video_num_frames),
        view_count=context_views,
        height=height,
        width=width,
        multiview_layout=layout,
    )
    sparse_shape = _video_shape(
        channels=3,
        frames_per_view=int(sparse_history_video_num_frames),
        view_count=context_views,
        height=height,
        width=width,
        multiview_layout=layout,
    )
    future_shape = _video_shape(
        channels=3,
        frames_per_view=int(future_video_num_frames),
        view_count=target_views,
        height=height,
        width=width,
        multiview_layout=layout,
    )
    if layout == "time":
        primary_shape = [
            3,
            int(sparse_shape[1] + current_shape[1] + future_shape[1]),
            int(height),
            int(width),
        ]
    else:
        primary_shape = [
            3,
            int(
                sparse_history_video_num_frames
                + current_video_num_frames
                + future_video_num_frames
            ),
            int(height),
            int(width * context_views),
        ]

    batch_fields = {
        "current_video": _field(
            dtype_category="floating_video",
            presence="required",
            shape=current_shape,
        ),
        "current_view_indices": _field(
            dtype_category="integer_view_index",
            presence="required",
            shape=[current_shape[1]],
        ),
        "current_video_is_pad": _field(
            dtype_category="boolean_mask",
            presence="required",
            shape=[current_shape[1]],
        ),
        "sparse_history_video": _field(
            dtype_category="floating_video",
            presence="required_empty_allowed",
            shape=sparse_shape,
        ),
        "sparse_history_view_indices": _field(
            dtype_category="integer_view_index",
            presence="required_empty_allowed",
            shape=[sparse_shape[1]],
        ),
        "sparse_history_video_is_pad": _field(
            dtype_category="boolean_mask",
            presence="required_empty_allowed",
            shape=[sparse_shape[1]],
        ),
        "future_video": _field(
            dtype_category="floating_video",
            presence="required",
            shape=future_shape,
        ),
        "future_view_indices": _field(
            dtype_category="integer_view_index",
            presence="required",
            shape=[future_shape[1]],
        ),
        "future_video_is_pad": _field(
            dtype_category="boolean_mask",
            presence="required",
            shape=[future_shape[1]],
        ),
        "future_video_loss_mask": _field(
            dtype_category="boolean_mask",
            presence="required",
            shape=[future_shape[1]],
        ),
        "primary_video": _field(
            dtype_category="floating_video",
            presence="derived_forward_input",
            shape=primary_shape,
        ),
    }
    # Keep the absent fields in the published shape fingerprint used by G1.
    for key, dtype in (
        ("video", "floating_video"),
        ("view_indices", "integer_view_index"),
        ("video_is_pad", "boolean_mask"),
        ("xy", "floating_coordinate"),
        ("type", "integer_category"),
        ("image_size", "floating_coordinate"),
        ("xy_norm", "floating_coordinate"),
    ):
        batch_fields[f"goal_reference_{key}"] = _field(dtype_category=dtype, presence="absent", shape=None)
    batch_video_shape_contract = {
        "algorithm_version": BATCH_VIDEO_SHAPE_VERSION,
        "per_view_size": {"height": int(height), "width": int(width)},
        "multiview_layout": layout,
        "fields": batch_fields,
        "presence_contract": {
            "goal_point_enabled": False,
            "goal_reference_enabled": False,
            "draw_goal_on_current": False,
        },
    }
    batch_video_shape_signature = _canonical_digest(batch_video_shape_contract)

    unresolved = {
        "status": "unresolved",
        "sentinel": UNRESOLVED_MODEL_GRID_SENTINEL,
        "reason": "selected VAE/transformer grid contract is unavailable in the data runtime",
        "required_inputs": [
            "vae.scale_factor_temporal",
            "vae.scale_factor_spatial",
            "transformer.patch_size",
        ],
    }
    latent_branches = {}
    for field_name in (
        "current_video",
        "sparse_history_video",
        "future_video",
        "primary_video",
        "goal_reference_video",
    ):
        field_contract = batch_fields[field_name]
        if field_contract["presence"] == "absent":
            latent_branches[field_name] = {
                "presence": "absent",
                "input_shape": {"status": "absent"},
                "vae_latent_shape": {"status": "absent"},
                "transformer_patch_grid": {"status": "absent"},
                "token_count": {"status": "absent"},
            }
            continue
        latent_branches[field_name] = {
            "presence": field_contract["presence"],
            "input_shape": field_contract["shape"],
            "forward_consumption": (
                "primary_video_encoder_input"
                if field_name == "primary_video"
                else "model_policy_dependent"
            ),
            "vae_latent_shape": _unresolved_grid_value(),
            "transformer_patch_grid": _unresolved_grid_value(),
            "token_count": _unresolved_grid_value(),
        }
    latent_grid_contract = {
        "algorithm_version": LATENT_GRID_CONTRACT_VERSION,
        "model_grid_resolution": unresolved,
        "branches": latent_branches,
    }
    latent_grid_signature = _canonical_digest(latent_grid_contract)
    return ShapeBucketContracts(
        multiview_layout=layout,
        view_contract=view_contract,
        view_signature=view_signature,
        batch_video_shape_contract=batch_video_shape_contract,
        batch_video_shape_signature=batch_video_shape_signature,
        latent_grid_contract=latent_grid_contract,
        latent_grid_signature=latent_grid_signature,
    )


__all__ = [
    "BATCH_VIDEO_SHAPE_VERSION",
    "LATENT_GRID_CONTRACT_VERSION",
    "ShapeBucketContracts",
    "UNRESOLVED_MODEL_GRID_SENTINEL",
    "VIEW_CONTRACT_VERSION",
    "build_shape_bucket_contracts",
]
