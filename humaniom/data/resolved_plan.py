"""Resolved DatasetPlan semantics and self-describing artifact payloads.

This module combines the user-facing DatasetPlan with source-scoped episode
membership, shape buckets, the fixed batch contract, and the finite training
schedule. It does not read dataset samples or depend on Trainer classes.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from humaniom.contracts.model_grid import ModelGridContract
from humaniom.data.config import VideoActionDataConfig
from humaniom.data.sampling import (
    CONCAT_EPOCH_ALGORITHM_VERSION,
    MIXED_BUCKET_ALGORITHM_VERSION,
    WEIGHTED_CYCLE_ALGORITHM_VERSION,
    ConcatEpochBatchSampler,
    HierarchicalIIDBatchSampler,
    MixedBucketBatchSampler,
    MixedShapeBucket,
    ShapeBucket,
    WeightedCycleBatchSampler,
    concat_microbatches_for_optimizer_steps,
)
from humaniom.data.text.coverage import (
    TEXT_COVERAGE_ALGORITHM_VERSION,
    build_text_coverage_contract,
)


_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCHEMA_VERSION = 1
_CANONICALIZATION_VERSION = 1
_POOL_ALGORITHM_VERSION = "resolved_sample_membership_v2"
_SAMPLE_MEMBERSHIP_ALGORITHM_VERSION = "resolved_dataset_indices_v1"
_VIDEO_PIPELINE_ALGORITHM_VERSION = "source_fixed_resolution_v1"
_RUNTIME_DATASET_IDENTITY_VERSION = "resolved_runtime_dataset_v1"
_RESOLVED_LATENT_GRID_VERSION = "latent_grid_resolved_v1"


@dataclass(frozen=True)
class ResolvedDataPlanRunContext:
    """Small non-Trainer context required to resolve batch and schedule artifacts."""

    model_grid: ModelGridContract
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    world_size: int
    gradient_accumulation_steps: int
    max_steps: int | None
    train_epochs: float | None
    mixed_source_batch: bool = False
    source_alpha: float = 0.6
    min_source_probability: float = 0.0


def canonical_payload_digest(payload: Any) -> str:
    """Hash one finite JSON payload with the project canonicalization rules."""

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return "blake2s:" + hashlib.blake2s(encoded).hexdigest()


def build_episode_pool_identity(
    episode_pool_summary: Mapping[str, Any],
    *,
    split: str,
    clip_anchor_stride: int = 1,
    clip_anchor_stride_by_source: Mapping[str, int] | None = None,
    sample_memberships: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return the canonical semantic identity for one resolved sample pool.

    The identity intentionally excludes sampling weights, batch policy, video
    resolution, and filesystem locations.  It is therefore suitable for
    binding artifacts such as action norms to the exact train membership.  The
    final clip-anchor membership is represented by the portable repo content,
    reader semantics, episode membership, repo order, and anchor-stride policy.
    """

    normalized_split = str(split).strip().lower()
    if normalized_split not in {"train", "eval"}:
        raise ValueError(
            "DATA_PLAN_POOL_SPLIT_INVALID: split must be 'train' or 'eval', "
            f"got {split!r}"
        )
    resolved_stride = int(clip_anchor_stride)
    if resolved_stride <= 0:
        raise ValueError(
            "DATA_PLAN_POOL_CLIP_ANCHOR_STRIDE_INVALID: clip_anchor_stride "
            f"must be positive, got {clip_anchor_stride!r}"
        )
    source_strides = clip_anchor_stride_by_source or {}
    if normalized_split == "eval":
        resolved_stride = 1
        source_strides = {}
    pool_sources = {
        str(item.get("source_id")): dict(item)
        for item in episode_pool_summary.get("sources", []) or []
        if isinstance(item, Mapping) and item.get("source_id") is not None
    }
    payload = _pool_payload(
        pool_sources,
        split=normalized_split,
        clip_anchor_stride=resolved_stride,
        clip_anchor_stride_by_source=source_strides,
        sample_memberships=sample_memberships,
    )
    return {
        "digest": canonical_payload_digest(payload),
        "canonical_payload": payload,
    }


def build_resolved_data_plan(
    data_config: VideoActionDataConfig,
    data_module: Mapping[str, Any],
    run_context: ResolvedDataPlanRunContext,
) -> dict[str, Any] | None:
    """Build a JSON-safe ResolvedDataPlan after concrete datasets exist."""

    plan = data_config.dataset_plan
    if plan is None:
        return None

    train_buckets = tuple(_module_get(data_module, "train_shape_buckets", ()) or ())
    train_dataset = _module_get(data_module, "train_dataset", None)
    mixed_train_buckets = tuple(
        _module_get(data_module, "train_mixed_shape_buckets", ())
        or getattr(train_dataset, "mixed_shape_buckets", ())
        or ()
    )
    eval_buckets = tuple(_module_get(data_module, "eval_shape_buckets", ()) or ())
    episode_pool_summary = dict(
        _module_get(data_module, "episode_pool_summary", {}) or {}
    )
    pool_sources = {
        str(item.get("source_id")): dict(item)
        for item in episode_pool_summary.get("sources", [])
        if isinstance(item, Mapping) and item.get("source_id") is not None
    }
    train_sample_memberships = dict(
        _module_get(data_module, "train_sample_memberships", {}) or {}
    )
    if not train_sample_memberships:
        train_sample_memberships = build_shape_bucket_sample_memberships(
            train_buckets,
            split="train",
            clip_anchor_stride=int(data_config.clip_anchor_stride),
            clip_anchor_stride_by_source=data_config.clip_anchor_stride_by_source,
        )
    eval_sample_memberships = dict(
        _module_get(data_module, "eval_sample_memberships", {}) or {}
    )
    eval_from_train_subset = bool(
        _module_get(data_module, "eval_from_train_subset", False)
    )
    if not eval_sample_memberships and eval_buckets:
        eval_sample_memberships = build_shape_bucket_sample_memberships(
            eval_buckets,
            split="eval",
            clip_anchor_stride=1,
        )
    train_pool = build_episode_pool_identity(
        episode_pool_summary,
        split="train",
        clip_anchor_stride=int(data_config.clip_anchor_stride),
        clip_anchor_stride_by_source=data_config.clip_anchor_stride_by_source,
        sample_memberships=train_sample_memberships,
    )
    eval_pool = (
        dict(train_pool)
        if eval_from_train_subset
        else build_episode_pool_identity(
            episode_pool_summary,
            split="eval",
            clip_anchor_stride=1,
            sample_memberships=eval_sample_memberships,
        )
    )
    text_contract = dict(
        _module_get(data_module, "text_coverage_contract", {}) or {}
    )
    if not text_contract:
        text_contract = build_text_coverage_contract(
            data_config,
            episode_pool_summary,
        )

    model_grid = _resolve_model_grid_contract(run_context)
    train_bucket_summary = _shape_bucket_summary(
        train_buckets,
        data_config=data_config,
        model_grid=model_grid,
        split="train",
    )
    eval_bucket_summary = _shape_bucket_summary(
        eval_buckets,
        data_config=data_config,
        model_grid=model_grid,
        split="eval",
    )
    shape_bucket_summary = {
        "schema_version": _SCHEMA_VERSION,
        "algorithm_version": "shape_bucket_summary_v1",
        "train": train_bucket_summary,
        "eval": eval_bucket_summary,
    }

    video_pipeline_payload = _video_pipeline_payload(
        data_config,
        model_grid=model_grid,
        train_buckets=train_bucket_summary,
        eval_buckets=eval_bucket_summary,
    )
    video_pipeline_digest = canonical_payload_digest(video_pipeline_payload)

    fixed_batch_plan = _fixed_batch_plan(run_context)
    resolved_train_buckets = _resolved_runtime_buckets(
        train_buckets,
        train_bucket_summary,
    )
    resolved_eval_buckets = _resolved_runtime_buckets(
        eval_buckets,
        eval_bucket_summary,
    )
    runtime_sampler_identities = {
        "train": _runtime_dataset_identity(
            split="train",
            pool_identity=train_pool,
            video_pipeline_digest=video_pipeline_digest,
            model_grid=model_grid,
            fixed_batch_plan=fixed_batch_plan,
            buckets=train_bucket_summary,
        ),
        "eval": _runtime_dataset_identity(
            split="eval",
            pool_identity=eval_pool,
            video_pipeline_digest=video_pipeline_digest,
            model_grid=model_grid,
            fixed_batch_plan=fixed_batch_plan,
            buckets=eval_bucket_summary,
        ),
    }
    sampling_summary = _sampling_summary(
        plan=plan,
        train_buckets=resolved_train_buckets,
        mixed_train_buckets=mixed_train_buckets,
        fixed_batch_plan=fixed_batch_plan,
        run_context=run_context,
        runtime_dataset_identity_digest=runtime_sampler_identities["train"][
            "digest"
        ],
    )
    sampling_payload = sampling_summary["canonical_payload"]
    sampling_digest = canonical_payload_digest(sampling_payload)
    sampling_summary = {
        **sampling_summary,
        "digest": sampling_digest,
    }
    runtime_sampler_identities["train"]["sampler_digest"] = sampling_summary[
        "runtime_sampler_identity_digest"
    ]
    runtime_sampler_identities["eval"]["sampler_digest"] = (
        _eval_sampler_identity_digest(
            plan=plan,
            eval_buckets=resolved_eval_buckets,
            fixed_batch_plan=fixed_batch_plan,
            runtime_dataset_identity_digest=runtime_sampler_identities["eval"][
                "digest"
            ],
        )
    )

    split_summary = _split_summary(
        plan=plan,
        pool_sources=pool_sources,
        train_buckets=train_buckets,
        eval_buckets=eval_buckets,
    )
    source_membership = {
        "train_source_ids": [
            item["source_id"]
            for item in split_summary["sources"]
            if int(item["train_sample_count"]) > 0
        ],
        "eval_source_ids": [
            item["source_id"]
            for item in split_summary["sources"]
            if int(item["eval_episode_count"]) > 0
            or int(item["eval_sample_count"]) > 0
        ],
    }

    resolved_payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_versions": {
            "pool": _POOL_ALGORITHM_VERSION,
            "sample_membership": _SAMPLE_MEMBERSHIP_ALGORITHM_VERSION,
            "text_coverage": TEXT_COVERAGE_ALGORITHM_VERSION,
            "video_pipeline": _VIDEO_PIPELINE_ALGORITHM_VERSION,
            "concat_sampling": CONCAT_EPOCH_ALGORITHM_VERSION,
            "mixed_bucket_sampling": MIXED_BUCKET_ALGORITHM_VERSION,
            "weighted_sampling": WEIGHTED_CYCLE_ALGORITHM_VERSION,
        },
        "source_plan": plan.to_dict(include_provenance=True),
        "source_plan_intent_digest": plan.digest(),
        "eval_membership_source": (
            "train_pool" if eval_from_train_subset else "source_split"
        ),
        "source_membership": source_membership,
        "split_summary": split_summary,
        "train_pool": train_pool,
        "eval_pool": eval_pool,
        "text_coverage": text_contract["coverage"],
        "text_embedding_producer": text_contract["producer"],
        "video_pipeline": {
            "digest": video_pipeline_digest,
            "canonical_payload": video_pipeline_payload,
        },
        "shape_buckets": shape_bucket_summary,
        "fixed_batch_plan": fixed_batch_plan,
        "runtime_sampler_identities": runtime_sampler_identities,
        "sampling": sampling_summary,
        "epoch_semantics": sampling_summary["epoch_semantics"],
        "train_limit": sampling_summary["train_limit"],
        "artifact_references": {
            "action_norm": _portable_artifact_reference(data_config.norm_path),
            "state_norm": _portable_artifact_reference(data_config.state_norm_path),
            "text_embeddings": _portable_artifact_reference(
                data_config.text_embedding_cache_path
            ),
        },
    }
    if data_config.source_runtime_profiles:
        resolved_payload["source_runtime_profiles"] = {
            "schema": "humaniom.source_runtime_profiles.v1",
            "profiles": {
                source_id: profile.to_dict()
                for source_id, profile in sorted(
                    data_config.source_runtime_profiles.items()
                )
            },
        }
    dataset_plan_digest = canonical_payload_digest(resolved_payload)
    return {
        "version": _SCHEMA_VERSION,
        "schema": "humaniom.resolved_data_plan.v1",
        "dataset_plan_digest": dataset_plan_digest,
        "resolved": resolved_payload,
    }


def apply_resolved_data_plan_runtime(
    data_module: Mapping[str, Any],
    artifact: Mapping[str, Any] | None,
) -> None:
    """Apply resolved bucket and sampler identities to runtime datasets.

    Every rank calls this after resolving the plan.  Artifact writing remains a
    rank-zero concern, but sampler construction must consume the same resolved
    model/grid, pool-membership, and fixed-batch identity on every rank.
    """

    if not artifact:
        return
    resolved = dict(artifact.get("resolved") or {})
    shape_buckets = dict(resolved.get("shape_buckets") or {})
    runtime_identities = dict(resolved.get("runtime_sampler_identities") or {})
    video_pipeline = dict(resolved.get("video_pipeline") or {})
    resolved_plan_digest = str(artifact.get("dataset_plan_digest") or "")

    for split, dataset_key, buckets_key in (
        ("train", "train_dataset", "train_shape_buckets"),
        ("eval", "eval_dataset", "eval_shape_buckets"),
    ):
        dataset = _module_get(data_module, dataset_key, None)
        if dataset is None:
            continue
        records = tuple(shape_buckets.get(split, ()) or ())
        current_buckets = tuple(getattr(dataset, "shape_buckets", ()) or ())
        resolved_buckets = _resolved_runtime_buckets(current_buckets, records)
        dataset.shape_buckets = resolved_buckets
        if hasattr(dataset, "_buckets_by_source"):
            dataset._buckets_by_source = {
                int(source.source_idx): tuple(
                    bucket
                    for bucket in resolved_buckets
                    if int(bucket.source_index) == int(source.source_idx)
                )
                for source in getattr(dataset, "sources", ())
            }

        runtime_identity = dict(runtime_identities.get(split) or {})
        dataset.dataset_plan_digest = str(runtime_identity.get("digest") or "")
        dataset.runtime_sampler_identity_digest = runtime_identity.get(
            "sampler_digest"
        )
        dataset.resolved_data_plan_digest = resolved_plan_digest
        dataset.video_pipeline_digest = video_pipeline.get("digest")
        dataset.resolved_pool_identity = dict(resolved.get(f"{split}_pool") or {})
        if resolved.get("sampling", {}).get("canonical_payload", {}).get("data_curriculum") is not None:
            raise ValueError("Cannot activate a retired data_curriculum plan")

        extras = getattr(data_module, "extras", None)
        if isinstance(extras, dict):
            extras[buckets_key] = resolved_buckets
            if split == "train" and hasattr(dataset, "sampling_summary"):
                extras["sampling_summary"] = dataset.sampling_summary
        elif isinstance(data_module, dict):
            data_module[buckets_key] = resolved_buckets
            if split == "train" and hasattr(dataset, "sampling_summary"):
                data_module["sampling_summary"] = dataset.sampling_summary


def _module_get(data_module: Mapping[str, Any], key: str, default: Any) -> Any:
    try:
        return data_module.get(key, default)
    except (AttributeError, KeyError):
        return default


def _sample_index_membership(indices: Sequence[int]) -> dict[str, Any]:
    if isinstance(indices, range):
        canonical_payload = {
            "kind": "range",
            "start": int(indices.start),
            "stop": int(indices.stop),
            "step": int(indices.step),
        }
        return {
            "sample_count": int(len(indices)),
            "digest": canonical_payload_digest(canonical_payload),
            "canonical_payload": canonical_payload,
        }

    digest = hashlib.blake2s()
    digest.update(b"resolved_dataset_index_sequence_v1:")
    sample_count = 0
    for value in indices:
        digest.update(str(int(value)).encode("ascii"))
        digest.update(b",")
        sample_count += 1
    return {
        "sample_count": int(sample_count),
        "digest": "blake2s:" + digest.hexdigest(),
        "canonical_payload": {
            "kind": "sequence_digest",
            "sample_count": int(sample_count),
        },
    }


def build_source_sample_membership(
    *,
    source_id: str,
    split: str,
    clip_anchor_stride: int,
    repo_index_memberships: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Resolve actual post-filter/post-stride source-local dataset indices."""

    grouped: dict[str, list[dict[str, Any]]] = {}
    for raw_membership in repo_index_memberships:
        repo_id = str(raw_membership.get("repo_id", ""))
        indices = raw_membership.get("indices")
        if not repo_id or not isinstance(indices, Sequence):
            continue
        membership = _sample_index_membership(indices)
        anchor_identity = raw_membership.get("anchor_identity")
        if isinstance(anchor_identity, Mapping):
            membership["anchor_identity"] = dict(anchor_identity)
        if int(membership["sample_count"]) <= 0:
            continue
        grouped.setdefault(repo_id, []).append(membership)

    repositories: list[dict[str, Any]] = []
    total_samples = 0
    for repo_id in sorted(grouped):
        memberships = sorted(
            grouped[repo_id],
            key=lambda item: str(item["digest"]),
        )
        repo_sample_count = sum(
            int(item["sample_count"]) for item in memberships
        )
        total_samples += repo_sample_count
        repositories.append(
            {
                "repo_id": repo_id,
                "sample_count": int(repo_sample_count),
                "index_memberships": memberships,
            }
        )

    has_complete_anchor_identity = all(
        "anchor_identity" in membership
        for memberships in grouped.values()
        for membership in memberships
    )
    canonical_payload = {
        "schema_version": _SCHEMA_VERSION,
        "algorithm_version": _SAMPLE_MEMBERSHIP_ALGORITHM_VERSION,
        "status": (
            "resolved_actual_clip_anchors"
            if has_complete_anchor_identity
            else "resolved_dataset_indices_anchor_mapping_unavailable"
        ),
        "source_id": str(source_id),
        "split": str(split),
        "clip_anchor_stride": int(clip_anchor_stride),
        "sample_count": int(total_samples),
        "repositories": repositories,
    }
    return {
        "digest": canonical_payload_digest(canonical_payload),
        "canonical_payload": canonical_payload,
    }


def build_shape_bucket_sample_memberships(
    buckets: Sequence[ShapeBucket],
    *,
    split: str,
    clip_anchor_stride: int,
    clip_anchor_stride_by_source: Mapping[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build exact pool membership while excluding shape and exposure policy."""

    grouped: dict[str, list[dict[str, Any]]] = {}
    source_strides = (clip_anchor_stride_by_source or {}) if split == "train" else {}
    for bucket in buckets:
        grouped.setdefault(str(bucket.source_id), []).append(
            {
                "repo_id": str(bucket.repo_id),
                "indices": bucket.indices,
            }
        )
    return {
        source_id: build_source_sample_membership(
            source_id=source_id,
            split=split,
            clip_anchor_stride=source_strides.get(source_id, clip_anchor_stride),
            repo_index_memberships=memberships,
        )
        for source_id, memberships in sorted(grouped.items())
    }


def _pool_payload(
    pool_sources: Mapping[str, Mapping[str, Any]],
    *,
    split: str,
    clip_anchor_stride: int,
    clip_anchor_stride_by_source: Mapping[str, int],
    sample_memberships: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    member_key = f"{split}_episode_ids"
    sources: list[dict[str, Any]] = []
    for source_id in sorted(pool_sources):
        source_stride = clip_anchor_stride_by_source.get(source_id, clip_anchor_stride)
        source = pool_sources[source_id]
        repositories: list[dict[str, Any]] = []
        sample_membership_repositories: list[dict[str, Any]] = []
        for raw_repo in source.get("repositories", []) or []:
            if not isinstance(raw_repo, Mapping):
                continue
            member_ids = sorted(int(value) for value in raw_repo.get(member_key, []) or [])
            if not member_ids:
                continue
            source_kind = str(raw_repo.get("source_kind", "lerobot"))
            repo_id = str(raw_repo.get("repo_id", ""))
            repo_ordinal = int(raw_repo.get("repo_ordinal", len(repositories)))
            source_semantics = raw_repo.get("source_semantics")
            dataset_revision = raw_repo.get("dataset_revision")
            repository = {
                "source_kind": source_kind,
                "repo_id": repo_id,
                "repo_ordinal": repo_ordinal,
                "source_semantics": source_semantics,
                "dataset_revision": dataset_revision,
                "member_kind": "episode_id",
                "member_ids": member_ids,
            }
            repositories.append(repository)
            sample_membership_repositories.append(
                {
                    "source_kind": source_kind,
                    "repo_id": repo_id,
                    "repo_ordinal": repo_ordinal,
                    "source_semantics_digest": canonical_payload_digest(
                        source_semantics
                    ),
                    "dataset_revision_digest": (
                        dataset_revision.get("digest")
                        if isinstance(dataset_revision, Mapping)
                        else canonical_payload_digest(dataset_revision)
                    ),
                    "episode_membership_digest": canonical_payload_digest(
                        {
                            "member_kind": "episode_id",
                            "member_ids": member_ids,
                        }
                    ),
                }
            )
        if repositories:
            resolved_membership = (
                sample_memberships.get(source_id)
                if sample_memberships is not None
                else None
            )
            if resolved_membership is None and sample_memberships is not None:
                raise ValueError(
                    "DATA_PLAN_POOL_SAMPLE_MEMBERSHIP_MISSING: "
                    f"source_id={source_id!r} split={split!r}"
                )
            if resolved_membership is not None:
                membership_contract = resolved_membership.get(
                    "canonical_payload",
                    {},
                )
                if not isinstance(membership_contract, Mapping):
                    raise ValueError(
                        "DATA_PLAN_POOL_SAMPLE_MEMBERSHIP_INVALID: "
                        f"source_id={source_id!r} split={split!r}"
                    )
                if (
                    str(membership_contract.get("source_id", "")) != source_id
                    or str(membership_contract.get("split", "")) != split
                    or int(membership_contract.get("clip_anchor_stride", -1))
                    != source_stride
                ):
                    raise ValueError(
                        "DATA_PLAN_POOL_SAMPLE_MEMBERSHIP_INVALID: "
                        f"source_id={source_id!r} split={split!r} stride={source_stride}"
                    )
            if resolved_membership is None:
                membership_payload = {
                    "schema_version": _SCHEMA_VERSION,
                    "algorithm_version": "policy_bound_membership_fallback_v1",
                    "status": "actual_dataset_indices_unavailable",
                    "source_id": source_id,
                    "split": split,
                    "clip_anchor_stride": source_stride,
                    "ordered_repositories": sorted(
                        sample_membership_repositories,
                        key=lambda item: (
                            int(item["repo_ordinal"]),
                            item["source_kind"],
                            item["repo_id"],
                        ),
                    ),
                }
                resolved_membership = {
                    "digest": canonical_payload_digest(membership_payload),
                    "canonical_payload": membership_payload,
                }
            sources.append(
                {
                    "source_id": source_id,
                    "sample_membership": dict(resolved_membership),
                    "repositories": sorted(
                        repositories,
                        key=lambda item: (
                            int(item["repo_ordinal"]),
                            item["source_kind"],
                            item["repo_id"],
                        ),
                    ),
                }
            )
    return {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": _POOL_ALGORITHM_VERSION,
        "split": split,
        "sources": sources,
    }


def _resolve_model_grid_contract(
    run_context: ResolvedDataPlanRunContext,
) -> dict[str, Any]:
    if not isinstance(run_context.model_grid, ModelGridContract):
        raise TypeError(
            "ResolvedDataPlanRunContext.model_grid must be ModelGridContract"
        )
    # This v1 training receipt seeds the sampler. Changing its serialized
    # shape changes the sample order and breaks exact resume.
    grid = run_context.model_grid
    return {
        **grid.to_dict(),
        "spatial_divisor": {"height": grid.height_multiple, "width": grid.width_multiple},
        "vae_scale_factor_spatial": grid.spatial_downsample,
        "vae_scale_factor_temporal": grid.temporal_downsample,
        "transformer_patch_size": {
            "temporal": grid.patch_size_t, "height": grid.patch_size_h, "width": grid.patch_size_w,
        },
        "model_variant": grid.variant or None,
    }


def _positive_optional_int(value: Any) -> int | None:
    try:
        resolved = int(value)
    except (TypeError, ValueError):
        return None
    return resolved if resolved > 0 else None


def _shape_bucket_summary(
    buckets: Sequence[ShapeBucket],
    *,
    data_config: VideoActionDataConfig,
    model_grid: Mapping[str, Any],
    split: str,
) -> list[dict[str, Any]]:
    return [
        _shape_bucket_record(
            bucket,
            data_config=data_config,
            model_grid=model_grid,
            split=split,
        )
        for bucket in sorted(buckets, key=lambda item: str(item.id))
    ]


def _shape_bucket_record(
    bucket: ShapeBucket,
    *,
    data_config: VideoActionDataConfig,
    model_grid: Mapping[str, Any],
    split: str,
) -> dict[str, Any]:
    view_signature = str(getattr(bucket, "view_signature", "source_fixed_v1"))
    shape_payload = {
        "height": int(bucket.height),
        "width": int(bucket.width),
        "video_num_frames": int(data_config.video_num_frames),
        "current_video_num_frames": int(data_config.current_video_num_frames),
        "sparse_history_video_num_frames": int(
            data_config.sparse_history_video_num_frames
        ),
        "future_video_num_frames": int(data_config.future_video_num_frames),
        "multiview_layout": str(data_config.multiview_layout),
        "view_signature": view_signature,
    }
    batch_video_shape_payload = getattr(bucket, "batch_video_shape_contract", None)
    if not isinstance(batch_video_shape_payload, Mapping):
        batch_video_shape_payload = {
            "algorithm_version": "resolved_plan_batch_shape_fallback_v1",
            "fields": {
                "primary_video": {
                    "presence": "derived_forward_input",
                    "shape": [
                        3,
                        int(data_config.video_num_frames),
                        int(bucket.height),
                        int(bucket.width),
                    ],
                }
            },
            **shape_payload,
        }
    else:
        batch_video_shape_payload = dict(batch_video_shape_payload)
    raw_batch_signature = str(
        getattr(bucket, "batch_video_shape_signature", "") or ""
    )
    batch_video_shape_signature = (
        raw_batch_signature
        if raw_batch_signature not in {"", "unresolved"}
        else canonical_payload_digest(batch_video_shape_payload)
    )
    latent_payload, latent_grid_signature = _resolved_latent_grid_contract(
        bucket,
        model_grid=model_grid,
        batch_video_shape_contract=batch_video_shape_payload,
    )
    record = {
        "id": str(bucket.id),
        "split": split,
        "source_id": str(bucket.source_id),
        "repo_id": str(bucket.repo_id),
        "sample_count": int(bucket.sample_count),
        "sample_membership_digest": _index_membership_digest(bucket.indices),
        "per_view_size": {
            "height": int(bucket.height),
            "width": int(bucket.width),
        },
        "view_signature": view_signature,
        "batch_video_shape_signature": batch_video_shape_signature,
        "batch_video_shape_payload": batch_video_shape_payload,
        "latent_grid_signature": latent_grid_signature,
        "latent_grid_payload": latent_payload,
    }
    action_signature = str(getattr(bucket, "action_signature", "") or "")
    action_contract = getattr(bucket, "action_contract", None)
    if action_signature not in {"", "unresolved"}:
        record["action_signature"] = action_signature
        record["action_contract"] = dict(action_contract or {})
    return record


def _resolved_latent_grid_contract(
    bucket: ShapeBucket,
    *,
    model_grid: Mapping[str, Any],
    batch_video_shape_contract: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    raw_contract = getattr(bucket, "latent_grid_contract", None)
    raw_signature = str(getattr(bucket, "latent_grid_signature", "") or "")
    if str(model_grid.get("status")) != "resolved":
        payload = (
            dict(raw_contract)
            if isinstance(raw_contract, Mapping)
            else {
                "algorithm_version": "latent_grid_unresolved_v1",
                "model_grid_resolution": dict(model_grid),
            }
        )
        signature = (
            raw_signature
            if raw_signature not in {"", "unresolved"}
            else canonical_payload_digest(payload)
        )
        return payload, signature

    spatial_scale = _positive_optional_int(model_grid.get("spatial_downsample"))
    temporal_scale = _positive_optional_int(model_grid.get("temporal_downsample"))
    patch_t = _positive_optional_int(model_grid.get("patch_size_t"))
    patch_h = _positive_optional_int(model_grid.get("patch_size_h"))
    patch_w = _positive_optional_int(model_grid.get("patch_size_w"))
    if None in {spatial_scale, temporal_scale, patch_t, patch_h, patch_w}:
        raise ValueError(
            "DATA_VIDEO_MODEL_GRID_UNRESOLVED: resolved model grid is missing VAE or transformer factors"
        )

    fields = dict(batch_video_shape_contract.get("fields") or {})
    branch_names = (
        "current_video",
        "sparse_history_video",
        "future_video",
        "primary_video",
        "goal_reference_video",
    )
    branches: dict[str, Any] = {}
    for field_name in branch_names:
        field = dict(fields.get(field_name) or {})
        presence = str(field.get("presence", "absent"))
        input_shape = field.get("shape")
        if presence == "absent" or not isinstance(input_shape, Sequence):
            branches[field_name] = {
                "presence": presence,
                "input_shape": {"status": "absent"},
                "vae_latent_shape": {"status": "absent"},
                "transformer_patch_grid": {"status": "absent"},
                "token_count": {"status": "absent"},
            }
            continue
        if len(input_shape) != 4:
            raise ValueError(
                "DATA_VIDEO_MODEL_GRID_SHAPE_INVALID: "
                f"bucket={bucket.id!r} field={field_name!r} shape={input_shape!r}"
            )
        _, frames, height, width = (int(value) for value in input_shape)
        if height % int(spatial_scale) or width % int(spatial_scale):
            raise ValueError(
                "DATA_VIDEO_SIZE_DIVISIBILITY: "
                f"bucket={bucket.id!r} field={field_name!r} size={height}x{width} "
                f"spatial_downsample={spatial_scale}"
            )
        latent_frames = (
            0
            if frames <= 0
            else (int(frames) - 1) // int(temporal_scale) + 1
        )
        latent_height = int(height) // int(spatial_scale)
        latent_width = int(width) // int(spatial_scale)
        patch_grid = {
            "temporal": int(latent_frames) // int(patch_t),
            "height": int(latent_height) // int(patch_h),
            "width": int(latent_width) // int(patch_w),
        }
        branches[field_name] = {
            "presence": presence,
            "input_shape": [3, int(frames), int(height), int(width)],
            "vae_latent_shape": {
                "channels": "model_owned",
                "frames": int(latent_frames),
                "height": int(latent_height),
                "width": int(latent_width),
            },
            "transformer_patch_grid": patch_grid,
            "token_count": int(
                patch_grid["temporal"]
                * patch_grid["height"]
                * patch_grid["width"]
            ),
        }
    payload = {
        "algorithm_version": _RESOLVED_LATENT_GRID_VERSION,
        "model_grid_resolution": {
            "status": "resolved",
            "contract": dict(model_grid),
        },
        "branches": branches,
    }
    return payload, canonical_payload_digest(payload)


def _resolved_runtime_buckets(
    buckets: Sequence[ShapeBucket],
    records: Sequence[Mapping[str, Any]],
) -> tuple[ShapeBucket, ...]:
    records_by_id = {str(record.get("id")): record for record in records}
    resolved: list[ShapeBucket] = []
    for bucket in buckets:
        record = records_by_id.get(str(bucket.id))
        if record is None:
            raise ValueError(
                "DATA_PLAN_RUNTIME_BUCKET_MISSING: "
                f"resolved contract is missing bucket_id={bucket.id!r}"
            )
        resolved.append(
            replace(
                bucket,
                batch_video_shape_signature=str(
                    record["batch_video_shape_signature"]
                ),
                latent_grid_signature=str(record["latent_grid_signature"]),
                batch_video_shape_contract=dict(
                    record.get("batch_video_shape_payload") or {}
                ),
                latent_grid_contract=dict(record.get("latent_grid_payload") or {}),
                action_signature=str(
                    record.get("action_signature")
                    or getattr(bucket, "action_signature", "unresolved")
                ),
                action_contract=(
                    dict(record.get("action_contract") or {})
                    if record.get("action_signature")
                    else getattr(bucket, "action_contract", None)
                ),
            )
        )
    return tuple(resolved)


def _index_membership_digest(indices: Sequence[int]) -> str:
    if isinstance(indices, range):
        return canonical_payload_digest(
            {
                "kind": "range",
                "start": int(indices.start),
                "stop": int(indices.stop),
                "step": int(indices.step),
            }
        )
    digest = hashlib.blake2s()
    digest.update(b"sequence_v1:")
    for value in indices:
        digest.update(str(int(value)).encode("ascii"))
        digest.update(b",")
    return "blake2s:" + digest.hexdigest()


def _video_pipeline_payload(
    data_config: VideoActionDataConfig,
    *,
    model_grid: Mapping[str, Any],
    train_buckets: Sequence[Mapping[str, Any]],
    eval_buckets: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    shape_contracts: dict[tuple[str, str, str], dict[str, Any]] = {}
    for bucket in (*train_buckets, *eval_buckets):
        key = (
            str(bucket["source_id"]),
            str(bucket["repo_id"]),
            str(bucket["view_signature"]),
        )
        shape_contracts[key] = {
            "source_id": str(bucket["source_id"]),
            "repo_id": str(bucket["repo_id"]),
            "per_view_size": dict(bucket["per_view_size"]),
            "view_signature": str(bucket["view_signature"]),
            "batch_video_shape_signature": str(
                bucket["batch_video_shape_signature"]
            ),
            "latent_grid_signature": str(bucket["latent_grid_signature"]),
        }
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": _VIDEO_PIPELINE_ALGORITHM_VERSION,
        "default_size": {
            "height": int(data_config.video_height),
            "width": int(data_config.video_width),
        },
        "source_sizes": {
            str(source_id): {
                "height": int(size.height),
                "width": int(size.width),
            }
            for source_id, size in sorted(data_config.source_sizes.items())
        },
        "temporal_and_geometry": {
            "video_backend": data_config.video_backend,
            "video_fps": float(data_config.video_fps),
            "video_num_frames": int(data_config.video_num_frames),
            "current_video_num_frames": int(data_config.current_video_num_frames),
            "sparse_history_video_num_frames": int(
                data_config.sparse_history_video_num_frames
            ),
            "future_video_num_frames": int(data_config.future_video_num_frames),
            "clip_anchor_stride": int(data_config.clip_anchor_stride),
            "multiview_layout": str(data_config.multiview_layout),
            "shuffle_multiview_order": bool(data_config.shuffle_multiview_order),
            "vla_transform": str(data_config.vla_transform),
            "use_batched_video_transforms": False,  # Frozen plan fingerprint.
        },
        "model_grid_contract": dict(model_grid),
        "shape_contracts": [shape_contracts[key] for key in sorted(shape_contracts)],
    }
    if data_config.clip_anchor_stride_by_source:
        payload["temporal_and_geometry"]["clip_anchor_stride_by_source"] = data_config.clip_anchor_stride_by_source
    if data_config.source_runtime_profiles:
        payload["source_runtime_profiles"] = {
            source_id: profile.to_dict()
            for source_id, profile in sorted(
                data_config.source_runtime_profiles.items()
            )
        }
    return payload


def _fixed_batch_plan(
    run_context: ResolvedDataPlanRunContext,
) -> dict[str, Any]:
    world_size = max(int(run_context.world_size), 1)
    per_device_train = max(int(run_context.per_device_train_batch_size), 1)
    per_device_eval = max(int(run_context.per_device_eval_batch_size), 1)
    return {
        "mode": "fixed_samples",
        "per_device_train": per_device_train,
        "per_device_eval": per_device_eval,
        "world_size": world_size,
        "global_train": int(per_device_train * world_size),
        "global_eval": int(per_device_eval * world_size),
        "gradient_accumulation_steps": max(
            int(run_context.gradient_accumulation_steps),
            1,
        ),
        "concat_tail_policy": "masked_padding",
        "effective_exposure_excludes_padding": True,
        "dynamic_batch_size": False,
        "token_budget": False,
    }


def _sampling_summary(
    *,
    plan: Any,
    train_buckets: Sequence[ShapeBucket],
    mixed_train_buckets: Sequence[MixedShapeBucket],
    fixed_batch_plan: Mapping[str, Any],
    run_context: ResolvedDataPlanRunContext,
    runtime_dataset_identity_digest: str,
) -> dict[str, Any]:
    strategy = str(plan.sampling.strategy)
    if strategy == "hierarchical_iid":
        steps = int(run_context.max_steps or 0)
        total = steps * int(fixed_batch_plan["gradient_accumulation_steps"])
        sampler = HierarchicalIIDBatchSampler(
            train_buckets, batch_size=int(fixed_batch_plan["per_device_train"]),
            world_size=int(fixed_batch_plan["world_size"]), rank=0, seed=plan.sampling.seed,
            num_microbatches=total, dataset_plan_digest=runtime_dataset_identity_digest,
        )
        limit = {"mode": "max_steps", "max_steps": steps, "train_epochs": None}
        return {
            "strategy": strategy, "epoch_semantics": "none", "train_limit": limit,
            "runtime_sampler_identity_digest": "blake2s:" + sampler.sampling_digest,
            "canonical_payload": {
                "schema_version": _SCHEMA_VERSION, "canonicalization_version": _CANONICALIZATION_VERSION,
                "algorithm_version": sampler.algorithm_version, "strategy": strategy, "epoch_semantics": "none",
                "seed": plan.sampling.seed, "fixed_batch_plan": dict(fixed_batch_plan), "train_limit": limit,
                "planned_optimizer_steps": steps, "planned_total_microbatches": total,
                "target_bucket_share": {b.id: 1 / len(train_buckets) for b in train_buckets},
                "episode_counts": {b.id: len(b.episode_lengths) for b in train_buckets},
                "shape_buckets": _sampling_bucket_identity(train_buckets),
                "runtime_dataset_identity_digest": runtime_dataset_identity_digest,
            },
        }
    if strategy == "weighted_cycle":
        return _weighted_sampling_summary(
            plan=plan,
            train_buckets=train_buckets,
            fixed_batch_plan=fixed_batch_plan,
            run_context=run_context,
            runtime_dataset_identity_digest=runtime_dataset_identity_digest,
        )
    if strategy == "concat_epoch":
        if run_context.mixed_source_batch and mixed_train_buckets:
            return _mixed_sampling_summary(
                plan=plan,
                train_buckets=mixed_train_buckets,
                fixed_batch_plan=fixed_batch_plan,
                run_context=run_context,
                runtime_dataset_identity_digest=runtime_dataset_identity_digest,
            )
        return _concat_sampling_summary(
            plan=plan,
            train_buckets=train_buckets,
            fixed_batch_plan=fixed_batch_plan,
            run_context=run_context,
            runtime_dataset_identity_digest=runtime_dataset_identity_digest,
        )
    raise ValueError(f"DATA_PLAN_SAMPLING_STRATEGY_INVALID: {strategy!r}")


def _mixed_sampling_summary(
    *,
    plan: Any,
    train_buckets: Sequence[MixedShapeBucket],
    fixed_batch_plan: Mapping[str, Any],
    run_context: ResolvedDataPlanRunContext,
    runtime_dataset_identity_digest: str,
) -> dict[str, Any]:
    sampler = MixedBucketBatchSampler(
        train_buckets,
        batch_size=int(fixed_batch_plan["per_device_train"]),
        world_size=int(fixed_batch_plan["world_size"]),
        rank=0,
        seed=int(plan.sampling.seed),
        source_alpha=float(run_context.source_alpha),
        min_source_probability=float(run_context.min_source_probability),
        dataset_plan_digest=runtime_dataset_identity_digest,
        deferred_commit=False,
    )
    grad_accum = int(fixed_batch_plan["gradient_accumulation_steps"])
    max_steps = int(run_context.max_steps or 0)
    train_epochs = float(run_context.train_epochs or 0.0)
    epoch_microbatches = int(sampler.full_epoch_microbatches)
    if max_steps > 0:
        train_limit = {
            "mode": "max_steps",
            "max_steps": max_steps,
            "train_epochs": None,
        }
        planned_optimizer_steps = max_steps
        total_microbatches = concat_microbatches_for_optimizer_steps(
            epoch_microbatches=epoch_microbatches,
            gradient_accumulation_steps=grad_accum,
            optimizer_steps=max_steps,
        )
    else:
        train_limit = {
            "mode": "train_epochs",
            "max_steps": None,
            "train_epochs": train_epochs,
        }
        optimizer_steps_per_epoch = int(
            math.ceil(epoch_microbatches / grad_accum)
        )
        planned_optimizer_steps = int(
            math.ceil(train_epochs * optimizer_steps_per_epoch)
        )
        total_microbatches = concat_microbatches_for_optimizer_steps(
            epoch_microbatches=epoch_microbatches,
            gradient_accumulation_steps=grad_accum,
            optimizer_steps=planned_optimizer_steps,
        )

    full_epochs, partial_epoch = divmod(total_microbatches, epoch_microbatches)
    epoch_schedule = sampler._epoch_schedule(0)
    planned_bucket_microbatches: Counter[str] = Counter(
        {
            bucket_id: int(count * full_epochs)
            for bucket_id, count in sampler.bucket_batch_counts.items()
        }
    )
    planned_bucket_microbatches.update(epoch_schedule[:partial_epoch])
    global_batch = int(fixed_batch_plan["global_train"])
    source_probabilities = sampler.source_probabilities
    expected_source_exposures: Counter[str] = Counter()
    for bucket_id, microbatches in planned_bucket_microbatches.items():
        for source_id, probability in source_probabilities[bucket_id].items():
            expected_source_exposures[source_id] += (
                float(microbatches) * global_batch * float(probability)
            )
    source_lengths: Counter[str] = Counter()
    for bucket in train_buckets:
        for source in bucket.sources:
            source_lengths[source.source_id] += int(source.sample_count)
    expected_pool_coverage = {
        source_id: (
            float(expected_source_exposures.get(source_id, 0.0))
            / float(source_length)
            if source_length > 0
            else None
        )
        for source_id, source_length in sorted(source_lengths.items())
    }
    canonical_payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": MIXED_BUCKET_ALGORITHM_VERSION,
        "strategy": "mixed_bucket_epoch",
        "epoch_semantics": "stochastic_source_cover",
        "seed": int(plan.sampling.seed),
        "fixed_batch_plan": dict(fixed_batch_plan),
        "train_limit": train_limit,
        "planned_optimizer_steps": planned_optimizer_steps,
        "gradient_accumulation_steps": grad_accum,
        "planned_total_microbatches": total_microbatches,
        "planned_total_sample_exposures": int(
            total_microbatches * global_batch
        ),
        "planned_bucket_microbatches": dict(
            sorted(planned_bucket_microbatches.items())
        ),
        "expected_source_exposures": {
            source_id: float(exposure)
            for source_id, exposure in sorted(
                expected_source_exposures.items()
            )
        },
        "expected_pool_coverage": expected_pool_coverage,
        "epoch_microbatches": epoch_microbatches,
        "video_only_ratio": 0.0,  # Part of the persisted sampling identity.
        "navigation_ratio": None,  # Frozen sampler metadata.
        "source_alpha": float(run_context.source_alpha),
        "min_source_probability": float(
            run_context.min_source_probability
        ),
        "within_bucket_source_probabilities": source_probabilities,
        "batch_bucket_policy": "one_semantic_bucket",
        "batch_resolution_policy": "random_reference_source_preset",
        "mixed_shape_buckets": _mixed_sampling_bucket_identity(train_buckets),
        "runtime_dataset_identity_digest": runtime_dataset_identity_digest,
    }
    return {
        "strategy": "mixed_bucket_epoch",
        "epoch_semantics": canonical_payload["epoch_semantics"],
        "train_limit": train_limit,
        "runtime_sampler_identity_digest": "blake2s:"
        + sampler.sampling_digest,
        "canonical_payload": canonical_payload,
    }


def _weighted_sampling_summary(
    *,
    plan: Any,
    train_buckets: Sequence[ShapeBucket],
    fixed_batch_plan: Mapping[str, Any],
    run_context: ResolvedDataPlanRunContext,
    runtime_dataset_identity_digest: str,
) -> dict[str, Any]:
    max_steps = run_context.max_steps
    if max_steps is None or int(max_steps) <= 0:
        raise ValueError(
            "DATA_PLAN_WEIGHTED_REQUIRES_MAX_STEPS: weighted_cycle requires max_steps > 0"
        )
    max_steps = int(max_steps)
    grad_accum = int(fixed_batch_plan["gradient_accumulation_steps"])
    total_microbatches = int(max_steps * grad_accum)
    sampler = WeightedCycleBatchSampler(
        train_buckets,
        batch_size=int(fixed_batch_plan["per_device_train"]),
        world_size=int(fixed_batch_plan["world_size"]),
        rank=0,
        seed=int(plan.sampling.seed),
        cycle_microbatches=int(plan.sampling.cycle_microbatches or 100),
        num_microbatches=total_microbatches,
        gradient_accumulation_steps=grad_accum,
        planned_optimizer_steps=max_steps,
        source_weights=dict(plan.sampling.source_weights or {}),
        dataset_plan_digest=runtime_dataset_identity_digest,
        deferred_commit=False,
    )
    bucket_microbatches = _weighted_bucket_microbatch_counts(
        sampler,
        total_microbatches,
    )
    bucket_by_id = {str(bucket.id): bucket for bucket in train_buckets}
    source_microbatches: Counter[str] = Counter()
    for bucket_id, count in bucket_microbatches.items():
        source_microbatches[str(bucket_by_id[bucket_id].source_id)] += int(count)
    global_batch = int(fixed_batch_plan["global_train"])
    source_exposures = {
        source_id: int(count * global_batch)
        for source_id, count in sorted(source_microbatches.items())
    }
    source_lengths = _source_sample_counts(train_buckets)
    expected_coverage = {
        source_id: (
            float(source_exposures.get(source_id, 0)) / int(source_length)
            if int(source_length) > 0
            else None
        )
        for source_id, source_length in sorted(source_lengths.items())
    }
    target_source_share = {
        key: float(value)
        for key, value in sorted(sampler.source_probabilities.items())
    }
    exact_source_share = {
        source_id: float(count) / total_microbatches
        for source_id, count in sorted(source_microbatches.items())
    }
    canonical_payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": WEIGHTED_CYCLE_ALGORITHM_VERSION,
        "strategy": "weighted_cycle",
        "epoch_semantics": "none",
        "seed": int(plan.sampling.seed),
        "fixed_batch_plan": dict(fixed_batch_plan),
        "cycle_microbatches": int(plan.sampling.cycle_microbatches or 100),
        "source_weights": {
            key: float(value)
            for key, value in sorted((plan.sampling.source_weights or {}).items())
        },
        "target_source_share": target_source_share,
        "target_bucket_share": {
            key: float(value)
            for key, value in sorted(sampler.bucket_probabilities.items())
        },
        "planned_optimizer_steps": max_steps,
        "gradient_accumulation_steps": grad_accum,
        "planned_total_microbatches": total_microbatches,
        "planned_total_sample_exposures": int(total_microbatches * global_batch),
        "planned_bucket_microbatches": dict(sorted(bucket_microbatches.items())),
        "planned_source_microbatches": dict(sorted(source_microbatches.items())),
        "planned_source_exposures": source_exposures,
        "exact_source_share": exact_source_share,
        "expected_pool_coverage": expected_coverage,
        "shape_buckets": _sampling_bucket_identity(train_buckets),
        "runtime_dataset_identity_digest": runtime_dataset_identity_digest,
    }
    return {
        "strategy": "weighted_cycle",
        "epoch_semantics": "none",
        "train_limit": {
            "mode": "max_steps",
            "max_steps": max_steps,
            "train_epochs": None,
        },
        "runtime_sampler_identity_digest": "blake2s:" + sampler.sampling_digest,
        "canonical_payload": canonical_payload,
    }


def _weighted_bucket_microbatch_counts(
    sampler: WeightedCycleBatchSampler,
    total_microbatches: int,
) -> dict[str, int]:
    state = sampler.state_dict()
    counts: Counter[str] = Counter()
    remaining = int(total_microbatches)
    while remaining > 0:
        state = sampler._ensure_cycle(state)
        schedule = list(state["cycle_schedule"])
        offset = int(state.get("cycle_offset", 0))
        take = min(remaining, len(schedule) - offset)
        counts.update(str(value) for value in schedule[offset : offset + take])
        remaining -= take
        if take < len(schedule) - offset:
            break
        state["cycle_index"] = int(state.get("cycle_index", 0)) + 1
        state["cycle_offset"] = 0
        state["cycle_schedule"] = []
    return dict(counts)


def _concat_sampling_summary(
    *,
    plan: Any,
    train_buckets: Sequence[ShapeBucket],
    fixed_batch_plan: Mapping[str, Any],
    run_context: ResolvedDataPlanRunContext,
    runtime_dataset_identity_digest: str,
) -> dict[str, Any]:
    sampler = ConcatEpochBatchSampler(
        train_buckets,
        batch_size=int(fixed_batch_plan["per_device_train"]),
        world_size=int(fixed_batch_plan["world_size"]),
        rank=0,
        seed=int(plan.sampling.seed),
        dataset_plan_digest=runtime_dataset_identity_digest,
        deferred_commit=False,
    )
    grad_accum = int(fixed_batch_plan["gradient_accumulation_steps"])
    max_steps = int(run_context.max_steps or 0)
    train_epochs = float(run_context.train_epochs or 0.0)
    epoch_microbatches = int(len(sampler))
    if max_steps > 0:
        train_limit = {
            "mode": "max_steps",
            "max_steps": max_steps,
            "train_epochs": None,
        }
        planned_optimizer_steps = max_steps
        total_microbatches = concat_microbatches_for_optimizer_steps(
            epoch_microbatches=epoch_microbatches,
            gradient_accumulation_steps=grad_accum,
            optimizer_steps=max_steps,
        )
    else:
        train_limit = {
            "mode": "train_epochs",
            "max_steps": None,
            "train_epochs": train_epochs,
        }
        optimizer_steps_per_epoch = int(
            math.ceil(epoch_microbatches / grad_accum)
        )
        planned_optimizer_steps = int(
            math.ceil(train_epochs * optimizer_steps_per_epoch)
        )
        total_microbatches = concat_microbatches_for_optimizer_steps(
            epoch_microbatches=epoch_microbatches,
            gradient_accumulation_steps=grad_accum,
            optimizer_steps=planned_optimizer_steps,
        )

    bucket_microbatches, bucket_exposures = _concat_bucket_plan_counts(
        sampler,
        train_buckets=train_buckets,
        total_microbatches=total_microbatches,
    )
    bucket_by_id = {str(bucket.id): bucket for bucket in train_buckets}
    source_microbatches: Counter[str] = Counter()
    for bucket_id, count in bucket_microbatches.items():
        source_microbatches[str(bucket_by_id[bucket_id].source_id)] += int(count)
    source_exposures: Counter[str] = Counter()
    for bucket_id, count in bucket_exposures.items():
        source_exposures[str(bucket_by_id[bucket_id].source_id)] += int(count)
    source_lengths = _source_sample_counts(train_buckets)
    total_valid_exposures = int(sum(source_exposures.values()))
    expected_coverage = {
        source_id: (
            float(source_exposures.get(source_id, 0)) / int(source_length)
            if int(source_length) > 0
            else None
        )
        for source_id, source_length in sorted(source_lengths.items())
    }
    global_batch = int(fixed_batch_plan["global_train"])
    epoch_bucket_counts = {
        str(bucket.id): int(bucket.sample_count)
        for bucket in sorted(train_buckets, key=lambda item: str(item.id))
    }
    epoch_padded_slots = {
        str(bucket.id): int(
            math.ceil(bucket.sample_count / global_batch) * global_batch
            - bucket.sample_count
        )
        for bucket in sorted(train_buckets, key=lambda item: str(item.id))
    }
    canonical_payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": CONCAT_EPOCH_ALGORITHM_VERSION,
        "strategy": "concat_epoch",
        "epoch_semantics": "full_pass",
        "seed": int(plan.sampling.seed),
        "fixed_batch_plan": dict(fixed_batch_plan),
        "train_limit": train_limit,
        "planned_optimizer_steps": planned_optimizer_steps,
        "gradient_accumulation_steps": grad_accum,
        "planned_total_microbatches": total_microbatches,
        "planned_total_sample_exposures": total_valid_exposures,
        "planned_bucket_microbatches": dict(sorted(bucket_microbatches.items())),
        "planned_source_microbatches": dict(sorted(source_microbatches.items())),
        "planned_source_exposures": dict(sorted(source_exposures.items())),
        "expected_pool_coverage": expected_coverage,
        "epoch_microbatches": epoch_microbatches,
        "epoch_bucket_valid_sample_counts": epoch_bucket_counts,
        "epoch_source_valid_sample_counts": source_lengths,
        "epoch_source_length_share": {
            source_id: float(count) / max(sum(source_lengths.values()), 1)
            for source_id, count in sorted(source_lengths.items())
        },
        "epoch_bucket_padded_slots": epoch_padded_slots,
        "epoch_total_padded_slots": int(sum(epoch_padded_slots.values())),
        "planned_bucket_valid_exposures": dict(sorted(bucket_exposures.items())),
        "shape_buckets": _sampling_bucket_identity(train_buckets),
        "runtime_dataset_identity_digest": runtime_dataset_identity_digest,
    }
    return {
        "strategy": "concat_epoch",
        "epoch_semantics": "full_pass",
        "train_limit": train_limit,
        "runtime_sampler_identity_digest": "blake2s:" + sampler.sampling_digest,
        "canonical_payload": canonical_payload,
    }


def _concat_bucket_plan_counts(
    sampler: ConcatEpochBatchSampler,
    *,
    train_buckets: Sequence[ShapeBucket],
    total_microbatches: int,
) -> tuple[dict[str, int], dict[str, int]]:
    bucket_by_id = {str(bucket.id): bucket for bucket in train_buckets}
    microbatch_counts: Counter[str] = Counter()
    exposure_counts: Counter[str] = Counter()
    remaining = int(total_microbatches)
    epoch = 0
    global_batch = int(sampler.global_batch_size)
    while remaining > 0:
        schedule = sampler._epoch_schedule(epoch)
        take = min(remaining, len(schedule))
        for bucket_id, occurrence in schedule[:take]:
            bucket = bucket_by_id[str(bucket_id)]
            microbatch_counts[str(bucket_id)] += 1
            valid_count = max(
                min(
                    global_batch,
                    int(bucket.sample_count) - int(occurrence) * global_batch,
                ),
                0,
            )
            exposure_counts[str(bucket_id)] += int(valid_count)
        remaining -= take
        epoch += 1
        if not schedule:
            break
    return dict(microbatch_counts), dict(exposure_counts)


def _source_sample_counts(buckets: Sequence[ShapeBucket]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for bucket in buckets:
        counts[str(bucket.source_id)] += int(bucket.sample_count)
    return dict(sorted(counts.items()))


def _sampling_bucket_identity(
    buckets: Sequence[ShapeBucket],
) -> list[dict[str, Any]]:
    return [
        {
            "id": str(bucket.id),
            "source_id": str(bucket.source_id),
            "repo_id": str(bucket.repo_id),
            "sample_count": int(bucket.sample_count),
            "height": int(bucket.height),
            "width": int(bucket.width),
            "view_signature": str(
                getattr(bucket, "view_signature", "source_fixed_v1")
            ),
            "batch_video_shape_signature": str(
                getattr(bucket, "batch_video_shape_signature", "") or ""
            ),
            "latent_grid_signature": str(
                getattr(bucket, "latent_grid_signature", "") or ""
            ),
            "sample_membership_digest": _index_membership_digest(bucket.indices),
            **(
                {"action_signature": str(bucket.action_signature)}
                if str(getattr(bucket, "action_signature", "unresolved"))
                not in {"", "unresolved"}
                else {}
            ),
        }
        for bucket in sorted(buckets, key=lambda item: str(item.id))
    ]


def _mixed_sampling_bucket_identity(
    buckets: Sequence[MixedShapeBucket],
) -> list[dict[str, Any]]:
    return [
        {
            "id": str(bucket.id),
            "bucket_index": int(bucket.bucket_index),
            "modality": str(bucket.modality),
            "training_mode": str(bucket.training_mode),
            "sources": [
                {
                    "source_index": int(source.source_index),
                    "source_id": str(source.source_id),
                    "repo_id": str(source.repo_id),
                    "sample_count": int(source.sample_count),
                    "height": int(source.height),
                    "width": int(source.width),
                    "sample_membership_digest": _index_membership_digest(
                        source.indices
                    ),
                }
                for source in bucket.sources
            ],
        }
        for bucket in sorted(buckets, key=lambda item: str(item.id))
    ]


def _runtime_dataset_identity(
    *,
    split: str,
    pool_identity: Mapping[str, Any],
    video_pipeline_digest: str,
    model_grid: Mapping[str, Any],
    fixed_batch_plan: Mapping[str, Any],
    buckets: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if split == "train":
        batch_contract = {
            "mode": fixed_batch_plan["mode"],
            "per_device": fixed_batch_plan["per_device_train"],
            "global": fixed_batch_plan["global_train"],
            "world_size": fixed_batch_plan["world_size"],
            "gradient_accumulation_steps": fixed_batch_plan[
                "gradient_accumulation_steps"
            ],
            "tail_policy": fixed_batch_plan["concat_tail_policy"],
        }
    else:
        batch_contract = {
            "mode": fixed_batch_plan["mode"],
            "per_device": fixed_batch_plan["per_device_eval"],
            "global": fixed_batch_plan["global_eval"],
            "world_size": fixed_batch_plan["world_size"],
            "tail_policy": fixed_batch_plan["concat_tail_policy"],
        }
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": _RUNTIME_DATASET_IDENTITY_VERSION,
        "split": split,
        "pool_digest": pool_identity.get("digest"),
        "video_pipeline_digest": video_pipeline_digest,
        "model_grid_contract": dict(model_grid),
        "fixed_batch_contract": batch_contract,
        "shape_buckets": [
            {
                "id": str(bucket.get("id")),
                "source_id": str(bucket.get("source_id")),
                "repo_id": str(bucket.get("repo_id")),
                "sample_count": int(bucket.get("sample_count", 0)),
                "sample_membership_digest": bucket.get(
                    "sample_membership_digest"
                ),
                "batch_video_shape_signature": bucket.get(
                    "batch_video_shape_signature"
                ),
                "latent_grid_signature": bucket.get("latent_grid_signature"),
                **(
                    {"action_signature": bucket.get("action_signature")}
                    if bucket.get("action_signature")
                    else {}
                ),
            }
            for bucket in buckets
        ],
    }
    return {
        "digest": canonical_payload_digest(payload),
        "canonical_payload": payload,
    }


def _eval_sampler_identity_digest(
    *,
    plan: Any,
    eval_buckets: Sequence[ShapeBucket],
    fixed_batch_plan: Mapping[str, Any],
    runtime_dataset_identity_digest: str,
) -> str | None:
    if not eval_buckets:
        return None
    sampler = ConcatEpochBatchSampler(
        eval_buckets,
        batch_size=int(fixed_batch_plan["per_device_eval"]),
        world_size=int(fixed_batch_plan["world_size"]),
        rank=0,
        seed=int(plan.sampling.seed),
        dataset_plan_digest=runtime_dataset_identity_digest,
        deferred_commit=False,
    )
    return "blake2s:" + sampler.sampling_digest


def _split_summary(
    *,
    plan: Any,
    pool_sources: Mapping[str, Mapping[str, Any]],
    train_buckets: Sequence[ShapeBucket],
    eval_buckets: Sequence[ShapeBucket],
) -> dict[str, Any]:
    train_sample_counts = _source_sample_counts(train_buckets)
    eval_sample_counts = _source_sample_counts(eval_buckets)
    items: list[dict[str, Any]] = []
    for binding in plan.enabled_sources:
        pool = pool_sources.get(binding.id, {})
        repositories = [
            dict(item)
            for item in pool.get("repositories", []) or []
            if isinstance(item, Mapping)
        ]
        train_episode_count = sum(
            len(item.get("train_episode_ids", []) or []) for item in repositories
        )
        eval_episode_count = sum(
            len(item.get("eval_episode_ids", []) or []) for item in repositories
        )
        split_payload = {
            "mode": str(binding.split.mode),
            "content_digest": binding.split.content_digest,
        }
        split_semantic_payload = {
            "mode": str(binding.split.mode),
            "repositories": [
                {
                    "repo_id": str(item.get("repo_id", "")),
                    "train_episode_ids": sorted(
                        int(value)
                        for value in item.get("train_episode_ids", []) or []
                    ),
                    "eval_episode_ids": sorted(
                        int(value)
                        for value in item.get("eval_episode_ids", []) or []
                    ),
                }
                for item in sorted(
                    repositories,
                    key=lambda value: str(value.get("repo_id", "")),
                )
            ],
        }
        items.append(
            {
                "source_id": str(binding.id),
                "split_mode": str(binding.split.mode),
                "split_path": (
                    binding.split.path_repo_relative
                    or binding.split.path_logical
                ),
                "split_file_digest": canonical_payload_digest(split_payload),
                "split_semantic_digest": canonical_payload_digest(
                    split_semantic_payload
                ),
                "train_episode_count": int(train_episode_count),
                "eval_episode_count": int(eval_episode_count),
                "train_sample_count": int(train_sample_counts.get(binding.id, 0)),
                "eval_sample_count": int(eval_sample_counts.get(binding.id, 0)),
                "repo_ids": sorted(
                    str(item.get("repo_id", "")) for item in repositories
                ),
            }
        )
    return {
        "schema_version": _SCHEMA_VERSION,
        "algorithm_version": "source_scoped_split_summary_v1",
        "sources": items,
    }


def _portable_artifact_reference(path_value: str | None) -> dict[str, Any] | None:
    if not path_value:
        return None
    path = Path(str(path_value)).expanduser()
    if not path.is_absolute():
        path = _REPO_ROOT / path
    resolved = path.resolve()
    try:
        logical_path = resolved.relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        logical_path = None
    record: dict[str, Any] = {
        "logical_path": logical_path,
        "status": "resolved" if resolved.is_file() else "missing",
    }
    if resolved.is_file():
        record["content_digest"] = hashlib.blake2s(resolved.read_bytes()).hexdigest()
        record["bytes"] = int(resolved.stat().st_size)
    if logical_path is None and record["status"] != "resolved":
        record["identity"] = "external-unresolved"
    elif logical_path is None:
        record["identity"] = f"external-content:{record['content_digest']}"
    else:
        record["identity"] = logical_path
    return record


__all__ = [
    "ResolvedDataPlanRunContext",
    "apply_resolved_data_plan_runtime",
    "build_episode_pool_identity",
    "build_resolved_data_plan",
    "build_shape_bucket_sample_memberships",
    "build_source_sample_membership",
    "canonical_payload_digest",
]
