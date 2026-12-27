"""Build typed data runtime configuration from resolved training YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from humaniom.contracts.action import resolve_action_layout_dim
from humaniom.data.config.dataset_plan import (
    DatasetPlan,
    load_dataset_plan,
    resolve_source_sizes,
)
from humaniom.data.config.runtime import (
    SourceActionRuntimeProfile,
    SourceRuntimeProfile,
    SourceVideoRuntimeProfile,
    VideoActionDataConfig,
    canonical_video_transform,
)


def _get(config: dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = config
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def _positive_float(value: Any, *, path: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{path} must be a positive number, got {value!r}")
    try:
        resolved = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} must be a positive number, got {value!r}") from exc
    if resolved <= 0.0:
        raise ValueError(f"{path} must be positive, got {resolved}")
    return resolved


def _positive_int(value: Any, *, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{path} must be a positive integer, got {value!r}")
    return int(value)


def _sampling_groups(value: object) -> dict[str, tuple[str, ...]]:
    """Validate explicit source IDs without reading manifests or samples."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("DATA_SAMPLING_GROUPS_INVALID: expected a mapping")
    groups, seen = {}, set()
    for name, members in value.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(members, (list, tuple)):
            raise ValueError("DATA_SAMPLING_GROUPS_INVALID: expected group names and source ID lists")
        parsed = []
        for source_id in members:
            if not isinstance(source_id, str) or not source_id.strip() or source_id in seen:
                raise ValueError(f"DATA_SAMPLING_SOURCE_INVALID: duplicate or invalid source {source_id!r}")
            seen.add(source_id)
            parsed.append(source_id)
        groups[name] = tuple(sorted(parsed))
    return dict(sorted(groups.items()))


def _clip_anchor_strides_by_source(
    config: dict[str, Any],
    groups: dict[str, tuple[str, ...]],
    dataset_plan: DatasetPlan | None,
) -> dict[str, int]:
    path = "data.loader.clip_anchor_stride_by_group"
    values = _get(config, path)
    if values is None or values == {}:
        return {}
    if not isinstance(values, Mapping):
        raise ValueError(f"{path} must be a mapping of sampling groups to strides")
    if dataset_plan is None or _get(config, "data.backend") != "indexed_multi_source":
        raise ValueError(f"{path} requires an indexed_multi_source DatasetPlan")
    enabled = {source.id for source in dataset_plan.enabled_sources}
    strides = {}
    for group, value in values.items():
        if group not in groups:
            raise ValueError(f"{path} names an unknown sampling group {group!r}")
        stride = _positive_int(value, path=f"{path}.{group}")
        for source_id in groups[group]:
            if source_id not in enabled:
                raise ValueError(f"{path}.{group} names a source that is not enabled: {source_id!r}")
            strides[source_id] = stride
    return strides


def _resolve_source_runtime_profiles(
    config: dict[str, Any],
    *,
    dataset_plan,
    video_fps: float,
    future_video_frames: int,
    video_transform: str,
    shuffle_multiview_order: bool,
    target_action_fps: float,
    future_action_steps: int,
) -> dict[str, SourceRuntimeProfile]:
    raw_overrides = _get(config, "data.source_overrides")
    if raw_overrides is None or raw_overrides == {}:
        return {}
    if not isinstance(raw_overrides, Mapping):
        raise ValueError("data.source_overrides must be a mapping")
    if dataset_plan is None:
        raise ValueError(
            "data.source_overrides requires an inline or external DatasetPlan"
        )

    enabled_ids = {str(source.id) for source in dataset_plan.enabled_sources}
    unknown_ids = sorted(set(str(key) for key in raw_overrides) - enabled_ids)
    if unknown_ids:
        raise ValueError(
            "DATA_SOURCE_RUNTIME_PROFILE_SOURCE_UNKNOWN: " + ", ".join(unknown_ids)
        )

    profiles: dict[str, SourceRuntimeProfile] = {}
    for source_id in sorted(enabled_ids):
        source_override = raw_overrides.get(source_id, {}) or {}
        if not isinstance(source_override, Mapping):
            raise ValueError(f"data.source_overrides.{source_id} must be a mapping")
        video_override = source_override.get("video", {}) or {}
        action_override = source_override.get("action", {}) or {}
        if not isinstance(video_override, Mapping):
            raise ValueError(
                f"data.source_overrides.{source_id}.video must be a mapping"
            )
        if not isinstance(action_override, Mapping):
            raise ValueError(
                f"data.source_overrides.{source_id}.action must be a mapping"
            )
        raw_shuffle = video_override.get(
            "shuffle_multiview_order",
            shuffle_multiview_order,
        )
        if not isinstance(raw_shuffle, bool):
            raise ValueError(
                "data.source_overrides."
                f"{source_id}.video.shuffle_multiview_order must be a boolean"
            )
        profiles[source_id] = SourceRuntimeProfile(
            video=SourceVideoRuntimeProfile(
                fps=_positive_float(
                    video_override.get("fps", video_fps),
                    path=f"data.source_overrides.{source_id}.video.fps",
                ),
                future_frames=_positive_int(
                    video_override.get("future_frames", future_video_frames),
                    path=(f"data.source_overrides.{source_id}.video.future_frames"),
                ),
                transform=canonical_video_transform(
                    str(video_override.get("transform", video_transform))
                ),
                shuffle_multiview_order=raw_shuffle,
            ),
            action=SourceActionRuntimeProfile(
                target_fps=_positive_float(
                    action_override.get("target_fps", target_action_fps),
                    path=f"data.source_overrides.{source_id}.action.target_fps",
                ),
                future_steps=_positive_int(
                    action_override.get("future_steps", future_action_steps),
                    path=(f"data.source_overrides.{source_id}.action.future_steps"),
                ),
            ),
        )
    return profiles


def _resolve_identity_robot_names(config: dict[str, Any]) -> tuple[str, ...]:
    raw_names = _get(config, "data.norm.identity_robot_names", []) or []
    if not isinstance(raw_names, list):
        raise ValueError("data.norm.identity_robot_names must be a list")
    names: list[str] = []
    for index, value in enumerate(raw_names):
        name = str(value).strip()
        if not name:
            raise ValueError(
                "data.norm.identity_robot_names contains an empty value at "
                f"index={index}"
            )
        if name not in names:
            names.append(name)
    return tuple(sorted(names))


def build_video_action_data_config(
    config: dict[str, Any],
    *,
    repo_root: str | Path | None = None,
) -> VideoActionDataConfig:
    """Project one resolved run config into the data layer's typed contract."""

    # Frozen data bundles can bypass the training CLI's strict schema.
    for path in (
        "data.selection.navigation_dataset_ratio",
        "data.video.view_dropout.enabled",
        "training.video_conditioning.goal_reference_latent_prefix.enabled",
        "training.vqa.enabled",
        "data.geometry.cache_manifest",
    ):
        if _get(config, path):
            raise ValueError(f"Unsupported data option: {path}")
    dataset_plan = load_dataset_plan(config, repo_root=repo_root)
    groups = _sampling_groups(_get(config, "data.sampling_groups"))
    source_sizes = resolve_source_sizes(config, dataset_plan)
    has_dataset_plan = dataset_plan is not None
    split_json = _get(config, "data.selection.split_json")
    if not has_dataset_plan:
        data_paths = []
        split_jsons = [str(split_json)] if split_json else []
        split_apply_tags = [
            str(value)
            for value in (_get(config, "data.selection.split_apply_tags", []) or [])
        ]
        eval_lerobot_tags = [
            str(value)
            for value in (_get(config, "data.selection.eval_lerobot_tags", []) or [])
        ]
    else:
        data_paths = [source.manifest_path for source in dataset_plan.enabled_sources]
        # Source-scoped split ownership lives on DatasetPlan bindings. Do not
        # project it back into the legacy global/tag-broadcast split fields.
        split_jsons = []
        split_apply_tags = []
        eval_lerobot_tags = []
    action_layout = str(_get(config, "data.action.layout", "extended_hand_162"))
    action_head_dim = int(_get(config, "model.action_head.max_dim", 162))
    resolved_layout, resolved_dim = resolve_action_layout_dim(
        action_head_dim,
        action_layout,
    )
    from humaniom.contracts.hand_joints import ACTION_LAYOUT as HAND_JOINT_LAYOUT
    from humaniom.contracts.hand_joints import HUMANIOM_ACTION_LAYOUT
    if resolved_layout.name in (HAND_JOINT_LAYOUT, HUMANIOM_ACTION_LAYOUT) and not bool(_get(config,'identity.dataset_specific_mlp_enabled',False)):
        raise ValueError('Native hand joint layout requires dataset-specific projections for hand coordinate identity')
    state_enabled = bool(_get(config, "model.state_input.enabled", False))
    state_missing_policy = (
        str(_get(config, "data.state.missing_policy", "zero_mask") or "zero_mask")
        .strip()
        .lower()
    )
    if state_missing_policy not in {"zero_mask", "error"}:
        raise ValueError(
            "data.state.missing_policy must be one of ['error', 'zero_mask'], "
            f"got {state_missing_policy!r}"
        )

    future_action_steps = int(_get(config, "data.action.future_steps", 16))
    future_video_frames = int(_get(config, "data.video.future_frames", 10))
    video_fps = float(_get(config, "data.video.fps", 10.0))
    if not _get(config, "data.loader.lazy", True):
        raise ValueError("LeRobot data requires data.loader.lazy=true")
    video_transform = canonical_video_transform(_get(config, "data.video.transform"))
    shuffle_multiview_order = bool(
        _get(config, "data.video.shuffle_multiview_order", True)
    )
    target_action_fps = float(_get(config, "data.action.target_fps", 30.0))
    sparse_history_frames = int(_get(config, "data.video.sparse_history_frames", 0))
    source_runtime_profiles = _resolve_source_runtime_profiles(
        config,
        dataset_plan=dataset_plan,
        video_fps=video_fps,
        future_video_frames=future_video_frames,
        video_transform=video_transform,
        shuffle_multiview_order=shuffle_multiview_order,
        target_action_fps=target_action_fps,
        future_action_steps=future_action_steps,
    )
    output_dir = Path(str(_get(config, "experiment.output_dir")))
    if not output_dir.is_absolute():
        output_dir = Path(repo_root or Path.cwd()) / output_dir
    norm_generated_dir = output_dir / "artifacts" / "norm" / "generated"

    return VideoActionDataConfig(
        backend=str(_get(config, "data.backend", "auto")),
        reasoner_image_config=(
            dict(_get(config, "data.reasoner.image"))
            if _get(config, "data.reasoner.image") is not None else None
        ),
        execution_kind=str(_get(config, "data.execution.kind", "single_stream")),
        dataset_plan=dataset_plan,
        source_sizes=source_sizes,
        source_runtime_profiles=source_runtime_profiles,
        data_path=None,
        data_paths=data_paths,
        split_json=None,
        split_jsons=split_jsons,
        split_apply_tags=split_apply_tags,
        eval_lerobot_tags=eval_lerobot_tags,
        state_mode=str(_get(config, "data.state.normalization_mode", "MEAN_STD")),
        lazy_data=bool(_get(config, "data.loader.lazy", True)),
        vla_transform=video_transform,
        disable_lang=bool(_get(config, "data.text_embeddings.disable_language", False)),
        video_backend=_get(config, "data.loader.video_backend"),
        torchcodec_decoder_cache_size=_get(
            config,
            "data.loader.torchcodec_decoder_cache_size",
            32,
        ),
        chunk_size=future_action_steps,
        clip_anchor_stride=int(_get(config, "data.loader.clip_anchor_stride", 1)),
        clip_anchor_stride_by_source=_clip_anchor_strides_by_source(config, groups, dataset_plan),
        camera_info_path=_get(config, "data.optional_paths.camera_info_path"),
        third_view_id_start=int(_get(config, "data.views.third_view_id_start", 0)),
        first_view_id_start=int(_get(config, "data.views.first_view_id_start", 64)),
        unknown_view_id_start=int(
            _get(config, "data.views.unknown_view_id_start", 128)
        ),
        dataset_video_size_map_path=(
            None
            if has_dataset_plan
            else _get(config, "data.optional_paths.video_size_map_path")
        ),
        video_height=int(_get(config, "data.video.height", 224)),
        video_width=int(_get(config, "data.video.width", 224)),
        video_num_frames=future_video_frames + 1,
        video_fps=video_fps,
        multiview_layout=str(
            _get(config, "data.video.multiview_layout", "tile_horizontal")
        ),
        shuffle_multiview_order=shuffle_multiview_order,
        text_embed_dim=int(_get(config, "data.text_embeddings.dim", 4096)),
        use_precomputed_text_embeddings=bool(
            _get(config, "data.text_embeddings.use_precomputed", True)
        ),
        text_embedding_cache_path=_get(config, "data.text_embeddings.path"),
        text_embedding_cache_paths=tuple(
            str(path)
            for path in (_get(config, "data.text_embeddings.paths", []) or [])
            if str(path).strip()
        ),
        text_embedding_cache_format=str(
            _get(config, "data.text_embeddings.format", "auto")
        ),
        text_embedding_indexed_lru_size=int(
            _get(config, "data.text_embeddings.indexed_lru_size", 1024)
        ),
        require_text_embeddings=bool(
            _get(config, "data.text_embeddings.required", True)
        ),
        text_prompt_startup_coverage_mode=str(
            _get(
                config,
                "data.text_embeddings.startup_coverage_mode",
                "strict",
            )
        ),
        fallback_text_prompt=str(
            _get(config, "data.text_embeddings.fallback_prompt", "")
        ),
        eval_from_train_subset=bool(
            _get(config, "training.eval_from_train_subset", False)
        ),
        train_eval_subset_size=int(_get(config, "training.train_eval_subset_size", 0)),
        eval_subset_size=int(_get(config, "training.eval_subset_size", 0)),
        eval_one_sample_per_source=bool(
            _get(config, "training.eval_one_sample_per_source", False)
        ),
        eval_source_groups=dict(_get(config, "training.eval_source_groups", {}) or {}),
        eval_source_coverage_max_samples=int(
            _get(config, "training.eval_source_coverage_max_samples", 0)
        ),
        seed=int(_get(config, "experiment.seed", 42)),
        dataloader_num_workers=int(_get(config, "dataloader.num_workers", 8)),
        dataloader_persistent_workers=bool(
            _get(config, "dataloader.persistent_workers", True)
        ),
        dataloader_prefetch_factor=int(_get(config, "dataloader.prefetch_factor", 2)),
        dataloader_pin_memory=bool(_get(config, "dataloader.pin_memory", True)),
        current_video_num_frames=1,
        sparse_history_video_num_frames=sparse_history_frames,
        conditioning_video_num_frames=1 + sparse_history_frames,
        history_video_num_frames=None,
        past_video_num_frames=None,
        future_video_num_frames=future_video_frames,
        sparse_history_fps=float(_get(config, "data.video.sparse_history_fps", 1.0)),
        sparse_history_simulate_short_history_prob=float(
            _get(
                config,
                "data.video.sparse_history_simulate_short_history_prob",
                0.05,
            )
        ),
        history_action_steps=int(_get(config, "data.action.history_steps", 0)),
        future_action_steps=future_action_steps,
        action_layout=resolved_layout.name,
        max_action_dim=resolved_dim,
        target_action_fps=target_action_fps,
        add_joint_in_action=bool(_get(config, "data.action.add_joint", False)),
        state_input_enabled=state_enabled,
        state_norm_path=_get(config, "data.norm.state_path"),
        max_state_dim=int(_get(config, "data.state.max_dim", 128)),
        state_horizon=int(_get(config, "data.state.horizon", 1)),
        state_anchor=str(_get(config, "data.state.anchor", "current")),
        require_state_input=state_enabled and state_missing_policy == "error",
        norm_path=_get(config, "data.norm.action_path"),
        norm_by_robot=bool(_get(config, "data.norm.by_robot", False)),
        norm_identity_robot_names=_resolve_identity_robot_names(config),
        ignore_missing_norm=bool(_get(config, "data.norm.ignore_missing", True)),
        norm_auto_compute=bool(_get(config, "data.norm.auto_compute", False)),
        norm_generated_dir=str(norm_generated_dir),
        norm_skip_action_semantics_validation=bool(
            _get(
                config,
                "data.norm.skip_action_semantics_validation",
                False,
            )
        ),
        norm_max_items=_get(config, "data.norm.max_items"),
        norm_method=str(_get(config, "data.norm.method", "mean_std")),
        norm_quantile_low=float(_get(config, "data.norm.quantile_low", 0.01)),
        norm_quantile_high=float(_get(config, "data.norm.quantile_high", 0.99)),
        indexed_multi_source_mixed_source_batch=bool(
            _get(config, "data.indexed_multi_source.mixed_source_batch", False)
        ),
        lerobot_index_cache_dir=_get(
            config,
            "data.indexed_multi_source.lerobot_index.cache_dir",
        ),
        lerobot_index_workers=int(
            _get(config, "data.indexed_multi_source.lerobot_index.workers", 8)
        ),
        lerobot_index_rebuild=bool(
            _get(config, "data.indexed_multi_source.lerobot_index.rebuild", False)
        ),
        lerobot_index_route_state_cache_size=int(
            _get(
                config,
                "data.indexed_multi_source.lerobot_index.route_state_cache_size",
                8,
            )
        ),
        route_catalog_cache_dir=_get(
            config,
            "data.indexed_multi_source.catalog.cache_dir",
        ),
        route_catalog_fallback_path=_get(
            config,
            "data.indexed_multi_source.catalog.fallback_path",
        ),
        route_catalog_workers=int(
            _get(config, "data.indexed_multi_source.catalog.workers", 8)
        ),
        route_catalog_rebuild=bool(
            _get(config, "data.indexed_multi_source.catalog.rebuild", False)
        ),
    )
