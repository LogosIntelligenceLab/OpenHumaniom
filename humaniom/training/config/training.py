"""Load, normalize, and validate structured training configuration."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from humaniom.training.runtime.context import TopologySpec
from humaniom.training.runtime.decision import canonical_digest
from humaniom.config.structured import (
    ConfigError,
    get_path,
    load_and_validate_serving_profile,
    load_structured_config,
)


_TOP_LEVEL_VIDEO_MIGRATION_MESSAGE = (
    "Top-level video is no longer supported; use data.video for video tensor "
    "and pipeline settings, model.video for video architecture, and "
    "training.video_conditioning for conditioning policy."
)


_COMMON_ALLOWED_CONFIG_LEAVES = frozenset(
    {
        "version",
        "kind",
        "task.name",
        "task.execution.profile",
        "recipe.phase",
        "experiment.domain",
        "experiment.recipe_name",
        "experiment.dataset_name",
        "experiment.exp_name",
        "experiment.suffix",
        "experiment.output_dir",
        "experiment.run_name",
        "experiment.seed",
        "batch.per_node",
        "batch.global",
        "batch.per_device_train",
        "batch.per_device_eval",
        "batch.gradient_accumulation_steps",
        "data.backend",
        "data.adapter",
        "data.adapter_variant",
        "data.execution.kind",
        "training.rtc.enabled",
        "training.rtc.prefix_probability",
        "training.rtc.min_prefix_steps",
        "training.rtc.max_prefix_steps",
        "data.sources",
        "data.plan",
        "data.sampling.strategy",
        "data.sampling.cycle_microbatches",
        "data.sampling.source_weights",
        "data.sampling.seed",
        "data.sampling_groups",
        "data.selection.split_json",
        "data.selection.split_apply_tags",
        "data.selection.eval_lerobot_tags",
        "data.video.fps",
        "data.video.future_frames",
        "data.video.height",
        "data.video.width",
        "data.video.sparse_history_frames",
        "data.video.sparse_history_fps",
        "data.video.sparse_history_simulate_short_history_prob",
        "data.video.multiview_layout",
        "data.video.shuffle_multiview_order",
        "data.video.transform",
        "data.video.source_sizes",
        "data.loader.clip_anchor_stride_by_group",
        "data.indexed_multi_source.mixed_source_batch",
        "data.indexed_multi_source.catalog.cache_dir",
        "data.indexed_multi_source.catalog.fallback_path",
        "data.indexed_multi_source.catalog.workers",
        "data.indexed_multi_source.catalog.rebuild",
        "data.indexed_multi_source.lerobot_index.cache_dir",
        "data.indexed_multi_source.lerobot_index.workers",
        "data.indexed_multi_source.lerobot_index.rebuild",
        "data.indexed_multi_source.lerobot_index.route_state_cache_size",
        "data.action.target_fps",
        "data.action.future_steps",
        "data.action.history_steps",
        "data.action.layout",
        "data.action.add_joint",
        "data.state.normalization_mode",
        "data.state.max_dim",
        "data.state.horizon",
        "data.state.anchor",
        "data.state.missing_policy",
        "data.norm.action_path",
        "data.norm.state_path",
        "data.norm.ignore_missing",
        "data.norm.auto_compute",
        "data.norm.by_robot",
        "data.norm.identity_robot_names",
        "data.norm.max_items",
        "data.norm.method",
        "data.norm.quantile_low",
        "data.norm.quantile_high",
        "data.norm.skip_action_semantics_validation",
        "data.text_embeddings.path",
        "data.text_embeddings.paths",
        "data.text_embeddings.auto_build",
        "data.text_embeddings.batch_size",
        "data.text_embeddings.max_length",
        "data.text_embeddings.dim",
        "data.text_embeddings.use_precomputed",
        "data.text_embeddings.required",
        "data.text_embeddings.format",
        "data.text_embeddings.indexed_lru_size",
        "data.text_embeddings.disable_language",
        "data.text_embeddings.fallback_prompt",
        "data.text_embeddings.startup_coverage_mode",
        "data.optional_paths.camera_info_path",
        "data.optional_paths.video_size_map_path",
        "data.views.third_view_id_start",
        "data.views.first_view_id_start",
        "data.views.unknown_view_id_start",
        "data.loader.lazy",
        "data.loader.video_backend",
        "data.loader.torchcodec_decoder_cache_size",
        "data.loader.clip_anchor_stride",
        "data.loader.lazy_video_backend",
        "data.loader.lazy_video_reader_threads",
        "data.loader.lazy_video_reader_log_level",
        "data.loader.lazy_video_reader_resize_algo",
        "data.loader.lazy_video_reader_with_fallback",
        "model.family",
        "model.variant",
        "model.vla.variant",
        "model.vla.detach_video_kv",
        "model.vla.motion_action_layout",
        "model.vla.disable_motion_expert",
        "model.action_head.max_dim",
        "model.action_head.hidden_size",
        "model.action_head.num_heads",
        "model.action_head.num_layers",
        "model.action_head.mlp_ratio",
        "model.action_head.modulation_rank",
        "model.action_head.pos_emb_max_t",
        "model.state_input.enabled",
        "model.video.max_view_embeddings",
        "model.video.use_view_embedding",
        "model.video.concat_view_embedding",
        "model.video.view_embedding_dim",
        "model.video.cross_view_attention.enabled",
        "model.video.cross_view_attention.batched_grouped",
        "model.video.cross_view_attention.layers",
        "model.initialization.enabled",
        "model.initialization.path",
        "model.initialization.ckpt",
        "model.initialization.reset_action_state_projections",
        "model.robot_embed_enabled",
        "model.ignore_action_head_mismatched_sizes",
        "identity.dataset_specific_mlp_enabled",
        "diffusion.action_noise_multiplier",
        "diffusion.action_sigma_min",
        "diffusion.action_sigma_max",
        "diffusion.action_train_sigma_min",
        "diffusion.action_train_sigma_max",
        "diffusion.action_sampling_distribution",
        "diffusion.action_hybrid_uniform_ratio",
        "diffusion.action_hybrid_uniform_lower",
        "diffusion.action_hybrid_uniform_upper",
        "diffusion.action_lognormal_mean",
        "diffusion.action_lognormal_std",
        "diffusion.share_video_action_timestep",
        "diffusion.true_shared_base_sigma",
        "diffusion.video_noise_multiplier",
        "diffusion.video_high_sigma_ratio",
        "training.acceleration.video_noise_beta_alpha",
        "training.acceleration.video_noise_beta_beta",
        "diffusion.video_sigma_min",
        "diffusion.video_sigma_max",
        "diffusion.min_timestep_boundary",
        "diffusion.max_timestep_boundary",
        "diffusion.action_loss_weight",
        "diffusion.hand_joint_loss_weight",
        "diffusion.video_loss_weight",
        "diffusion.video_snr_shift",
        "diffusion.action_snr_shift",
        "diffusion.train_cfg_text_dropout_prob",
        "diffusion.train_cfg_unconditional_prompt",
        "dataloader.num_workers",
        "dataloader.eval_num_workers",
        "dataloader.prefetch_factor",
        "dataloader.persistent_workers",
        "dataloader.pin_memory",
        "dataloader.repo_homogeneous_batch_sampler.enabled",
        "dataloader.repo_homogeneous_batch_sampler.alpha",
        "dataloader.repo_homogeneous_batch_sampler.min_prob",
        "dataloader.fetch_timeout",
        "dataloader.rebuild_warmup_timeout",
        "dataloader.hard_worker_shutdown",
        "dataloader.worker_shutdown_grace_timeout",
        "dataloader.worker_stack_dump",
        "dataloader.max_consecutive_rebuild_failures",
        "dataloader.rank_ready_guard",
        "dataloader.rank_ready_guard_max_fetch_retries",
        "dataloader.rank_ready_guard_max_global_skips",
        "dataloader.rank_ready_guard_log_every",
        "dataloader.retain_workers_on_collate_shape_error",
        "dataloader.worker_memory_guard",
        "dataloader.worker_memory_threshold_pct",
        "dataloader.worker_memory_effective_guard",
        "dataloader.async_device_prefetch",
        "dataloader.device_prefetch_depth",
        "training.train_epochs",
        "training.max_steps",
        "training.eval_only",
        "training.eval_skip_numeric_metrics",
        "training.save_steps",
        "training.checkpoint_publication",
        "training.epoch_weight_archive",
        "training.eval_steps",
        "training.log_steps",
        "training.logging_steps",
        "training.logging_dir",
        "training.eval_strategy",
        "training.eval_save_videos",
        "training.eval_save_gt",
        "training.eval_num_videos",
        "training.eval_save_video_fps",
        "training.eval_video_sample_strategy",
        "training.eval_video_fixed_indices",
        "training.eval_video_denoised_steps",
        "training.eval_video_guidance",
        "training.eval_video_seed",
        "training.eval_log_videos_to_tensorboard",
        "training.eval_subset_size",
        "training.max_eval_batches",
        "training.eval_one_sample_per_source",
        "training.eval_source_groups",
        "training.eval_source_coverage_max_samples",
        "training.action_eval_stride",
        "training.eval_openloop_strict",
        "training.log_action_timestep_buckets",
        "training.eval_from_train_subset",
        "training.train_eval_subset_size",
        "training.save_strategy",
        "training.save_total_limit",
        "training.report_to",
        "training.ddp_timeout",
        "training.smoke_test",
        "training.smoke_test_steps",
        "training.profiling.steps",
        "training.profiling.sync_cuda",
        "training.skip_eval_dataset",
        "training.diagnostic.single_packed_batch.enabled",
        "training.diagnostic.single_packed_batch.top_k",
        "training.diagnostic.single_packed_batch.boundary_token_limit",
        "training.video_conditioning.strategy",
        "training.video_conditioning.on_first_frame",
        "optimizer.learning_rate",
        "optimizer.weight_decay",
        "optimizer.warmup_steps",
        "optimizer.warmup_ratio",
        "optimizer.lr_scheduler_type",
        "optimizer.lr_scheduler_kwargs",
        "optimizer.max_grad_norm",
        "optimizer.bf16",
        "optimizer.tf32",
        "optimizer.fp16",
        "deepspeed.config",
        "serving.profile",
        "serving.portable_text_embeddings.path",
        "serving.portable_text_embeddings.paths",
        "serving.portable_text_embeddings.use_training_cache",
        "runtime.expected_topology.world_size",
        "runtime.expected_topology.local_world_size",
        "runtime.expected_topology.nnodes",
    }
)

_ALLOWED_DYNAMIC_PREFIXES = (
    "optimizer.lr_scheduler_kwargs.",
    "runtime.paths.",
    "runtime.worker_env.",
)
_ALLOWED_DYNAMIC_ROOTS = frozenset(
    {
        "optimizer.lr_scheduler_kwargs",
        "training.eval_source_groups",
        "runtime.paths",
        "runtime.worker_env",
        "data.sampling.source_weights",
        "data.source_overrides",
        "data.sampling_groups",
        "data.video.source_sizes",
        "data.loader.clip_anchor_stride_by_group",
    }
)


def parse_integer_list(value: Any, *, field_name: str) -> list[int] | None:
    """Parse one YAML list or comma-separated dotlist value."""

    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1].strip()
        values: list[Any] = (
            [] if not text else [part.strip() for part in text.split(",")]
        )
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        raise ConfigError(
            f"{field_name} must be a YAML list or comma-separated integers"
        )
    try:
        return [int(item) for item in values]
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"{field_name} must contain only integers"
        ) from exc


def load_config(path: Path, overrides: list[str]) -> dict[str, Any]:
    for override in overrides:
        key = str(override).split("=", 1)[0].strip()
        if key == "video" or key.startswith("video."):
            raise ConfigError(_TOP_LEVEL_VIDEO_MIGRATION_MESSAGE)
    config = load_structured_config(
        path,
        overrides,
        strict_overrides=True,
        allowed_missing_override_prefixes=(
            "optimizer.lr_scheduler_kwargs.",
            "data.sampling.source_weights.",
            "data.source_overrides.",
            "data.video.source_sizes.",
            "data.loader.clip_anchor_stride_by_group.",
        ),
    )
    config = normalize_config(config)
    validate_config(config)
    return config


def training_adapter(config: Mapping[str, Any]):
    """Let the registered task resolve nonstandard input and argument formats."""
    if not get_path(config, "data.format"):
        return None
    from humaniom.tasks.registry import get_task_plugin

    try:
        task = get_task_plugin(get_path(config, "task.name"))
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    resolve = getattr(task, "training_adapter", None)
    return resolve(config) if resolve else None


def normalize_config(config: Mapping[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(dict(config))
    if training_adapter(normalized) is not None:
        return normalized
    _apply_trainer_aliases(normalized)
    _normalize_reporting(normalized)
    _normalize_interval_strategies(normalized)
    _normalize_pretrain_checkpoint_selector(normalized)
    return normalized


def validate_config(config: Mapping[str, Any]) -> None:
    if "launcher" in config:
        raise ConfigError(
            "launcher is infrastructure-owned and is no longer valid in training YAML"
        )
    if get_path(config, "runtime.distributed") is not None:
        raise ConfigError(
            "runtime.distributed is no longer a process fact source; pass topology to "
            "the application through torchrun and its process environment"
        )
    if get_path(config, "runtime.env") is not None:
        raise ConfigError("runtime.env was renamed to runtime.worker_env")
    if "action" in config:
        raise ConfigError(
            "Top-level action is no longer supported; use data.action for tensor "
            "semantics and model.action_head for architecture."
        )
    if "video" in config:
        raise ConfigError(_TOP_LEVEL_VIDEO_MIGRATION_MESSAGE)
    if str(config.get("kind", "")).strip() != "training":
        raise ConfigError("kind must be training")
    model_family = str(get_path(config, "model.family") or "").strip()
    task_name = str(get_path(config, "task.name") or "").strip()
    if not model_family or not task_name:
        raise ConfigError("model.family and task.name are required")
    if training_adapter(config) is not None:
        from humaniom.models.registry import get_model_provider
        from humaniom.tasks.registry import get_task_plugin

        try:
            task = get_task_plugin(task_name)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        task.validate_config(config, phase="training")
        get_model_provider(model_family).validate_config(config, phase="training")
        return
    publication = get_path(config, "training.checkpoint_publication", "native")
    if type(publication) is not str or publication not in {"native", "atomic"}:
        raise ConfigError("training.checkpoint_publication must be native or atomic")
    epoch_archive = get_path(config, "training.epoch_weight_archive", False)
    if type(epoch_archive) is not bool or epoch_archive and publication != "atomic":
        raise ConfigError("training.epoch_weight_archive must be boolean and requires atomic publication")
    scheduler_kwargs = get_path(config, "optimizer.lr_scheduler_kwargs", {})
    if not isinstance(scheduler_kwargs, Mapping):
        raise ConfigError("optimizer.lr_scheduler_kwargs must be a mapping")
    _validate_rtc_training(config)
    execution_profile = str(get_path(config, "task.execution.profile") or "").strip()
    data_execution_kind = str(get_path(config, "data.execution.kind") or "").strip()
    model_variant = str(get_path(config, "model.variant") or "").strip()
    if not execution_profile or not data_execution_kind or not model_variant:
        raise ConfigError(
            "task.execution.profile, data.execution.kind, and model.variant "
            "are required"
        )
    try:
        from humaniom.data.execution import DataExecutionDescriptor, configured_shape_buckets
        from humaniom.models.registry import get_model_provider
        from humaniom.tasks.registry import get_task_plugin

        bucketed = configured_shape_buckets(config["data"])
        descriptor = DataExecutionDescriptor(
            kind=data_execution_kind,
            stream_names=("main",),
            sampler_kind=str(
                get_path(config, "data.sampling.strategy", "none") or "none"
            ),
            exposes_shape_buckets=bucketed,
        )
        provider = get_model_provider(model_family)
        task_plugin = get_task_plugin(task_name)
        task_plugin.resolve_execution_plan(
            profile=execution_profile,
            data_execution=descriptor,
            model=provider.descriptor(model_variant),
        )
        provider.validate_config(config, phase="training")
        task_plugin.validate_config(config, phase="training")
    except (TypeError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc
    if getattr(task_plugin, "uses_video_action_config", False):
        _validate_video_action_config(config, provider, task_plugin)
    _validate_known_paths(config, provider=provider, task_plugin=task_plugin)


def _validate_video_action_config(config: Mapping[str, Any], provider, task_plugin) -> None:
    if get_path(config, "model.initialization.enabled", False) and not _is_set(
        get_path(config, "model.initialization.path")
    ):
        raise ConfigError(
            "model.initialization.path is required when model.initialization.enabled=true; "
            "provide the humaniom-base directory via model.initialization.path"
        )

    dataset_plan = _resolve_training_dataset_plan(config, provider)
    required = [
        "experiment.dataset_name",
        "experiment.exp_name",
        "experiment.suffix",
        "experiment.output_dir",
        "data.video.fps",
        "data.video.future_frames",
        "data.video.height",
        "data.video.width",
        "data.action.layout",
        "model.action_head.max_dim",
    ]
    required.extend(provider.required_config_fields(config))
    missing = [key for key in required if not _is_set(get_path(config, key))]
    task_artifacts = task_plugin.artifact_requirements()
    if task_artifacts.text_embedding_cache and not _is_set(
        get_path(config, "data.text_embeddings.path")
    ) and not (get_path(config, "data.text_embeddings.paths", []) or []):
        missing.append("data.text_embeddings.path|paths")
    if missing:
        raise ConfigError("Missing required config field(s): " + ", ".join(missing))

    _validate_text_paths(config)
    if _is_set(get_path(config, "serving.profile")):
        load_and_validate_serving_profile(config)
    _validate_norm_settings(config)
    _validate_video_action_inputs(config)
    _validate_train_limit_and_sampling(config, dataset_plan)
    _validate_report_to(config)
    _validate_strategy(config, "training.eval_strategy", {"no", "steps", "epoch"})
    _validate_strategy(config, "training.save_strategy", {"no", "steps", "epoch", "best"})


def _resolve_training_dataset_plan(config: Mapping[str, Any], provider):
    if "source_manifest" in config.get("data", {}):
        raise ConfigError("Unsupported data.source_manifest. Use data.sources or data.plan.")
    has_sources = get_path(config, "data.sources") is not None
    has_plan = _is_set(get_path(config, "data.plan"))
    if not has_sources and not has_plan:
        raise ConfigError("Missing dataset input: configure exactly one of data.sources or data.plan")
    if has_sources and has_plan:
        raise ConfigError("DATA_PLAN_INPUT_CONFLICT: configure exactly one of data.sources or data.plan")

    data_backend = str(get_path(config, "data.backend", "auto") or "auto").strip()
    if data_backend not in {
        "auto",
        "indexed_multi_source",
        "dataset_plan",
    }:
        raise ConfigError(f"Unsupported data.backend={data_backend!r}")
    global_split_fields = (
        "data.selection.split_json",
        "data.selection.split_apply_tags",
        "data.selection.eval_lerobot_tags",
    )
    conflicts = [
        path
        for path in global_split_fields
        if _is_nonempty_config_value(get_path(config, path))
    ]
    if conflicts:
        raise ConfigError(
            "DATA_PLAN_INPUT_CONFLICT: source-scoped DatasetPlan split cannot "
            "be combined with global split fields: " + ", ".join(conflicts)
        )
    if int(get_path(config, "training.train_eval_subset_size", 0) or 0) > 0:
        raise ConfigError(
            "DATA_PLAN_EVAL_SUBSET_POLICY_CONFLICT: explicit DatasetPlan eval "
            "budget is owned by training.eval_subset_size; "
            "training.train_eval_subset_size must remain disabled"
        )
    try:
        from humaniom.data.config.dataset_plan import (
            load_dataset_plan,
            resolve_source_sizes,
        )

        dataset_plan = load_dataset_plan(dict(config))
        if dataset_plan is None:
            raise ConfigError("Dataset input did not resolve to a DatasetPlan")
        if bool(
            get_path(config, "training.eval_from_train_subset", False)
        ):
            explicit_eval_sources = [
                source.id
                for source in dataset_plan.enabled_sources
                if source.split.eval_enabled
            ]
            if explicit_eval_sources:
                raise ConfigError(
                    "DATA_PLAN_EVAL_SUBSET_POLICY_CONFLICT: "
                    "training.eval_from_train_subset cannot be combined with "
                    "a source split that enables eval; "
                    f"eval_sources={explicit_eval_sources}"
                )
        source_sizes = resolve_source_sizes(config, dataset_plan)
        provider.validate_data_grid(config, source_sizes)
        _validate_source_runtime_overrides(config, dataset_plan)
    except ConfigError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc
    return dataset_plan


def _validate_text_paths(config: Mapping[str, Any]) -> None:
    def paths(key: str) -> list[str]:
        values = get_path(config, key, []) or []
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ConfigError(f"{key} must be a list of non-empty paths")
        if len(set(values)) != len(values):
            raise ConfigError(f"{key} must not contain duplicates")
        return values

    if paths("data.text_embeddings.paths") and get_path(config, "data.text_embeddings.auto_build", False):
        raise ConfigError(
            "data.text_embeddings.auto_build does not support multiple caches; "
            "build each cache explicitly and set auto_build=false"
        )
    portable = get_path(config, "serving.portable_text_embeddings.path")
    if portable is not None and (
        not isinstance(portable, str) or (portable and not portable.strip())
    ):
        raise ConfigError("serving.portable_text_embeddings.path must be null or a path string")
    if paths("serving.portable_text_embeddings.paths") and portable:
        raise ConfigError("Set only one of serving.portable_text_embeddings.path or paths")


def _validate_norm_settings(config: Mapping[str, Any]) -> None:
    norm_auto_compute = bool(get_path(config, "data.norm.auto_compute", False))
    ignore_missing_norm = bool(get_path(config, "data.norm.ignore_missing", False))
    if norm_auto_compute and ignore_missing_norm:
        raise ConfigError(
            "data.norm.auto_compute=true conflicts with data.norm.ignore_missing=true"
        )
    if norm_auto_compute and not (
        _is_set(get_path(config, "data.plan"))
        or _is_set(get_path(config, "data.sources"))
    ):
        raise ConfigError(
            "data.norm.auto_compute=true requires an inline or external DatasetPlan"
        )
    if (
        not _is_set(get_path(config, "data.norm.action_path"))
        and not ignore_missing_norm
        and not norm_auto_compute
    ):
        raise ConfigError(
            "data.norm.action_path is required unless "
            "data.norm.ignore_missing=true or data.norm.auto_compute=true"
        )
    identity_robot_names = get_path(config, "data.norm.identity_robot_names", []) or []
    if not isinstance(identity_robot_names, list) or any(
        not str(value).strip() for value in identity_robot_names
    ):
        raise ConfigError("data.norm.identity_robot_names must be a list of names")
    if (
        identity_robot_names
        and not bool(get_path(config, "data.norm.by_robot", False))
        and _is_set(get_path(config, "data.plan"))
    ):
        raise ConfigError(
            "DatasetPlan data.norm.identity_robot_names requires "
            "data.norm.by_robot=true"
        )
    if identity_robot_names and str(
        get_path(config, "data.norm.method", "mean_std")
    ).strip().lower() not in {"mean", "std", "meanstd", "mean_std"}:
        raise ConfigError(
            "data.norm.identity_robot_names currently requires method=mean_std"
        )


def _validate_video_action_inputs(config: Mapping[str, Any]) -> None:
    _validate_positive_number(config, "data.video.fps")
    for path in (
        "data.video.future_frames",
        "data.video.height",
        "data.video.width",
    ):
        _validate_positive_integer(config, path)

    state_enabled = bool(get_path(config, "model.state_input.enabled", False))
    state_horizon = int(get_path(config, "data.state.horizon", 1))
    if state_horizon != 1:
        raise ConfigError(
            f"data.state.horizon currently supports only 1, got {state_horizon}"
        )
    if (
        not state_enabled
        and str(get_path(config, "data.state.missing_policy", "zero_mask")).lower()
        == "error"
    ):
        raise ConfigError(
            "data.state.missing_policy=error requires model.state_input.enabled=true"
        )

    if get_path(config, "model.initialization.reset_action_state_projections", False):
        if get_path(config, "model.family") not in {"ltx", "unified"} or not get_path(config, "model.initialization.enabled", False):
            raise ConfigError("Projection reset requires LTX or Unified Generator model-only warm-start")

    from humaniom.data.config.runtime import canonical_video_transform

    try:
        canonical_video_transform(get_path(config, "data.video.transform"))
    except ValueError as exc:
        raise ConfigError(f"data.video.transform: {exc}") from exc


def _validate_train_limit_and_sampling(config: Mapping[str, Any], dataset_plan) -> None:
    max_steps = get_path(config, "training.max_steps")
    train_epochs = get_path(config, "training.train_epochs")
    has_max_steps = max_steps is not None
    has_train_epochs = train_epochs is not None
    if has_max_steps == has_train_epochs:
        error = "TRAIN_LIMIT_CONFLICT" if has_max_steps else "TRAIN_LIMIT_MISSING"
        raise ConfigError(
            f"{error}: exactly one of training.max_steps and training.train_epochs must be set"
        )
    if has_max_steps and int(max_steps) <= 0:
        raise ConfigError("training.max_steps must be a positive integer")
    if has_train_epochs and float(train_epochs) <= 0.0:
        raise ConfigError("training.train_epochs must be positive")

    if dataset_plan is None:
        return
    strategy = str(dataset_plan.sampling.strategy)
    if strategy not in {"weighted_cycle", "hierarchical_iid"}:
        return
    if strategy == "hierarchical_iid" and (
        get_path(config, "data.backend") != "indexed_multi_source"
        or get_path(config, "data.indexed_multi_source.mixed_source_batch", False)
        or get_path(config, "data.loader.clip_anchor_stride", 1) != 1
    ):
        raise ConfigError("hierarchical_iid requires indexed_multi_source, stride 1 and mixed_source_batch=false")
    if not has_max_steps or has_train_epochs:
        raise ConfigError(
            f"DATA_PLAN_WEIGHTED_REQUIRES_MAX_STEPS: {strategy} requires "
            "training.max_steps and forbids training.train_epochs"
        )
    epoch_policies = [
        path
        for path in ("training.eval_strategy", "training.save_strategy")
        if str(get_path(config, path, "no") or "no").strip().lower() == "epoch"
    ]
    if epoch_policies:
        raise ConfigError(
            f"DATA_PLAN_WEIGHTED_EPOCH_POLICY_FORBIDDEN: {strategy} requires "
            "step-based eval/save policy; got " + ", ".join(epoch_policies)
        )


def _validate_source_runtime_overrides(
    config: Mapping[str, Any],
    dataset_plan,
) -> None:
    overrides = get_path(config, "data.source_overrides")
    if overrides is None or overrides == {}:
        return
    if not isinstance(overrides, Mapping):
        raise ConfigError("data.source_overrides must be a mapping")

    enabled_ids = {str(source.id) for source in dataset_plan.enabled_sources}
    unknown_ids = sorted(set(str(key) for key in overrides) - enabled_ids)
    if unknown_ids:
        raise ConfigError(
            "DATA_SOURCE_RUNTIME_PROFILE_SOURCE_UNKNOWN: " + ", ".join(unknown_ids)
        )

    allowed_sections = {"video", "action"}
    allowed_video = {
        "fps",
        "future_frames",
        "transform",
        "shuffle_multiview_order",
    }
    allowed_action = {"target_fps", "future_steps"}
    pos_emb_capacity = int(get_path(config, "model.action_head.pos_emb_max_t", 0) or 0)

    from humaniom.data.config.runtime import canonical_video_transform

    for source_id, raw_override in sorted(overrides.items()):
        path = f"data.source_overrides.{source_id}"
        if not isinstance(raw_override, Mapping):
            raise ConfigError(f"{path} must be a mapping")
        unknown_sections = sorted(set(raw_override) - allowed_sections)
        if unknown_sections:
            raise ConfigError(
                f"{path} has unknown section(s): " + ", ".join(unknown_sections)
            )
        for section_name, allowed_fields in (
            ("video", allowed_video),
            ("action", allowed_action),
        ):
            section = raw_override.get(section_name, {}) or {}
            section_path = f"{path}.{section_name}"
            if not isinstance(section, Mapping):
                raise ConfigError(f"{section_path} must be a mapping")
            unknown_fields = sorted(set(section) - allowed_fields)
            if unknown_fields:
                raise ConfigError(
                    f"{section_path} has unknown field(s): " + ", ".join(unknown_fields)
                )

        video = raw_override.get("video", {}) or {}
        action = raw_override.get("action", {}) or {}
        if "fps" in video:
            _validate_positive_number(config, f"{path}.video.fps")
        if "future_frames" in video:
            _validate_positive_integer(config, f"{path}.video.future_frames")
        if "shuffle_multiview_order" in video and not isinstance(
            video["shuffle_multiview_order"],
            bool,
        ):
            raise ConfigError(f"{path}.video.shuffle_multiview_order must be a boolean")
        if "transform" in video:
            try:
                canonical_video_transform(str(video["transform"]))
            except ValueError as exc:
                raise ConfigError(f"{path}.video.transform: {exc}") from exc
        if "target_fps" in action:
            _validate_positive_number(config, f"{path}.action.target_fps")
        if "future_steps" in action:
            _validate_positive_integer(config, f"{path}.action.future_steps")
            if pos_emb_capacity > 0 and int(action["future_steps"]) > pos_emb_capacity:
                raise ConfigError(
                    "DATA_SOURCE_ACTION_HORIZON_EXCEEDS_CAPACITY: "
                    f"{path}.action.future_steps={int(action['future_steps'])} "
                    f"exceeds model.action_head.pos_emb_max_t={pos_emb_capacity}"
                )


def validate_expected_topology(
    config: Mapping[str, Any], topology: TopologySpec
) -> None:
    expected = get_path(config, "runtime.expected_topology", {}) or {}
    if not isinstance(expected, dict):
        raise ConfigError("runtime.expected_topology must be a mapping")
    actual = topology.to_dict()
    mismatches = []
    for key in ("world_size", "local_world_size", "nnodes"):
        value = expected.get(key)
        if value is not None and int(value) != actual[key]:
            mismatches.append(f"{key}: expected {int(value)}, actual {actual[key]}")
    if mismatches:
        raise ConfigError("runtime topology mismatch: " + "; ".join(mismatches))


def derive_batch(config: Mapping[str, Any], topology: TopologySpec) -> dict[str, int]:
    per_device = int(get_path(config, "batch.per_device_train", 1) or 1)
    per_node = int(
        get_path(
            config,
            "batch.per_node",
            per_device * topology.local_world_size,
        )
        or per_device * topology.local_world_size
    )
    explicit_grad_acc = get_path(config, "batch.gradient_accumulation_steps")
    node_per_step = per_device * topology.local_world_size
    if per_device < 1 or node_per_step < 1:
        raise ConfigError(
            "batch.per_device_train and actual LOCAL_WORLD_SIZE must be positive"
        )
    if explicit_grad_acc is None:
        if per_node % node_per_step != 0:
            raise ConfigError(
                "batch.per_node must be divisible by "
                "batch.per_device_train*actual_local_world_size "
                f"({per_node} vs {node_per_step})"
            )
        grad_acc = per_node // node_per_step
    else:
        grad_acc = int(explicit_grad_acc)
    if grad_acc < 1:
        raise ConfigError(
            f"gradient_accumulation_steps must be positive, got {grad_acc}"
        )

    effective_node = node_per_step * grad_acc
    if explicit_grad_acc is not None and effective_node != per_node:
        raise ConfigError(
            "batch.gradient_accumulation_steps conflicts with batch.per_node: "
            f"effective_node={effective_node}, configured_per_node={per_node}"
        )
    effective_global = per_device * topology.world_size * grad_acc
    configured_global = get_path(config, "batch.global")
    if configured_global is not None and int(configured_global) != effective_global:
        raise ConfigError(
            "batch.global does not match actual topology: "
            f"configured={int(configured_global)}, effective={effective_global}"
        )
    return {
        "gpus": topology.local_world_size,
        "local_world_size": topology.local_world_size,
        "world_size": topology.world_size,
        "nnodes": topology.nnodes,
        "per_device": per_device,
        "per_node": per_node,
        "grad_acc": grad_acc,
        "effective_node": effective_node,
        "effective_global": effective_global,
    }


def default_run_name(config: Mapping[str, Any], batch: Mapping[str, int]) -> str:
    explicit = get_path(config, "experiment.run_name")
    if _is_set(explicit):
        return str(explicit)
    exp_name = get_path(config, "experiment.exp_name")
    if not _is_set(exp_name):
        raise ConfigError(
            "experiment.exp_name is required when experiment.run_name is unset"
        )
    return f"{exp_name}_nb{batch['effective_node']}_gb{batch['effective_global']}"


def resolved_config_digest(config: Mapping[str, Any]) -> str:
    return canonical_digest(config)


def _validate_known_paths(
    config: Mapping[str, Any],
    *,
    provider=None,
    task_plugin=None,
) -> None:
    from humaniom.models.registry import get_model_provider
    from humaniom.tasks.registry import get_task_plugin

    if provider is None:
        provider = get_model_provider(str(get_path(config, "model.family")))
    if task_plugin is None:
        task_plugin = get_task_plugin(str(get_path(config, "task.name")))
    task_leaves = (
        tuple(task_plugin.config_leaves())
        if hasattr(task_plugin, "config_leaves")
        else ()
    )
    allowed_leaves = (
        _COMMON_ALLOWED_CONFIG_LEAVES
        | frozenset(provider.config_leaves())
        | frozenset(task_leaves)
    )
    allowed_containers = (
        frozenset(
            {
                ".".join(path.split(".")[:index])
                for path in allowed_leaves
                for index in range(1, len(path.split(".")))
            }
        )
        | _ALLOWED_DYNAMIC_ROOTS
    )
    unknown: list[str] = []

    def visit(value: Any, path: str) -> None:
        if isinstance(value, dict):
            if path in _ALLOWED_DYNAMIC_ROOTS:
                return
            if path and path not in allowed_containers:
                unknown.append(path)
                return
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else str(key)
                visit(child, child_path)
            return
        if path in allowed_leaves:
            return
        if any(path.startswith(prefix) for prefix in _ALLOWED_DYNAMIC_PREFIXES):
            return
        unknown.append(path)

    visit(config, "")
    if unknown:
        raise ConfigError(
            "Unknown training config field(s): " + ", ".join(sorted(unknown))
        )


def _validate_rtc_training(config: Mapping[str, Any]) -> None:
    if not bool(get_path(config, "training.rtc.enabled", False)):
        return
    if get_path(config, "model.family") != "unified" or get_path(config, "task.name") != "joint_vlm_video_action":
        raise ConfigError("RTC training currently requires Unified joint_vlm_video_action")
    probability = get_path(config, "training.rtc.prefix_probability", 0.6)
    if isinstance(probability, bool) or not isinstance(probability, (float, int)) or not 0.0 < probability <= 1.0:
        raise ConfigError("training.rtc.prefix_probability must be in (0, 1]")
    minimum = get_path(config, "training.rtc.min_prefix_steps", 1)
    maximum = get_path(config, "training.rtc.max_prefix_steps", 32)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (minimum, maximum)) or not 1 <= minimum <= maximum:
        raise ConfigError("training.rtc prefix bounds must be integers satisfying 1 <= min <= max")
    horizon = int(get_path(config, "data.action.future_steps", 0))
    if maximum >= horizon:
        raise ConfigError("training.rtc.max_prefix_steps must leave at least one action suffix step")
    if str(get_path(config, "model.vla.variant", "moe_parallel")) not in {"moe_parallel", "motion_parallel"}:
        raise ConfigError("RTC training requires model.vla.variant=moe_parallel or motion_parallel")
    if any(bool(get_path(config, path, False)) for path in (
    )):
        raise ConfigError("RTC training requires the ordinary joint video/action objective")


def _apply_trainer_aliases(config: dict[str, Any]) -> None:
    aliases = {"training.logging_steps": "training.log_steps"}
    for alias, canonical in aliases.items():
        value, found = _pop_path(config, alias)
        if found and value is not None:
            _set_path(config, canonical, value)


def _normalize_reporting(config: dict[str, Any]) -> None:
    report_to = get_path(config, "training.report_to")
    if _is_disabled_value(report_to):
        _set_path(config, "training.report_to", "none")
        return
    if isinstance(report_to, (list, tuple)):
        if not report_to or (len(report_to) == 1 and _is_disabled_value(report_to[0])):
            _set_path(config, "training.report_to", "none")


def _normalize_interval_strategies(config: dict[str, Any]) -> None:
    eval_strategy = _normalize_strategy_value(
        get_path(config, "training.eval_strategy", "steps")
    )
    save_strategy = _normalize_strategy_value(
        get_path(config, "training.save_strategy", "steps")
    )
    _set_path(config, "training.eval_strategy", eval_strategy)
    _set_path(config, "training.save_strategy", save_strategy)
    if eval_strategy == "no":
        _set_path(config, "training.eval_steps", 0)
    if save_strategy == "no":
        _set_path(config, "training.save_steps", 0)


def _normalize_pretrain_checkpoint_selector(config: dict[str, Any]) -> None:
    value = get_path(config, "model.initialization.ckpt", "auto")
    if isinstance(value, bool):
        raise ConfigError(
            "model.initialization.ckpt must be 'auto' or a non-negative step integer"
        )
    if isinstance(value, int):
        if value < 0:
            raise ConfigError("model.initialization.ckpt step must be non-negative")
        _set_path(config, "model.initialization.ckpt", value)
        return
    text = str(value).strip().lower()
    if text == "auto":
        _set_path(config, "model.initialization.ckpt", "auto")
        return
    if text.isdigit():
        _set_path(config, "model.initialization.ckpt", int(text))
        return
    raise ConfigError(
        "model.initialization.ckpt must be 'auto' or a non-negative step integer"
    )


def _normalize_strategy_value(value: Any) -> str:
    if _is_disabled_value(value):
        return "no"
    return str(value).strip().lower()


def _validate_report_to(config: Mapping[str, Any]) -> None:
    report_to = get_path(config, "training.report_to")
    if isinstance(report_to, (list, tuple)):
        raise ConfigError("training.report_to must be a string")
    if not _is_set(report_to):
        raise ConfigError(
            "training.report_to must be set; use training.report_to=none to disable integrations"
        )


def _validate_strategy(config: Mapping[str, Any], path: str, allowed: set[str]) -> None:
    value = str(get_path(config, path, "")).strip().lower()
    if value not in allowed:
        raise ConfigError(f"{path} must be one of {sorted(allowed)}, got {value!r}")


def _validate_positive_number(config: Mapping[str, Any], path: str) -> None:
    value = get_path(config, path)
    if isinstance(value, bool):
        raise ConfigError(f"{path} must be a positive number, got {value!r}")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path} must be a positive number, got {value!r}") from exc
    if not math.isfinite(numeric) or numeric <= 0:
        raise ConfigError(f"{path} must be a positive number, got {value!r}")


def _validate_positive_integer(config: Mapping[str, Any], path: str) -> None:
    value = get_path(config, path)
    if isinstance(value, bool):
        raise ConfigError(f"{path} must be a positive integer, got {value!r}")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path} must be a positive integer, got {value!r}") from exc
    if not math.isfinite(numeric) or numeric <= 0 or not numeric.is_integer():
        raise ConfigError(f"{path} must be a positive integer, got {value!r}")


def _is_disabled_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value == 0
    if isinstance(value, str):
        return value.strip().lower() in {
            "",
            "0",
            "false",
            "no",
            "none",
            "null",
            "off",
            "~",
        }
    return False


def _set_path(config: dict[str, Any], dotted_path: str, value: Any) -> None:
    current = config
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        child = current.get(part)
        if child is None:
            child = {}
            current[part] = child
        if not isinstance(child, dict):
            raise ConfigError(f"Cannot set {dotted_path}: {part} is not a mapping")
        current = child
    current[parts[-1]] = value


def _pop_path(config: dict[str, Any], dotted_path: str) -> tuple[Any, bool]:
    current: Any = config
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        if not isinstance(current, dict) or part not in current:
            return None, False
        current = current[part]
    if not isinstance(current, dict) or parts[-1] not in current:
        return None, False
    return current.pop(parts[-1]), True


def _is_set(value: Any) -> bool:
    return value is not None and str(value) != ""


def _is_nonempty_config_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (str, list, tuple, dict, set)):
        return len(value) > 0
    return True
