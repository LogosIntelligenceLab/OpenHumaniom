"""Typed projection from structured YAML into Trainer runtime arguments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from humaniom.training.runtime.context import TopologySpec
from humaniom.training.runtime.decision import RuntimeDecision, canonical_digest
from humaniom.config.structured import ConfigError, get_path
from humaniom.training.config.training import (
    default_run_name,
    derive_batch,
    parse_integer_list,
    resolved_config_digest,
    training_adapter,
)


@dataclass(frozen=True)
class TrainingProjection:
    """Rank-independent inputs used to construct TrainingArguments."""

    values: dict[str, Any]
    batch: dict[str, int]
    run_name: str
    topology: TopologySpec
    runtime_decision_digest: str
    vla_variant_explicit: bool
    dataset_plan_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "humaniom.training_projection.v1",
            "values": self.values,
            "batch": self.batch,
            "run_name": self.run_name,
            "topology": self.topology.to_dict(),
            "runtime_decision_digest": self.runtime_decision_digest,
            "vla_variant_explicit": self.vla_variant_explicit,
            "dataset_plan_digest": self.dataset_plan_digest,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(
            {
                "schema": "humaniom.training_projection.v1",
                "values": self.values,
                "batch": self.batch,
                "run_name": self.run_name,
                "topology": self.topology.to_dict(),
                "vla_variant_explicit": self.vla_variant_explicit,
                "dataset_plan_digest": self.dataset_plan_digest,
            }
        )


def build_training_projection(
    config: Mapping[str, Any],
    topology: TopologySpec,
    runtime_decision: RuntimeDecision,
) -> TrainingProjection:
    """Project config directly to typed dataclass keyword values without argv."""

    actual_config_digest = resolved_config_digest(config)
    if runtime_decision.config_digest != actual_config_digest:
        raise ConfigError(
            "RuntimeDecision config_digest does not match the resolved config"
        )
    batch = derive_batch(config, topology)
    run_name = default_run_name(config, batch)
    adapter = training_adapter(config)
    if adapter is not None:
        values = adapter.project_arguments(config, batch, runtime_decision)
        return TrainingProjection(
            values=values, batch=batch, run_name=run_name, topology=topology,
            runtime_decision_digest=runtime_decision.digest, vla_variant_explicit=True,
        )
    values: dict[str, Any] = {}
    dataset_plan = _load_dataset_plan(config)

    if runtime_decision.pretrained_model_path:
        values["pretrained_model_name_or_path"] = (
            runtime_decision.pretrained_model_path
        )

    split_json = get_path(config, "data.selection.split_json")
    if _is_set(split_json):
        values["split_jsons"] = [str(split_json)]

    _project_model(values, config)
    _project_train_limits(values, config)
    _project_optimizer(values, config, batch)
    _project_logging(values, config, run_name)
    from humaniom.tasks.registry import get_task_plugin

    task_plugin = get_task_plugin(str(get_path(config, "task.name")))
    task_contribution = dict(
        task_plugin.project_training_arguments(
            config,
            dataset_plan=dataset_plan,
        )
    )
    overlap = sorted(set(values) & set(task_contribution))
    if overlap:
        raise ConfigError(
            "Training projection ownership conflict between common and task "
            f"plugin fields: {', '.join(overlap)}"
        )
    values.update(task_contribution)

    return TrainingProjection(
        values=values,
        batch=batch,
        run_name=run_name,
        topology=topology,
        runtime_decision_digest=runtime_decision.digest,
        vla_variant_explicit=_is_set(get_path(config, "model.vla.variant")),
        dataset_plan_digest=(
            dataset_plan.digest() if dataset_plan is not None else None
        ),
    )


def instantiate_training_arguments(projection: TrainingProjection):
    """Delegate runtime argument construction to the selected task plugin."""

    from humaniom.tasks.registry import get_task_plugin

    task_name = str(projection.values["task_name"])
    return get_task_plugin(task_name).instantiate_training_arguments(
        dict(projection.values)
    )


def project_video_action_training_arguments(
    config: Mapping[str, Any],
    *,
    dataset_plan: Any | None,
) -> dict[str, Any]:
    """Project fields owned by the video-action task compatibility carrier."""

    values: dict[str, Any] = {}
    _project_video_action_model_compatibility(values, config)
    _project_model_video(values, config)
    _project_data(values, config, dataset_plan=dataset_plan)
    _project_data_video(values, config)
    _project_action(values, config)
    _project_video_conditioning(values, config)
    _project_diffusion(values, config)
    _project_dataloader(values, config)
    _project_evaluation(values, config)
    return values


def _project_model(values: dict[str, Any], config: Mapping[str, Any]) -> None:
    from humaniom.models.registry import get_model_provider

    model_family = str(get_path(config, "model.family"))
    values.update(
        {
            "model_family": model_family,
            "model_variant": str(
                get_path(config, "model.variant", "qwen3_5_ltx_moe")
            ),
            "task_name": str(get_path(config, "task.name", "joint_vlm_video_action")),
            "task_execution_profile": str(
                get_path(config, "task.execution.profile", "standard")
            ),
            "data_execution_kind": str(
                get_path(config, "data.execution.kind", "single_stream")
            ),
        }
    )
    provider = get_model_provider(model_family)
    contribution = dict(provider.project_training_arguments(config))
    overlap = sorted(set(values) & set(contribution))
    if overlap:
        raise ConfigError(
            "Training projection ownership conflict between common and model "
            f"provider fields: {', '.join(overlap)}"
    )
    values.update(contribution)
    model_grid_builder = getattr(provider, "model_grid_contract", None)
    if model_grid_builder is not None:
        model_grid = model_grid_builder(config)
        if model_grid is not None:
            values["model_grid_contract"] = model_grid.to_dict()


def _project_video_action_model_compatibility(
    values: dict[str, Any],
    config: Mapping[str, Any],
) -> None:
    values.update(
        {
            "vla_model_variant": get_path(config, "model.vla.variant"),
            "motion_action_layout": get_path(config, "model.vla.motion_action_layout"),
            "disable_motion_expert": bool(get_path(config, "model.vla.disable_motion_expert", False)),
            "mot_detach_video_kv": bool(
                get_path(config, "model.vla.detach_video_kv", False)
            ),
            "robot_embed_enabled": bool(
                get_path(config, "model.robot_embed_enabled", False)
            ),
            "ignore_action_head_mismatched_sizes": bool(
                get_path(
                    config,
                    "model.ignore_action_head_mismatched_sizes",
                    False,
                )
            ),
            "reset_action_state_projections": bool(
                get_path(config, "model.initialization.reset_action_state_projections", False)
            ),
        }
    )


def _project_data(
    values: dict[str, Any],
    config: Mapping[str, Any],
    *,
    dataset_plan: Any | None,
) -> None:
    data_paths = []
    if dataset_plan is not None:
        data_paths = [
            str(source.manifest_repo_path or source.manifest_logical_path)
            for source in dataset_plan.enabled_sources
        ]
    if get_path(config, "data.sampling_groups") is not None:
        values["sampling_groups"] = dict(get_path(config, "data.sampling_groups"))
    values.update(
        {
            "data_backend": str(
                get_path(config, "data.backend", "auto")
            ),
            "data_paths": data_paths,
            "split_apply_tags": list(
                get_path(config, "data.selection.split_apply_tags", []) or []
            ),
            "eval_lerobot_tags": list(
                get_path(config, "data.selection.eval_lerobot_tags", []) or []
            ),
            "lazy_data": bool(get_path(config, "data.loader.lazy", True)),
            "video_backend": get_path(config, "data.loader.video_backend"),
            "torchcodec_decoder_cache_size": get_path(
                config, "data.loader.torchcodec_decoder_cache_size", 32
            ),
            "clip_anchor_stride": int(
                get_path(config, "data.loader.clip_anchor_stride", 1)
            ),
            "norm_path": get_path(config, "data.norm.action_path"),
            "norm_by_robot": bool(
                get_path(config, "data.norm.by_robot", False)
            ),
            "ignore_missing_norm": bool(
                get_path(config, "data.norm.ignore_missing", False)
            ),
            "norm_auto_compute": bool(
                get_path(config, "data.norm.auto_compute", False)
            ),
            "norm_generated_dir": str(
                Path(str(get_path(config, "experiment.output_dir")))
                / "artifacts"
                / "norm"
                / "generated"
            ),
            "norm_skip_action_semantics_validation": bool(
                get_path(
                    config,
                    "data.norm.skip_action_semantics_validation",
                    False,
                )
            ),
            "text_embed_dim": int(
                get_path(config, "data.text_embeddings.dim", 4096)
            ),
            "use_precomputed_text_embeddings": bool(
                get_path(
                    config, "data.text_embeddings.use_precomputed", True
                )
            ),
            "require_text_embeddings": bool(
                get_path(config, "data.text_embeddings.required", True)
            ),
            "text_prompt_startup_coverage_mode": str(
                get_path(
                    config,
                    "data.text_embeddings.startup_coverage_mode",
                    "strict",
                )
            ),
            "text_embedding_cache_path": get_path(
                config, "data.text_embeddings.path"
            ),
            "text_embedding_cache_paths": list(
                get_path(config, "data.text_embeddings.paths", []) or []
            ),
            "text_embedding_cache_format": str(
                get_path(config, "data.text_embeddings.format", "auto")
            ),
            "text_embedding_indexed_lru_size": int(
                get_path(
                    config, "data.text_embeddings.indexed_lru_size", 1024
                )
            ),
            "disable_lang": bool(
                get_path(
                    config, "data.text_embeddings.disable_language", False
                )
            ),
            "fallback_text_prompt": str(
                get_path(config, "data.text_embeddings.fallback_prompt", "")
            ),
            "add_joint_in_action": bool(
                get_path(config, "data.action.add_joint", False)
            ),
            "indexed_multi_source_mixed_source_batch": bool(
                get_path(config, "data.indexed_multi_source.mixed_source_batch", False)
            ),
            "lerobot_index_cache_dir": get_path(
                config, "data.indexed_multi_source.lerobot_index.cache_dir"
            ),
            "lerobot_index_workers": int(
                get_path(config, "data.indexed_multi_source.lerobot_index.workers", 8)
            ),
            "lerobot_index_rebuild": bool(
                get_path(config, "data.indexed_multi_source.lerobot_index.rebuild", False)
            ),
            "lerobot_index_route_state_cache_size": int(
                get_path(
                    config,
                    "data.indexed_multi_source.lerobot_index.route_state_cache_size",
                    8,
                )
            ),
            "route_catalog_cache_dir": get_path(
                config, "data.indexed_multi_source.catalog.cache_dir"
            ),
            "route_catalog_fallback_path": get_path(
                config, "data.indexed_multi_source.catalog.fallback_path"
            ),
            "route_catalog_workers": int(
                get_path(config, "data.indexed_multi_source.catalog.workers", 8)
            ),
            "route_catalog_rebuild": bool(
                get_path(config, "data.indexed_multi_source.catalog.rebuild", False)
            ),
            "dataset_specific_mlp_enabled": bool(
                get_path(
                    config,
                    "identity.dataset_specific_mlp_enabled",
                    False,
                )
            ),
        }
    )
    optional = {
        "camera_info_path": "data.optional_paths.camera_info_path",
        "dataset_video_size_map_path": "data.optional_paths.video_size_map_path",
    }
    for key, path in optional.items():
        value = get_path(config, path)
        if _is_set(value):
            values[key] = value
    for key, path, default in (
        ("third_view_id_start", "data.views.third_view_id_start", 0),
        ("first_view_id_start", "data.views.first_view_id_start", 64),
        ("unknown_view_id_start", "data.views.unknown_view_id_start", 128),
    ):
        if get_path(config, path) is not None:
            values[key] = int(get_path(config, path, default))


def _load_dataset_plan(config: Mapping[str, Any]):
    if (
        get_path(config, "data.sources") is None
        and not _is_set(get_path(config, "data.plan"))
    ):
        return None
    from humaniom.data.config.dataset_plan import load_dataset_plan

    return load_dataset_plan(config)


def _project_data_video(
    values: dict[str, Any], config: Mapping[str, Any]
) -> None:
    values.update(
        {
            "video_height": int(get_path(config, "data.video.height")),
            "video_width": int(get_path(config, "data.video.width")),
            "video_num_frames": _video_num_frames(config),
            "video_fps": float(get_path(config, "data.video.fps")),
            "sparse_history_video_num_frames": int(
                get_path(config, "data.video.sparse_history_frames", 0)
            ),
            "future_video_num_frames": int(
                get_path(config, "data.video.future_frames", 10)
            ),
            "multiview_layout": get_path(
                config, "data.video.multiview_layout"
            ),
            "shuffle_multiview_order": bool(
                get_path(config, "data.video.shuffle_multiview_order", True)
            ),
            "vla_transform": get_path(config, "data.video.transform"),
            "sparse_history_fps": float(
                get_path(config, "data.video.sparse_history_fps", 1.0)
            ),
            "sparse_history_simulate_short_history_prob": float(
                get_path(
                    config,
                    "data.video.sparse_history_simulate_short_history_prob",
                    0.05,
                )
            ),
        }
    )


def _project_model_video(
    values: dict[str, Any], config: Mapping[str, Any]
) -> None:
    values.update(
        {
            "use_view_embedding": bool(
                get_path(config, "model.video.use_view_embedding", True)
            ),
            "concat_view_embedding": bool(
                get_path(config, "model.video.concat_view_embedding", False)
            ),
            "view_embedding_dim": int(
                get_path(config, "model.video.view_embedding_dim", 16)
            ),
            "max_view_embeddings": int(
                get_path(config, "model.video.max_view_embeddings", 128)
            ),
            "use_cross_view_attention": bool(
                get_path(
                    config,
                    "model.video.cross_view_attention.enabled",
                    False,
                )
            ),
            "batched_grouped_cross_view_attention": bool(
                get_path(
                    config,
                    "model.video.cross_view_attention.batched_grouped",
                    True,
                )
            ),
            "cross_view_attention_layers": _csv(
                get_path(config, "model.video.cross_view_attention.layers")
            ),
        }
    )


def _project_video_conditioning(
    values: dict[str, Any], config: Mapping[str, Any]
) -> None:
    values.update(
        {
            "conditioning_strategy": get_path(
                config, "training.video_conditioning.strategy"
            ),
            "conditioning_on_first_frame": bool(
                get_path(
                    config,
                    "training.video_conditioning.on_first_frame",
                    True,
                )
            ),
        }
    )


def _project_action(
    values: dict[str, Any],
    config: Mapping[str, Any],
) -> None:
    state_enabled = bool(get_path(config, "model.state_input.enabled", False))
    require_state = state_enabled and str(
        get_path(config, "data.state.missing_policy", "zero_mask")
    ).lower() == "error"
    values.update(
        {
            "target_action_fps": float(
                get_path(config, "data.action.target_fps")
            ),
            "action_layout": get_path(config, "data.action.layout"),
            "max_action_dim": int(
                get_path(config, "model.action_head.max_dim")
            ),
            "history_action_steps": int(
                get_path(config, "data.action.history_steps", 0)
            ),
            "future_action_steps": int(
                get_path(config, "data.action.future_steps")
            ),
            "action_hidden_size": int(
                get_path(config, "model.action_head.hidden_size")
            ),
            "action_num_heads": int(
                get_path(config, "model.action_head.num_heads")
            ),
            "action_num_layers": int(
                get_path(config, "model.action_head.num_layers")
            ),
            "action_mlp_ratio": float(
                get_path(config, "model.action_head.mlp_ratio")
            ),
            "state_input_enabled": state_enabled,
            "require_state_input": require_state,
            "state_norm_path": get_path(config, "data.norm.state_path"),
            "max_state_dim": int(get_path(config, "data.state.max_dim", 128)),
            "state_horizon": int(get_path(config, "data.state.horizon", 1)),
            "state_anchor": get_path(config, "data.state.anchor", "current"),
        }
    )
    values.update(
        {
            "action_modulation_rank": int(
                get_path(config, "model.action_head.modulation_rank")
            ),
            "action_pos_emb_max_t": int(
                get_path(config, "model.action_head.pos_emb_max_t")
            ),
        }
    )


def _project_diffusion(
    values: dict[str, Any], config: Mapping[str, Any]
) -> None:
    values['hand_joint_loss_weight'] = get_path(config,'diffusion.hand_joint_loss_weight',1.0)
    for field_name, default in (
        ("enabled", False),
        ("prefix_probability", 0.6),
        ("min_prefix_steps", 1),
        ("max_prefix_steps", 32),
    ):
        values[f"rtc_{field_name}"] = get_path(config, f"training.rtc.{field_name}", default)
    mapping = {
        "action_noise_multiplier": "diffusion.action_noise_multiplier",
        "action_sigma_min": "diffusion.action_sigma_min",
        "action_sigma_max": "diffusion.action_sigma_max",
        "action_train_sigma_min": "diffusion.action_train_sigma_min",
        "action_train_sigma_max": "diffusion.action_train_sigma_max",
        "action_sampling_distribution": "diffusion.action_sampling_distribution",
        "action_hybrid_uniform_ratio": "diffusion.action_hybrid_uniform_ratio",
        "action_hybrid_uniform_lower": "diffusion.action_hybrid_uniform_lower",
        "action_hybrid_uniform_upper": "diffusion.action_hybrid_uniform_upper",
        "action_lognormal_mean": "diffusion.action_lognormal_mean",
        "action_lognormal_std": "diffusion.action_lognormal_std",
        "video_noise_multiplier": "diffusion.video_noise_multiplier",
        "video_high_sigma_ratio": "diffusion.video_high_sigma_ratio",
        "video_noise_beta_alpha": "training.acceleration.video_noise_beta_alpha",
        "video_noise_beta_beta": "training.acceleration.video_noise_beta_beta",
        "action_loss_weight": "diffusion.action_loss_weight",
        "video_loss_weight": "diffusion.video_loss_weight",
        "video_snr_shift": "diffusion.video_snr_shift",
        "action_snr_shift": "diffusion.action_snr_shift",
        "train_cfg_text_dropout_prob": "diffusion.train_cfg_text_dropout_prob",
        "train_cfg_unconditional_prompt": "diffusion.train_cfg_unconditional_prompt",
    }
    for key, path in mapping.items():
        values[key] = get_path(config, path)
    for key, default in (
        ("video_noise_beta_alpha", 0.0),
        ("video_noise_beta_beta", 1.0),
        ("train_cfg_text_dropout_prob", 0.0),
        ("train_cfg_unconditional_prompt", ""),
    ):
        if values.get(key) is None:
            values[key] = default
    values["share_video_action_timestep"] = bool(
        get_path(config, "diffusion.share_video_action_timestep", False)
    )
    values["true_shared_base_sigma"] = bool(
        get_path(config, "diffusion.true_shared_base_sigma", False)
    )
    values["sigma_min"] = float(
        get_path(config, "diffusion.video_sigma_min", 0.0)
    )
    values["sigma_max"] = float(
        get_path(config, "diffusion.video_sigma_max", 1.0)
    )
    values["min_timestep_boundary"] = float(
        get_path(config, "diffusion.min_timestep_boundary", 0.0)
    )
    values["max_timestep_boundary"] = float(
        get_path(config, "diffusion.max_timestep_boundary", 1.0)
    )


def _project_dataloader(
    values: dict[str, Any], config: Mapping[str, Any]
) -> None:
    values.update(
        {
            "dataloader_num_workers": int(
                get_path(config, "dataloader.num_workers")
            ),
            "dataloader_eval_num_workers": (
                None
                if get_path(config, "dataloader.eval_num_workers", None) is None
                else int(get_path(config, "dataloader.eval_num_workers"))
            ),
            "dataloader_persistent_workers": bool(
                get_path(config, "dataloader.persistent_workers")
            ),
            "dataloader_prefetch_factor": int(
                get_path(config, "dataloader.prefetch_factor")
            ),
            "dataloader_pin_memory": bool(
                get_path(config, "dataloader.pin_memory")
            ),
            "enable_repo_homogeneous_batch_sampler": bool(
                get_path(
                    config,
                    "dataloader.repo_homogeneous_batch_sampler.enabled",
                    False,
                )
            ),
            "repo_batch_sampler_alpha": float(
                get_path(
                    config,
                    "dataloader.repo_homogeneous_batch_sampler.alpha",
                    0.6,
                )
            ),
            "repo_batch_sampler_min_prob": float(
                get_path(
                    config,
                    "dataloader.repo_homogeneous_batch_sampler.min_prob",
                    0.0,
                )
            ),
            "dataloader_fetch_timeout": float(
                get_path(config, "dataloader.fetch_timeout", 0.0)
            ),
            "dataloader_rebuild_warmup_timeout": float(
                get_path(config, "dataloader.rebuild_warmup_timeout", 0.0)
            ),
            "dataloader_hard_worker_shutdown": bool(
                get_path(config, "dataloader.hard_worker_shutdown", False)
            ),
            "dataloader_worker_shutdown_grace_timeout": float(
                get_path(config, "dataloader.worker_shutdown_grace_timeout", 5.0)
            ),
            "dataloader_worker_stack_dump": bool(
                get_path(config, "dataloader.worker_stack_dump", False)
            ),
            "dataloader_max_consecutive_rebuild_failures": int(
                get_path(config, "dataloader.max_consecutive_rebuild_failures", 0)
            ),
            "dataloader_rank_ready_guard": bool(
                get_path(config, "dataloader.rank_ready_guard", False)
            ),
            "dataloader_rank_ready_guard_max_fetch_retries": int(
                get_path(config, "dataloader.rank_ready_guard_max_fetch_retries", 1)
            ),
            "dataloader_rank_ready_guard_max_global_skips": int(
                get_path(config, "dataloader.rank_ready_guard_max_global_skips", 100)
            ),
            "dataloader_rank_ready_guard_log_every": int(
                get_path(config, "dataloader.rank_ready_guard_log_every", 1)
            ),
            "dataloader_retain_workers_on_collate_shape_error": bool(
                get_path(config, "dataloader.retain_workers_on_collate_shape_error", False)
            ),
            "dataloader_worker_memory_guard": bool(
                get_path(config, "dataloader.worker_memory_guard", False)
            ),
            "dataloader_worker_memory_threshold_pct": float(
                get_path(config, "dataloader.worker_memory_threshold_pct", 99.0)
            ),
            "dataloader_worker_memory_effective_guard": bool(
                get_path(config, "dataloader.worker_memory_effective_guard", False)
            ),
            "dataloader_async_device_prefetch": bool(
                get_path(config, "dataloader.async_device_prefetch", False)
            ),
            "dataloader_device_prefetch_depth": int(
                get_path(config, "dataloader.device_prefetch_depth", 1)
            ),
        }
    )


def _project_train_limits(
    values: dict[str, Any], config: Mapping[str, Any]
) -> None:
    values["checkpoint_publication"] = get_path(config, "training.checkpoint_publication", "native")
    values["epoch_weight_archive"] = get_path(config, "training.epoch_weight_archive", False)
    max_steps = get_path(config, "training.max_steps")
    if max_steps is not None:
        values["max_steps"] = int(max_steps)
    else:
        values["num_train_epochs"] = float(
            get_path(config, "training.train_epochs")
        )


def _project_optimizer(
    values: dict[str, Any],
    config: Mapping[str, Any],
    batch: Mapping[str, int],
) -> None:
    projected = {
            "bf16": bool(get_path(config, "optimizer.bf16")),
            "tf32": bool(get_path(config, "optimizer.tf32")),
            "fp16": bool(get_path(config, "optimizer.fp16")),
            "per_device_train_batch_size": int(
                get_path(config, "batch.per_device_train")
            ),
            "per_device_eval_batch_size": int(
                get_path(config, "batch.per_device_eval")
            ),
            "learning_rate": float(
                get_path(config, "optimizer.learning_rate")
            ),
            "weight_decay": float(get_path(config, "optimizer.weight_decay")),
            "warmup_steps": int(get_path(config, "optimizer.warmup_steps")),
            "warmup_ratio": float(get_path(config, "optimizer.warmup_ratio")),
            "lr_scheduler_kwargs": dict(get_path(config, "optimizer.lr_scheduler_kwargs", {})),
            "lr_scheduler_type": get_path(
                config, "optimizer.lr_scheduler_type"
            ),
            "gradient_accumulation_steps": int(batch["grad_acc"]),
            "logging_steps": int(get_path(config, "training.log_steps")),
            "max_grad_norm": float(get_path(config, "optimizer.max_grad_norm")),
        }
    values.update(projected)


def _project_evaluation(
    values: dict[str, Any], config: Mapping[str, Any]
) -> None:
    values.update(
        {
            "eval_strategy": get_path(config, "training.eval_strategy"),
            "eval_steps": int(get_path(config, "training.eval_steps")),
            "eval_only": bool(get_path(config, "training.eval_only", False)),
            "eval_skip_numeric_metrics": bool(
                get_path(
                    config, "training.eval_skip_numeric_metrics", False
                )
            ),
            "eval_save_videos": bool(
                get_path(config, "training.eval_save_videos")
            ),
            "eval_save_gt": bool(get_path(config, "training.eval_save_gt")),
            "eval_num_videos": int(
                get_path(config, "training.eval_num_videos")
            ),
            "eval_save_video_fps": int(
                get_path(config, "training.eval_save_video_fps", 0)
            ),
            "eval_video_sample_strategy": get_path(
                config, "training.eval_video_sample_strategy", "default"
            ),
            "eval_video_fixed_indices": parse_integer_list(
                get_path(
                    config,
                    "training.eval_video_fixed_indices",
                    None,
                ),
                field_name="training.eval_video_fixed_indices",
            ),
            "eval_video_guidance": float(
                get_path(config, "training.eval_video_guidance", 1.0)
            ),
            "eval_video_seed": int(
                get_path(config, "training.eval_video_seed", 0)
            ),
            "eval_log_videos_to_tensorboard": bool(
                get_path(
                    config,
                    "training.eval_log_videos_to_tensorboard",
                    True,
                )
            ),
            "eval_subset_size": int(
                get_path(config, "training.eval_subset_size", 0)
            ),
            "max_eval_batches": int(
                get_path(config, "training.max_eval_batches", 20)
            ),
            "eval_one_sample_per_source": bool(
                get_path(config, "training.eval_one_sample_per_source", False)
            ),
            "eval_source_groups": dict(get_path(config, "training.eval_source_groups", {}) or {}),
            "eval_source_coverage_max_samples": int(
                get_path(config, "training.eval_source_coverage_max_samples", 0)
            ),
            "action_eval_stride": int(
                get_path(config, "training.action_eval_stride", 0)
            ),
            "eval_openloop_strict": bool(
                get_path(config, "training.eval_openloop_strict", False)
            ),
            "log_action_timestep_buckets": bool(
                get_path(
                    config, "training.log_action_timestep_buckets", False
                )
            ),
            "train_eval_subset_size": int(
                get_path(config, "training.train_eval_subset_size", 0)
            ),
            "eval_from_train_subset": bool(
                get_path(config, "training.eval_from_train_subset", False)
            ),
            "save_strategy": get_path(config, "training.save_strategy"),
            "load_best_model_at_end": False,
            "save_steps": int(get_path(config, "training.save_steps")),
            "save_total_limit": int(
                get_path(config, "training.save_total_limit")
            ),
        }
    )
    denoised_steps = get_path(config, "training.eval_video_denoised_steps")
    if _is_set(denoised_steps):
        values["eval_video_denoised_steps"] = int(denoised_steps)


def _project_logging(
    values: dict[str, Any],
    config: Mapping[str, Any],
    run_name: str,
) -> None:
    output_dir = str(get_path(config, "experiment.output_dir"))
    values.update(
        {
            "deepspeed": get_path(config, "deepspeed.config"),
            "report_to": get_path(config, "training.report_to"),
            "run_name": run_name,
            "output_dir": output_dir,
            "logging_dir": str(
                get_path(config, "training.logging_dir", output_dir)
            ),
            "seed": int(get_path(config, "experiment.seed")),
            "ddp_timeout": int(get_path(config, "training.ddp_timeout")),
            "smoke_test": bool(
                get_path(config, "training.smoke_test", False)
            ),
            "smoke_test_steps": int(
                get_path(config, "training.smoke_test_steps", 1)
            ),
            "profile_steps": int(
                get_path(config, "training.profiling.steps", 0)
            ),
            "profile_sync_cuda": bool(
                get_path(config, "training.profiling.sync_cuda", False)
            ),
            "skip_eval_dataset": bool(
                get_path(config, "training.skip_eval_dataset", False)
            ),
        }
    )


def _video_num_frames(config: Mapping[str, Any]) -> int:
    return int(get_path(config, "data.video.future_frames", 10)) + 1


def _is_set(value: Any) -> bool:
    return value is not None and str(value) != ""


def _csv(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    return str(value)
