from dataclasses import dataclass
from typing import Any

from humaniom.contracts.model_grid import ModelGridContract
from humaniom.data.builder import build_video_action_data_bundle
from humaniom.data.config import VideoActionDataConfig
from humaniom.data.resolved_plan import (
    ResolvedDataPlanRunContext,
    apply_resolved_data_plan_runtime,
    build_resolved_data_plan,
)
from humaniom.models.checkpointing.dataset_vocab import (
    _collect_dataset_mlp_vocab,
    _validate_dataset_mlp_checkpoint_mode,
)
from humaniom.training.checkpointing.artifacts.data import (
    write_data_module_runtime_artifacts,
    write_resolved_action_norm_artifact,
)
from humaniom.models.checkpointing.inspection import _read_checkpoint_config
from humaniom.runtime.logging import (
    _emit_repo_batch_sampler_preview,
    _emit_startup_message,
    _safe_dataset_len,
)


@dataclass(frozen=True)
class TrainingDataAssembly:
    """Datasets, collation, and dataset-specific model vocabulary."""

    data_module: Any
    train_data_collator: Any
    checkpoint_dataset_vocab: list[str] | None
    dataset_mlp_vocab: list[str]
    required_robot_identities: tuple[str, ...]


def prepare_training_data(
    training_args,
    *,
    data_config,
    checkpoint_config_path,
    model_runtime_settings=None,
) -> TrainingDataAssembly:
    """Build the formal data module and derive dataset-owned model metadata."""

    del model_runtime_settings

    from humaniom.data.repo_samplers import (
        MultiSourceBatchSampler,
        RepoHomogeneousBatchSampler,
    )

    if data_config is None:
        from humaniom.training.config.data_projection import (
            project_video_action_data_config,
        )

        data_config = project_video_action_data_config(training_args)
    if not isinstance(data_config, VideoActionDataConfig):
        raise TypeError(
            "runner.train requires VideoActionDataConfig; "
            f"got {type(data_config).__name__}"
        )

    data_module = build_video_action_data_bundle(
        data_config,
        include_eval=not bool(getattr(training_args, "skip_eval_dataset", False)),
    )
    action_norm_resolution = data_module.get("action_norm_resolution")
    if (
        isinstance(action_norm_resolution, dict)
        and action_norm_resolution.get("resolved_path")
    ):
        training_args.norm_path = str(
            action_norm_resolution["resolved_path"]
        )
    resolved_data_plan = None
    if data_config.dataset_plan is not None:
        max_steps = int(getattr(training_args, "max_steps", 0) or 0)
        resolved_data_plan = build_resolved_data_plan(
            data_config,
            data_module,
            ResolvedDataPlanRunContext(
                model_grid=ModelGridContract.from_dict(
                    getattr(training_args, "model_grid_contract", {}) or {}
                ),
                per_device_train_batch_size=int(
                    training_args.per_device_train_batch_size
                ),
                per_device_eval_batch_size=int(
                    training_args.per_device_eval_batch_size
                ),
                world_size=int(getattr(training_args, "world_size", 1) or 1),
                gradient_accumulation_steps=int(
                    training_args.gradient_accumulation_steps
                ),
                max_steps=max_steps if max_steps > 0 else None,
                train_epochs=(
                    None
                    if max_steps > 0
                    else float(training_args.num_train_epochs)
                ),
                mixed_source_batch=bool(
                    training_args.indexed_multi_source_mixed_source_batch
                ),
                source_alpha=float(training_args.repo_batch_sampler_alpha),
                min_source_probability=float(
                    training_args.repo_batch_sampler_min_prob
                ),
            ),
        )
        apply_resolved_data_plan_runtime(data_module, resolved_data_plan)

    if bool(getattr(training_args, "should_save", False)):
        try:
            data_manifest = data_module.data_manifest
            if isinstance(action_norm_resolution, dict):
                norm_manifest = dict(data_manifest.get("norm", {}) or {})
                norm_manifest["resolution"] = {
                    key: action_norm_resolution[key]
                    for key in (
                        "status",
                        "generation_digest",
                        "semantic_validation",
                    )
                    if action_norm_resolution.get(key) is not None
                }
                data_manifest["norm"] = norm_manifest
            if resolved_data_plan is not None:
                resolved = resolved_data_plan.get("resolved") or {}
                data_manifest["resolved_data_plan"] = {
                    "path": "artifacts/data/resolved_data_plan.json",
                    "dataset_plan_digest": resolved_data_plan.get(
                        "dataset_plan_digest"
                    ),
                    "train_pool_digest": (
                        resolved.get("train_pool") or {}
                    ).get("digest"),
                    "eval_pool_digest": (
                        resolved.get("eval_pool") or {}
                    ).get("digest"),
                    "text_coverage_digest": (
                        resolved.get("text_coverage") or {}
                    ).get("digest"),
                    "text_embedding_producer_digest": (
                        resolved.get("text_embedding_producer") or {}
                    ).get("digest"),
                    "video_pipeline_digest": (
                        resolved.get("video_pipeline") or {}
                    ).get("digest"),
                    "sampling_digest": (resolved.get("sampling") or {}).get(
                        "digest"
                    ),
                }
            if isinstance(action_norm_resolution, dict):
                write_resolved_action_norm_artifact(
                    training_args.output_dir,
                    action_norm_resolution,
                )
            write_data_module_runtime_artifacts(
                training_args.output_dir,
                data_module.data_module_summary,
                data_manifest,
                resolved_data_plan,
            )
        except Exception as exc:
            _emit_startup_message(
                f"[data-artifacts][warn] could not write Phase 2 data artifacts: {exc}"
            )
    _emit_startup_message(
        "dataset summary: train_samples=%s eval_samples=%s"
        % (
            _safe_dataset_len(data_module.get("train_dataset")) or "unknown",
            _safe_dataset_len(data_module.get("eval_dataset")) or "none",
        )
    )
    sampling_summary = data_module.get("sampling_summary")
    if sampling_summary:
        _emit_startup_message(
            "dataset plan sampling: strategy=%s seed=%s sources=%s buckets=%s"
            % (
                sampling_summary.get("strategy"),
                sampling_summary.get("seed"),
                sampling_summary.get("source_counts"),
                sampling_summary.get("bucket_counts"),
            )
        )
    _emit_repo_batch_sampler_preview(
        training_args,
        data_module.get("train_dataset"),
        repo_sampler_cls=RepoHomogeneousBatchSampler,
        multi_source_sampler_cls=MultiSourceBatchSampler,
    )
    train_data_collator = data_module["data_collator"]

    checkpoint_config = (
        _read_checkpoint_config(checkpoint_config_path)
        if checkpoint_config_path
        else {}
    )
    checkpoint_dataset_vocab = checkpoint_config.get("dataset_mlp_vocab", None)
    checkpoint_dataset_vocab = (
        list(checkpoint_dataset_vocab or [])
        if checkpoint_dataset_vocab is not None
        else None
    )
    _validate_dataset_mlp_checkpoint_mode(
        training_args,
        checkpoint_dataset_vocab,
        checkpoint_selected=bool(checkpoint_config_path),
        checkpoint_dataset_specific_mlp_enabled=checkpoint_config.get(
            "dataset_specific_mlp_enabled"
        ),
    )
    dataset_mlp_vocab = _collect_dataset_mlp_vocab(
        data_module,
        training_args,
        checkpoint_vocab=checkpoint_dataset_vocab,
    )
    _emit_startup_message(
        "dataset-specific MLP: enabled=%s vocab=%s"
        % (
            str(bool(getattr(training_args, "dataset_specific_mlp_enabled", False))),
            dataset_mlp_vocab,
        )
    )
    required_robot_identities = data_module.required_robot_identities
    _emit_startup_message(
        "robot identities required by target data: %s"
        % (list(required_robot_identities),)
    )
    return TrainingDataAssembly(
        data_module=data_module,
        train_data_collator=train_data_collator,
        checkpoint_dataset_vocab=checkpoint_dataset_vocab,
        dataset_mlp_vocab=dataset_mlp_vocab,
        required_robot_identities=required_robot_identities,
    )
