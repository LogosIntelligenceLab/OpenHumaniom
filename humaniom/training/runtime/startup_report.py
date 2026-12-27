"""Human-readable rank-0 summary for every canonical training run."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from humaniom.config.structured import get_path
from humaniom.training.config.projection import TrainingProjection
from humaniom.training.runtime.context import RuntimeContext
from humaniom.training.runtime.decision import RuntimeDecision


def emit_startup_report(
    config: Mapping[str, Any],
    *,
    projection: TrainingProjection,
    runtime_decision: RuntimeDecision,
    runtime: RuntimeContext,
    output_dir: str | Path,
    log_path: str | Path,
) -> Path:
    """Print and persist the resolved startup summary on global rank 0."""

    summary_path = Path(output_dir) / "logs" / "startup_summary.txt"
    if not runtime.is_global_rank0:
        return summary_path
    summary = build_startup_summary(
        config,
        projection=projection,
        runtime_decision=runtime_decision,
        runtime=runtime,
        output_dir=output_dir,
        log_path=log_path,
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary + "\n", encoding="utf-8")
    print(summary, flush=True)
    return summary_path


def build_startup_summary(
    config: Mapping[str, Any],
    *,
    projection: TrainingProjection,
    runtime_decision: RuntimeDecision,
    runtime: RuntimeContext,
    output_dir: str | Path,
    log_path: str | Path,
) -> str:
    """Render the operator-facing training settings without side effects."""

    values = projection.values
    batch = projection.batch
    plan_summary = _dataset_plan_summary(config)
    model_summary = _model_summary(config)
    lines = [
        "=" * 72,
        "humaniom training startup",
        "=" * 72,
        _line(
            "experiment",
            recipe=get_path(config, "experiment.recipe_name"),
            dataset=get_path(config, "experiment.dataset_name"),
            run_name=projection.run_name,
            seed=get_path(config, "experiment.seed"),
        ),
        _line(
            "output",
            directory=output_dir,
            rank_log=log_path,
            resolved_config=Path(output_dir) / "training_config.yaml",
            projection=Path(output_dir) / "training_projection.json",
            runtime_decision=Path(output_dir) / "runtime_decision.json",
        ),
        _line(
            "runtime",
            attempt=runtime.attempt.attempt_id,
            generation=runtime.attempt.generation,
            world=projection.topology.world_size,
            local_world=projection.topology.local_world_size,
            nodes=projection.topology.nnodes,
        ),
        _line(
            "checkpoint",
            mode=runtime_decision.checkpoint_mode,
            path=runtime_decision.selected_checkpoint_path,
            reason=runtime_decision.selection_reason,
        ),
        _line(
            "data",
            manifest=get_path(config, "data.manifest"),
            plan=get_path(config, "data.plan"),
            inline_sources=(
                len(get_path(config, "data.sources", []) or [])
                if get_path(config, "data.sources") is not None
                else None
            ),
            batch_schema=get_path(config, "data.batch_schema"),
            validation=get_path(config, "data.validation.mode"),
        ),
        _line(
            "data_plan",
            strategy=plan_summary.get("strategy"),
            epoch_semantics=plan_summary.get("epoch_semantics"),
            sources=plan_summary.get("sources"),
            weights=plan_summary.get("weights"),
            source_sizes=plan_summary.get("source_sizes"),
            source_profiles=plan_summary.get("source_runtime_profiles"),
        ),
        _line("model", **dict(model_summary)),
        _line(
            "task",
            name=get_path(config, "task.name"),
            profile=get_path(config, "task.execution.profile"),
            data_execution=get_path(config, "data.execution.kind"),
        ),
        _line(
            "sequence",
            sample_hard_max_tokens=get_path(
                config,
                "data.sequence.sample_hard_max_tokens",
            ),
        ),
        _line(
            "media",
            image_max_pixels=get_path(config, "data.image.max_pixels"),
            video_max_frames=get_path(config, "data.video.max_frames"),
            video_high_resolution_max_pixels=get_path(
                config,
                "data.video.high_resolution_max_pixels",
            ),
            video_low_resolution_max_pixels=get_path(
                config,
                "data.video.low_resolution_max_pixels",
            ),
            audio_in_video=get_path(
                config,
                "data.audio.use_audio_in_video",
            ),
        ),
        _line(
            "packing",
            enabled=get_path(config, "data.packing.enabled"),
            target_tokens=get_path(config, "data.packing.target_tokens"),
            hard_max_tokens=get_path(
                config,
                "data.packing.hard_max_tokens",
            ),
            buffer_size=get_path(config, "data.packing.buffer_size"),
            replacement=get_path(config, "data.packing.replacement"),
            pad_to_target=get_path(config, "data.packing.pad_to_target"),
        ),
        _line(
            "batch",
            per_device=batch.get("per_device"),
            grad_acc=batch.get("grad_acc"),
            per_node=batch.get("per_node"),
            effective_global=batch.get("effective_global"),
        ),
        _line(
            "optimizer",
            learning_rate=values.get("learning_rate"),
            weight_decay=values.get("weight_decay"),
            max_grad_norm=values.get("max_grad_norm"),
            scheduler=values.get("lr_scheduler_type"),
            warmup_steps=values.get("warmup_steps"),
            bf16=values.get("bf16"),
            tf32=values.get("tf32"),
        ),
        _line(
            "loss",
            reduction=get_path(config, "training.loss.reduction"),
        ),
        _line(
            "trainer",
            remove_unused_columns=get_path(
                config,
                "training.remove_unused_columns",
            ),
            gradient_checkpointing=get_path(
                config,
                "training.gradient_checkpointing.enabled",
            ),
        ),
        _line(
            "trainer",
            max_steps=values.get("max_steps"),
            epochs=values.get("num_train_epochs"),
            log_steps=values.get("logging_steps"),
            eval_strategy=values.get("eval_strategy"),
            eval_steps=values.get("eval_steps"),
            save_strategy=values.get("save_strategy"),
            save_steps=values.get("save_steps"),
        ),
        _line(
            "evaluation",
            strategy=values.get("eval_strategy"),
            skip_dataset=get_path(
                config,
                "training.skip_eval_dataset",
            ),
            validation=get_path(config, "data.validation.mode"),
        ),
        _line(
            "distributed",
            deepspeed=values.get("deepspeed"),
            ddp_find_unused=values.get("ddp_find_unused_parameters"),
        ),
        "=" * 72,
    ]
    return "\n".join(lines)


def _model_summary(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return provider-owned backbone fields for the startup report."""

    from humaniom.models.registry import get_model_provider

    family = str(get_path(config, "model.family", "") or "")
    summary = get_model_provider(family).startup_summary(config)
    if not isinstance(summary, Mapping):
        raise TypeError(
            f"Model provider {family!r} returned a non-mapping startup summary"
        )
    values = dict(summary)
    reported_family = values.pop("family", family)
    return {"family": reported_family, **values}


def _line(section: str, **values: Any) -> str:
    rendered = " ".join(
        f"{key}={_display(value)}" for key, value in values.items()
    )
    return f"{section}: {rendered}"


def _display(value: Any) -> str:
    if value is None or value == "":
        return "none"
    return str(value)


def _dataset_plan_summary(config: Mapping[str, Any]) -> dict[str, Any]:
    sampler = get_path(config, "data.execution.sampler_kind")
    if sampler:
        return {"strategy": sampler, "sources": [get_path(config, "data.manifest")]}
    if (
        get_path(config, "data.sources") is None
        and not get_path(config, "data.plan")
    ):
        return {}
    try:
        from humaniom.data.config.dataset_plan import load_dataset_plan

        plan = load_dataset_plan(dict(config))
        if plan is None:
            return {}
        weights = {
            binding.id: binding.sampling.weight
            for binding in plan.sources
            if binding.enabled and binding.sampling.weight is not None
        }
        return {
            "strategy": plan.sampling.strategy,
            "epoch_semantics": (
                "full_pass" if plan.sampling.strategy == "concat_epoch" else "none"
            ),
            "sources": [binding.id for binding in plan.sources if binding.enabled],
            "weights": weights or None,
            "source_sizes": {},
            "source_runtime_profiles": None,
        }
    except Exception as exc:
        return {"strategy": f"unresolved({type(exc).__name__})"}
