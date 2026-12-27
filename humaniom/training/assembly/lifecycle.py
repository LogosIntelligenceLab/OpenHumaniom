from humaniom.runtime.logging import _emit_startup_message
from humaniom.tasks.registry import get_task_plugin
from humaniom.training.checkpointing.artifacts.writer import (
    write_checkpoint_artifacts_from_run_root,
)
from humaniom.training.checkpointing.hf_policy import (
    configure_trainer,
    finish_training_checkpoint,
)


def run_training_lifecycle(
    training_args,
    *,
    model,
    data_module,
    train_data_collator,
    task_execution_plan,
) -> None:
    """Build the Trainer and run eval-only or train/save lifecycle operations."""

    trainer = get_task_plugin(training_args.task_name).build_trainer(
        training_args=training_args,
        model=model,
        data_module=data_module,
        train_data_collator=train_data_collator,
        task_execution_plan=task_execution_plan,
    )
    logging_dir = getattr(training_args, "logging_dir", "")
    if logging_dir:
        from transformers.integrations import TensorBoardCallback
        handler = getattr(trainer, "callback_handler", None)
        for callback in getattr(handler, "callbacks", ()):
            if isinstance(callback, TensorBoardCallback):
                # HF 5 reads the callback directory rather than TrainingArguments.
                callback.logging_dir = str(logging_dir)
    if bool(getattr(training_args, "diagnostic_single_packed_batch_enabled", False)):
        diagnostic = getattr(trainer, "run_single_packed_batch_diagnostic", None)
        if not callable(diagnostic):
            raise RuntimeError("single_packed_batch diagnostic capability is required")
        diagnostic()
        return None
    if bool(getattr(training_args, "eval_only", False)):
        restored_step = getattr(model, "_eval_artifact_global_step", None)
        if restored_step is not None:
            trainer.state.global_step = int(restored_step)
        if data_module["eval_dataset"] is None:
            raise ValueError(
                "--eval-only requires an eval dataset. Provide --split-jsons or train_eval_subset_size."
            )
        _emit_startup_message(f"eval-only in {training_args.output_dir}")
        metrics = trainer.evaluate(metric_key_prefix="eval")
        if metrics:
            trainer.log_metrics("eval", metrics)
            trainer.save_metrics("eval", metrics)
        return

    _emit_startup_message(f"Start training in {training_args.output_dir}")

    publication = getattr(training_args, "checkpoint_publication", "native")
    if type(publication) is not str or publication not in {"native", "atomic"}:
        raise ValueError("checkpoint_publication must be native or atomic")
    if publication == "atomic":
        configure_trainer(trainer)
    trainer.train()
    if publication == "atomic":
        linked = finish_training_checkpoint(trainer)
        if linked or getattr(trainer, "checkpoint_metadata", None) is not None:
            # Published links and task-owned artifacts must not be rewritten.
            return
    else:
        trainer.save_model()
    if bool(getattr(training_args, "should_save", False)):
        try:
            write_checkpoint_artifacts_from_run_root(
                training_args.output_dir,
                training_args.output_dir,
            )
        except Exception as exc:
            print(
                "[final-save][warn] could not write final checkpoint artifacts "
                f"for {training_args.output_dir}: {exc}",
                flush=True,
            )
