"""Transactional checkpoint publication without overriding Trainer policy."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from types import MethodType

from humaniom.training.checkpointing.policy import (
    COMPLETION_FILE, link_final_artifacts, publish_checkpoint, prune_checkpoints,
)


def _main_process_action(trainer, operation):
    """Propagate rank-zero filesystem failures before the next collective."""
    import torch.distributed as distributed

    error = None
    if trainer.is_world_process_zero():
        try:
            operation()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    message = [error]
    if distributed.is_available() and distributed.is_initialized():
        distributed.broadcast_object_list(message, src=0)
    if message[0]:
        raise RuntimeError(f"Checkpoint publication failed: {message[0]}")


def _save_strategy(trainer):
    strategy = getattr(trainer.args, "save_strategy", "steps")
    return getattr(strategy, "value", strategy)


def _epoch_checkpoint_steps(trainer):
    """Read optional run-local epoch milestones without changing save cadence."""
    cached = getattr(trainer, "_epoch_checkpoint_steps", None)
    if cached is None:
        path = Path(trainer.args.output_dir) / "checkpoint_retention.json"
        values = json.loads(path.read_text()).get("epoch_steps", []) if path.exists() else []
        if any(type(value) is not int or value <= 0 for value in values):
            raise ValueError("epoch_steps must contain positive integer optimizer steps")
        cached = tuple(sorted(set(values)))
        trainer._epoch_checkpoint_steps = cached
    return cached


def _latest_only(trainer):
    return (getattr(trainer.args, "save_total_limit", None) == 1
            and not getattr(trainer.args, "load_best_model_at_end", False)
            and _save_strategy(trainer) != "best")


def _save_transaction(trainer, save, model, trial):
    root = Path(trainer._get_output_dir(trial=trial)).resolve()
    step = int(trainer.state.global_step)
    target = root / f"checkpoint-{step}"
    pending = root / ".checkpoint-pending"
    staged = pending / target.name

    if getattr(trainer, "_single_checkpoint_saved_step", None) == step:
        def retain_published():
            marker = json.loads((target / COMPLETION_FILE).read_text())
            if marker.get("global_step") != step:
                raise ValueError("Repeated save does not match the published checkpoint")
            if getattr(trainer.args, "epoch_weight_archive", False):
                from humaniom.training.checkpointing.epoch_weights import archive_epoch_weights, completed_epoch
                epoch = completed_epoch(trainer.state.epoch)
                if epoch is not None:
                    archive_epoch_weights(root, target, epoch=epoch, step=step)

        # Step-end and epoch-end callbacks may request the same immutable save.
        _main_process_action(trainer, retain_published)
        trainer.control.should_save = False
        trainer.accelerator.wait_for_everyone()
        return None

    def prepare():
        if pending.is_symlink():
            raise ValueError(f"Checkpoint staging root must not be a symlink: {pending}")
        if pending.exists():
            shutil.rmtree(pending)
        pending.mkdir(parents=True)

    _main_process_action(trainer, prepare)
    previous_output = trainer._get_output_dir
    trainer._single_checkpoint_run_dir = str(root)
    trainer._get_output_dir = lambda trial=None: str(pending)
    if _latest_only(trainer):
        trainer.state.best_model_checkpoint = None
        trainer.state.best_global_step = None
    try:
        result = save(model, trial)
        original_directory = trainer.args.output_dir
        trainer.args.output_dir = str(pending)
        try:
            trainer.control = trainer._single_checkpoint_on_save(
                trainer.args, trainer.state, trainer.control
            )
        finally:
            trainer.args.output_dir = original_directory
    finally:
        trainer._get_output_dir = previous_output
        del trainer._single_checkpoint_run_dir
    trainer.accelerator.wait_for_everyone()

    best = getattr(trainer.state, "best_model_checkpoint", None)
    remapped_best = best is not None and Path(best).parent.resolve() == pending
    if remapped_best:
        best = str(root / Path(best).name)
        trainer.state.best_model_checkpoint = best

    def publish():
        metadata = getattr(trainer, "checkpoint_metadata", None)
        if metadata is not None:
            metadata.verify(staged, step)
        publish_checkpoint(staged, target, step=step, prune=False)
        link_final_artifacts(root, target)
        if getattr(trainer.args, "epoch_weight_archive", False):
            from humaniom.training.checkpointing.epoch_weights import archive_epoch_weights, completed_epoch
            epoch = completed_epoch(trainer.state.epoch)
            if epoch is not None:
                archive_epoch_weights(root, target, epoch=epoch, step=step)
        prune_checkpoints(root, target, limit=trainer.args.save_total_limit,
                          protected=tuple(root / f"checkpoint-{value}" for value in _epoch_checkpoint_steps(trainer))
                          + (() if _latest_only(trainer) else (best,)))
        pending.rmdir()

    _main_process_action(trainer, publish)
    trainer._single_checkpoint_saved_step = step
    trainer.accelerator.wait_for_everyone()
    return result


def configure_trainer(trainer) -> None:
    """Install publication hooks while retaining this instance's configuration."""
    if getattr(trainer, "_single_checkpoint_configured", False):
        return
    if getattr(trainer.args, "epoch_weight_archive", False):
        from humaniom.training.checkpointing.epoch_weights import install_epoch_save_callback
        install_epoch_save_callback(trainer)
    if hasattr(trainer, "add_callback"):
        from transformers import TrainerCallback

        class CheckpointSchedule(TrainerCallback):
            """Apply the configured checkpoint cadence and epoch milestones."""

            def on_step_end(self, args, state, control, **kwargs):
                if int(state.global_step) in _epoch_checkpoint_steps(trainer):
                    control.should_save = True
                return control

            def on_train_begin(self, args, state, control, **kwargs):
                interval = args.save_steps
                state.save_steps = (math.ceil(state.max_steps * interval)
                                    if 0 < interval < 1 else interval)
                if _latest_only(trainer):
                    state.best_model_checkpoint = None
                    state.best_global_step = None
                return control

        trainer.add_callback(CheckpointSchedule())
    original = trainer._save_checkpoint

    def save(self, model, trial):
        return _save_transaction(self, original, model, trial)

    trainer._save_checkpoint = MethodType(save, trainer)
    trainer._single_checkpoint_on_save = trainer.callback_handler.on_save

    def on_save(args, state, control):
        if getattr(trainer, "_single_checkpoint_saved_step", None) == int(state.global_step):
            control.should_save = False
            return control
        return trainer._single_checkpoint_on_save(args, state, control)

    trainer.callback_handler.on_save = on_save
    original_save_model = trainer.save_model

    def save_model(self, output_dir=None, _internal_call=False):
        if (_save_strategy(self) != "no" and not _internal_call
                and (output_dir is None or Path(output_dir).resolve() == Path(self.args.output_dir).resolve())):
            finish_training_checkpoint(self)
            return None
        return original_save_model(output_dir=output_dir, _internal_call=_internal_call)

    trainer.save_model = MethodType(save_model, trainer)
    trainer._single_checkpoint_configured = True


def finish_training_checkpoint(trainer) -> bool:
    """Return whether the run root now links to a completed checkpoint."""
    strategy = _save_strategy(trainer)
    if strategy == "no":
        trainer.save_model()
        return False
    step = int(trainer.state.global_step)
    root = Path(trainer._get_output_dir(trial=None)).resolve()
    saved = getattr(trainer, "_single_checkpoint_saved_step", None)
    checkpoint = root / f"checkpoint-{step}"
    if strategy == "steps" and saved != step and not checkpoint.is_dir():
        trainer._save_checkpoint(trainer.model, trial=None)
        saved = step
    best = getattr(trainer.state, "best_model_checkpoint", None)
    if getattr(trainer.args, "load_best_model_at_end", False) and best is not None:
        checkpoint = Path(best)
    elif saved is not None:
        checkpoint = root / f"checkpoint-{saved}"
    if not (checkpoint / COMPLETION_FILE).is_file():
        return False
    _main_process_action(trainer, lambda: link_final_artifacts(root, checkpoint))
    trainer.accelerator.wait_for_everyone()
    return True
