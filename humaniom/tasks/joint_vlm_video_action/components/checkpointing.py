"""Save model weights and inference artifacts for video-action training."""

from __future__ import annotations

import gc
import os

from transformers import trainer as hf_trainer_module
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

try:
    from transformers.trainer_utils import rotate_checkpoints as hf_rotate_checkpoints
except ImportError:  # Transformers < 5 keeps this helper on Trainer.
    hf_rotate_checkpoints = None

from humaniom.training.checkpointing.artifacts.writer import write_checkpoint_artifacts_from_run_root


class VideoActionCheckpointingMixin:
    """Save a loadable policy without training state."""

    def _uses_deepspeed_zero2(self) -> bool:
        """Return whether this Trainer is backed by a ZeRO-2 DeepSpeed engine."""
        if not bool(getattr(self, "is_deepspeed_enabled", False)):
            return False
        accelerator = getattr(self, "accelerator", None)
        deepspeed_config = getattr(accelerator, "deepspeed_config", None) or {}
        zero_config = deepspeed_config.get("zero_optimization", {}) or {}
        try:
            return int(zero_config.get("stage", 0)) == 2
        except (TypeError, ValueError):
            return False

    def save_model(self, output_dir=None, _internal_call: bool = False):
        """Save ZeRO-2 model weights without cloning them on every rank.

        Transformers asks every DeepSpeed rank for a state dict before checking
        ``args.should_save``. Accelerate's ZeRO-2 path moves and clones the full
        model on CPU, so an eight-rank node temporarily holds eight complete
        model copies even though only global rank zero writes them. Restrict the
        non-collective ZeRO-2 state-dict construction to global rank zero.

        ZeRO-3 and other distributed modes retain the upstream implementation
        because their state-dict construction can require all-rank collectives.
        """
        if not self._uses_deepspeed_zero2():
            return super().save_model(
                output_dir=output_dir,
                _internal_call=_internal_call,
            )

        output_dir = output_dir if output_dir is not None else self.args.output_dir
        if self.is_world_process_zero():
            state_dict = self.accelerator.get_state_dict(self.deepspeed)
            try:
                self._save(output_dir, state_dict=state_dict)
            finally:
                del state_dict
                gc.collect()

        if self.args.push_to_hub and not _internal_call:
            self.push_to_hub(
                commit_message="Model save",
                revision=self.args.hub_revision,
            )

    def _save_checkpoint(self, model, trial):
        """Publish the model and its inference metadata on the configured schedule."""
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

        if self.hp_search_backend is None and trial is None:
            self.store_flos()

        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)

        rank = int(getattr(self.args, "process_index", 0) or 0)
        world_size = int(getattr(self.args, "world_size", 1) or 1)

        def _sync(label: str) -> None:
            """Synchronize ranks and print the checkpoint phase on distributed runs."""
            if hasattr(self, "accelerator"):
                self.accelerator.wait_for_everyone()
            if world_size > 1:
                print(
                    f"[ckpt-save][rank{rank}] phase={label} step={int(self.state.global_step)} output_dir={output_dir}",
                    flush=True,
                )

        _sync("begin")
        self.save_model(output_dir, _internal_call=True)
        _sync("after_save_model")
        if self.args.should_save:
            try:
                write_checkpoint_artifacts_from_run_root(
                    output_dir, getattr(self, "_single_checkpoint_run_dir", run_dir)
                )
            except Exception as exc:
                print(
                    f"[ckpt-save][warn] could not write checkpoint artifacts for {output_dir}: {exc}",
                    flush=True,
                )
        _sync("after_checkpoint_artifacts")

        if (
            self.args.save_strategy in [hf_trainer_module.SaveStrategy.STEPS, hf_trainer_module.SaveStrategy.EPOCH]
            and self.state.best_global_step
        ):
            best_checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.best_global_step}"
            best_checkpoint_dir = os.path.join(run_dir, best_checkpoint_folder)
            if os.path.exists(best_checkpoint_dir):
                self.state.best_model_checkpoint = best_checkpoint_dir

        if self.args.should_save:
            save_exposure = getattr(self, "_save_checkpoint_exposure", None)
            if save_exposure is not None:
                save_exposure(output_dir)
        _sync("after_exposure")

        if self.args.push_to_hub:
            self._push_from_checkpoint(output_dir)
        _sync("after_push_to_hub")

        if self.args.should_save:
            rotate_checkpoints = getattr(self, "_rotate_checkpoints", None)
            if callable(rotate_checkpoints):
                rotate_checkpoints(use_mtime=True, output_dir=run_dir)
            elif hf_rotate_checkpoints is not None:
                hf_rotate_checkpoints(
                    output_dir=run_dir,
                    save_total_limit=self.args.save_total_limit,
                    best_model_checkpoint=self.state.best_model_checkpoint,
                    use_mtime=True,
                )
        _sync("after_rotate")
