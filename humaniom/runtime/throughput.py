# Copyright 2026 Humaniom Team. All rights reserved.
# Shared Trainer callbacks for throughput and runtime interval synchronization.

from __future__ import annotations


from transformers import TrainerCallback


class SyncStepIntervalCallback(TrainerCallback):
    """Keep runtime step intervals aligned with the training arguments."""

    @staticmethod
    def _sync(args, state) -> None:
        for name in ("logging_steps", "eval_steps", "save_steps"):
            value = getattr(args, name, None)
            if value is None:
                continue
            setattr(state, name, value)
        max_steps = getattr(args, "max_steps", None)
        if max_steps is not None and int(max_steps) > 0:
            state.max_steps = int(max_steps)

    def on_train_begin(self, args, state, control, **kwargs):
        self._sync(args, state)
        return control

    def on_step_begin(self, args, state, control, **kwargs):
        self._sync(args, state)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        self._sync(args, state)
        return control
