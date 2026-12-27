"""Trainer construction for Unified."""

from __future__ import annotations


def build_joint_vlm_video_action_trainer(
    *,
    training_args,
    model,
    data_module,
    train_data_collator,
    task_execution_plan,
):
    from humaniom.tasks.joint_vlm_video_action.trainer import (
        StatelessReasonerJointTrainer,
    )

    if task_execution_plan.trainer_profile != "stateless_reasoner":
        raise ValueError("Unsupported Unified Trainer profile")
    extras = getattr(data_module, "extras", {})
    trainer = StatelessReasonerJointTrainer(
        model=model,
        args=training_args,
        train_dataset=data_module.train_dataset,
        eval_dataset=data_module.eval_dataset,
        data_collator=data_module.data_collator,
        train_data_collator=train_data_collator,
        callbacks=extras.get("callbacks"),
    )
    trainer.task_execution_plan = task_execution_plan
    trainer.rank_dataloader = extras.get("train_dataloader")
    trainer.checkpoint_metadata = extras.get("checkpoint_metadata")
    return trainer


__all__ = ["build_joint_vlm_video_action_trainer"]
