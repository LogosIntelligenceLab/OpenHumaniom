"""Unified paired-data assembly through the shared video-action lifecycle."""

from __future__ import annotations

from dataclasses import replace

from humaniom.data.joint_vlm_video_action import (
    adapt_video_action_bundle_for_joint_reasoner,
)
from humaniom.tasks.joint_vlm_video_action.assembly import (
    prepare_training_data as prepare_video_action_data,
)


def prepare_training_data(
    training_args,
    *,
    data_config,
    checkpoint_config_path,
    model_runtime_settings,
):
    if model_runtime_settings is None:
        raise ValueError("Unified-RG data assembly requires runtime settings")
    if int(model_runtime_settings.processor_bundle.pad_token_id) != int(
        training_args.unified_reasoner_pad_token_id
    ):
        raise ValueError(
            "Unified checkpoint processor pad token disagrees with data schema"
        )
    base = prepare_video_action_data(
        training_args,
        data_config=data_config,
        checkpoint_config_path=checkpoint_config_path,
        model_runtime_settings=None,
    )
    bundle = adapt_video_action_bundle_for_joint_reasoner(
        base.data_module,
        processor_bundle=model_runtime_settings.processor_bundle,
        third_view_id_start=int(training_args.third_view_id_start),
        first_view_id_start=int(training_args.first_view_id_start),
        config={
            "model": {"action_head": {"max_dim": training_args.max_action_dim}},
            "data": {
                "reasoner": {"image": data_config.reasoner_image_config},
                "optional_paths": {"camera_info_path": data_config.camera_info_path},
                "views": {"unknown_view_id_start": data_config.unknown_view_id_start},
                "action": {
                    "future_steps": training_args.future_action_steps,
                },
                "state": {
                    "max_dim": training_args.max_state_dim,
                    "horizon": training_args.state_horizon,
                },
            },
        },
    )
    return replace(
        base,
        data_module=bundle,
        train_data_collator=bundle.data_collator,
    )


__all__ = ["prepare_training_data"]
