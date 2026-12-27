"""Adapt pre-sharded bundles to the joint task's standard data assembly."""

from dataclasses import dataclass
import json
from pathlib import Path

from accelerate.data_loader import prepare_data_loader
from transformers import TrainerCallback, set_seed

from humaniom.contracts.robot_identity import HUMANIOM_ROBOTS
from humaniom.data.contracts import DataBuildContext, data_build_context_from_config, joint_vlm_video_action_v1_schema
from humaniom.data.execution import DataExecutionDescriptor
from humaniom.data.streams import DataStream, TrainingDataBundle
from humaniom.training.checkpointing.artifacts.data import write_data_module_runtime_artifacts
from humaniom.utils.env import require_project_env

from ..assembly import TrainingDataAssembly
from .batches import loader


class RobotTrainingCallback(TrainerCallback):
    """Preserve rank-specific stochastic inputs and record shared Trainer metrics."""

    def on_train_begin(self, args, state, control, **kwargs):
        set_seed(args.seed + args.process_index)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            with (Path(args.output_dir) / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(dict(logs, step=state.global_step)) + "\n")


@dataclass(frozen=True)
class BundleInputs:
    recipe: dict
    contract: dict
    root: Path
    checkpoint: Path
    context: DataBuildContext
    schema_config: dict

    @classmethod
    def from_config(cls, config):
        recipe = json.loads(require_project_env("RECIPE"))
        return cls(
            recipe=recipe, contract=json.loads(require_project_env("CONTRACT")),
            root=Path(config["data"]["root"]) / recipe["data"]["root"],
            checkpoint=Path(config["model"]["initialization"]["path"]),
            context=data_build_context_from_config(config),
            schema_config={"data": config["data"], "model": config["model"]},
        )

    def assemble(self, args):
        from .policy import RobotCheckpoint

        recipe = self.recipe
        if args.world_size * args.per_device_train_batch_size * args.gradient_accumulation_steps != recipe["batch"]:
            raise ValueError("Trainer batch size differs from the sampler plan")
        # Order already assigns each rank its share of the global batch.
        batches = prepare_data_loader(
            loader(self.checkpoint, self.root, recipe, args.process_index),
            num_processes=1, process_index=0, put_on_device=False, even_batches=False, dispatch_batches=False,
        )
        processor = batches.collate_fn.proc
        name = recipe["task"]
        schema = joint_vlm_video_action_v1_schema(self.schema_config, pad_token_id=processor.pad_token_id)
        execution = DataExecutionDescriptor(
            kind="paired_joint_batch", stream_names=(name,),
            sampler_kind=recipe["data"]["reader"],
            exposes_shape_buckets=recipe["data"]["reader"] == "indexed" or "sources" in recipe["data"],
        )
        stream = DataStream(name, batches.dataset, None, batches.collate_fn, schema, execution)
        model_recipe = {key: recipe[key] for key in (
            "task", "action", "state", "layout", "height", "width", "spatial_enabled",
            "expert_channels", "disable_motion_expert",
        )}
        bundle = TrainingDataBundle(
            streams={name: stream}, data_build_context=self.context,
            extras=dict(train_dataloader=batches, callbacks=[RobotTrainingCallback()],
                        model_inputs=dict(recipe=model_recipe, processor=processor),
                        checkpoint_metadata=RobotCheckpoint(recipe, self.contract, batches.dataset, schema)),
        )
        if args.should_save:
            write_data_module_runtime_artifacts(
                args.output_dir, {"train_samples": len(stream.train_dataset), "sampler": execution.sampler_kind},
                dict(recipe["data"], batch_schema=schema.to_dict()),
            )
        return TrainingDataAssembly(
            data_module=bundle, train_data_collator=stream.collator,
            checkpoint_dataset_vocab=None, dataset_mlp_vocab=[name],
            required_robot_identities=(HUMANIOM_ROBOTS[name],),
        )
