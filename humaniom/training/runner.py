from humaniom.training.assembly.lifecycle import run_training_lifecycle
from humaniom.models.registry import get_model_provider
from humaniom.tasks.registry import get_task_plugin
from humaniom.runtime.logging import _emit_startup_message
from humaniom.training.checkpointing.training_plan import (
    resolve_training_checkpoint_plan,
)
from humaniom.training.runtime.bootstrap import (
    _bind_cuda_device_for_distributed,
    _configure_smoke_test,
)


def train(
    *,
    training_args,
    runtime_decision,
    vla_variant_explicit=False,
    data_config=None,
):
    """Run a registered model family and task through the training pipeline.

    Structured YAML configs are resolved before reaching this function and are
    projected to the same training-argument surface consumed by the existing
    Trainers. This function intentionally owns ordering only; each assembly
    stage has one explicit module owner under ``humaniom.training``.
    """

    _bind_cuda_device_for_distributed()

    _configure_smoke_test(training_args)
    family = get_model_provider(training_args.model_family)
    task = get_task_plugin(training_args.task_name)
    training_requirements = family.training_requirements()
    checkpoint_plan = resolve_training_checkpoint_plan(
        training_args,
        runtime_decision,
        resolve_robot_embedding=training_requirements.robot_embedding,
    )
    family.prepare_checkpoint_arguments(
        training_args,
        checkpoint_plan.config_source_path,
        variant_explicit=bool(vla_variant_explicit),
    )
    runtime_settings = family.prepare_runtime_settings(training_args)
    data_assembly = task.prepare_training_data(
        training_args,
        data_config=data_config,
        checkpoint_config_path=checkpoint_plan.config_source_path,
        model_runtime_settings=runtime_settings,
    )
    task_execution_plan = task.resolve_execution_plan(
        profile=training_args.task_execution_profile,
        data_execution=data_assembly.data_module.execution,
        model=family.descriptor(training_args.model_variant),
    )
    task_model_inputs = task.model_training_inputs(data_assembly)
    robot_condition = None
    if training_requirements.robot_embedding and (
        checkpoint_plan.reset_robot_embedding or checkpoint_plan.source_robot is not None
    ):
        robot_condition = checkpoint_plan.robot_condition(task.required_robot_identities(data_assembly))
    model_build = family.build_training_model(
        training_args,
        runtime_settings=runtime_settings,
        pretrained_path=checkpoint_plan.pretrained_path,
        variant_explicit=bool(vla_variant_explicit),
        task_model_inputs=task_model_inputs,
        robot_condition=robot_condition,
    )
    model = model_build.model
    model._capability_registry = family.bind_capabilities(
        model,
        variant=training_args.model_variant,
    )
    family.finalize_training_model(
        model,
        training_args,
        runtime_settings=runtime_settings,
        task_model_inputs=task_model_inputs,
        finalization_metadata=model_build.finalization_metadata,
    )
    assembly_metadata = getattr(model, "_training_finalization_metadata", None)
    if assembly_metadata is not None and bool(
        getattr(training_args, "should_save", False)
    ):
        try:
            from humaniom.training.checkpointing.artifacts.architecture import (
                write_model_training_assembly_artifact,
            )

            write_model_training_assembly_artifact(
                training_args.output_dir,
                family=str(training_args.model_family),
                payload=assembly_metadata,
            )
        except Exception as exc:
            _emit_startup_message(
                "[model-assembly-artifacts][warn] could not write artifact: "
                f"{exc}"
            )
    run_training_lifecycle(
        training_args,
        model=model,
        data_module=data_assembly.data_module,
        train_data_collator=data_assembly.train_data_collator,
        task_execution_plan=task_execution_plan,
    )
