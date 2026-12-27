"""humaniom model initialization and processor-owned camera collation."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.utils import convert_conv3d_weight_memory_format

from humaniom.contracts.robot_identity import HUMANIOM_ROBOTS
from humaniom.models.checkpointing.weights import checkpoint_weight_files
from humaniom.models.families.unified.checkpointing.full_warm_start import initialize_motion_policy
from humaniom.models.families.unified.configuration_unified import UnifiedConfig
from humaniom.models.families.unified.processing_unified import (
    HumaniomProcessor,
    _batch_reasoner_inputs,
)


@dataclass(frozen=True)
class BaseProjection:
    """Initialize a new policy from the base checkpoint."""

    checkpoint: Path

    def finalize(self, model, inputs, args):
        from .assembly import configure_reasoner

        processor = inputs["processor"]
        if model.config.action_token_id != processor.action_token_id:
            raise ValueError("Unified checkpoint and processor disagree on <exec_action> token id")
        model.reasoner.set_attn_implementation(args.unified_attention_backend)
        optimizations = configure_reasoner(
            model.reasoner, backend=args.unified_reasoner_gated_delta_backend,
            package_root=args.unified_reasoner_gated_delta_package_root,
            graph=args.unified_reasoner_gated_delta_cuda_graph, single_patch=True, accumulation="float32",
        )
        convert_conv3d_weight_memory_format(model.vae.encoder, torch.channels_last_3d)
        model.generator._gradient_checkpointing_skip_last_layers = 0
        model.config.generator_config = model.generator.config.to_dict()
        model._unified_processor_bundle = processor
        model._training_finalization_metadata = {
            "schema": "humaniom.unified.training_assembly.v1",
            "initialization": dict(model._initialization_report, reasoner_attention_backend=args.unified_attention_backend),
            "runtime_optimizations": optimizations,
        }


def build(checkpoint, recipe, cpu):
    task = recipe["task"]
    identity = HUMANIOM_ROBOTS[task]
    torch.manual_seed(42)
    checkpoint_weight_files(Path(checkpoint))
    config = UnifiedConfig.from_pretrained(checkpoint, local_files_only=True)
    policy = dict(
        dataset_specific_mlp_enabled=True, dataset_mlp_vocab=[task],
        motion_action_layout=recipe["layout"], disable_motion_expert=recipe["disable_motion_expert"],
        action_dim=recipe["action"], state_dim=recipe["state"],
        video_height=recipe["height"], video_width=recipe["width"],
        compile_vae_encode=False, transformer_gradient_checkpointing=True,
    )
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model, report = initialize_motion_policy(
            config, checkpoint, overrides=policy, identity=identity, dtype=None,
            spatial=recipe["spatial_enabled"], reuse_shared=True, check_only=cpu,
        )
    finally:
        torch.set_default_dtype(old)
    if cpu:
        processor = HumaniomProcessor.from_pretrained(checkpoint, local_files_only=True)
        if processor.action_token_id != model.config.action_token_id:
            raise ValueError("Unified checkpoint and processor disagree on <exec_action> token id")
    model._initialization_report = report
    g = model.generator
    channels = [len(g.manipulation_indices), len(g.motion_indices)]
    if (len(g.action_blocks) != 28 or channels != recipe["expert_channels"]
            or sorted([*g.manipulation_indices, *g.motion_indices]) != list(range(recipe["action"]))):
        raise ValueError("Action experts differ from the robot training recipe")
    model.reasoner.requires_grad_(False)
    model.vae.requires_grad_(False)
    model._keep_vae_in_eval = True
    g.video_model.transformer.gradient_checkpointing = True
    summary = {key: report[key] for key in ("validated_tensors", "loaded_tensors") if key in report}
    print("MODEL", task, report["mode"], identity, summary, "experts", channels, flush=True)
    return model


class Collate:
    def __init__(self, checkpoint):
        self.proc = HumaniomProcessor.from_pretrained(checkpoint, local_files_only=True)

    def __call__(self, rows):
        items = [
            self.proc.prepare_policy_inputs(
                instruction=r["task"],
                images=r.pop("raw"),
                image_config={"height": 256, "width": 256, "resize_mode": "stretch"},
            )
            for r in rows
        ]
        out = _batch_reasoner_inputs(items, pad_token_id=self.proc.pad_token_id)
        for k in rows[0]:
            vals = [r[k] for r in rows]
            out[k] = torch.stack(vals) if torch.is_tensor(vals[0]) else vals
        return out
