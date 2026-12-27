"""ACone humaniom TCP14. Keep raw30 and committed joint rows at the robot boundary."""
import json
from pathlib import Path

import numpy as np
import torch

from humaniom.contracts.humaniom_robot_state import normalization
from humaniom.contracts.robot_identity import supports_robot
from humaniom.models.families.unified.components.humaniom_observation import (
    ACONE_ROBOT as ROBOT, prepare_acone,
)
from humaniom.serve.loaders import acone_joint58 as tcp
from humaniom.serve.unified_joint_graph import single_patch_projection
from humaniom.serve.loaders.unified_native_joints import NativeJointPolicy
from humaniom.serve.robot_checkpoint import require_rtc_training, validate_receipt
from humaniom.serve.unified_acceleration import UnifiedInferenceAcceleration


def validate(checkpoint):
    def read(file):
        return json.loads((Path(checkpoint) / file).read_text())

    cfg, plan, receipt = read("config.json"), read("plan.json"), read("verified.json")
    require_rtc_training(plan, cfg)
    validate_receipt(plan, receipt)
    gen = cfg["generator_config"]
    if not (
        plan["task"] == "ACone" and plan["rtc"] == [6, 12] and plan["rtc_probability"] == .6
        and type(plan["epochs"]) is int and plan["epochs"] > 0
        and type(plan["steps"]) is int and type(receipt["step"]) is int
        and plan["steps"] == receipt["step"] > 0
        and plan["expert_channels"] == [14, 0] and plan["noise_beta"] == [7, 1]
        and cfg["dataset_mlp_vocab"] == gen["dataset_mlp_vocab"] == ["ACone"]
        and cfg["dataset_specific_mlp_enabled"] and gen["dataset_specific_mlp_enabled"]
        and supports_robot(cfg, ROBOT)
        and gen["motion_action_layout"] == "acone_tcp14" and gen["disable_motion_expert"] is True
        and gen["vla_model_variant"] == "motion_parallel" and gen["rope_mode"] == "shared_axes_v1"
        and gen["state_conditioning_mode"] == "action_prefix" and gen["state_input_enabled"]
        and gen["action_dim"] == gen["state_dim"] == 14 and gen["future_action_steps"] == 48
        and (gen["video_height"], gen["video_width"]) == (256, 320)
    ):
        raise ValueError("Unexpected ACone humaniom TCP14 contract")
    return normalization(plan["layout"], read("fullnorm.json")["ACone"])


class TCP14Policy(NativeJointPolicy):
    view_ids = (0, 64, 65)

    def __init__(self, model, processor, acceleration, checkpoint, device, spec):
        self.model, self.processor, self.acceleration = model, processor, acceleration
        self.device = torch.device(device)
        self.action_dim, self.action_width = 30, 14
        self.use_state = True
        self.seed, self.prompt = spec["seed"], spec["task_prompt"]
        self.ik = tcp.AConeKinematics(Path(spec["acone_tcp_urdf"]).expanduser())
        self.mean, self.std = validate(checkpoint)
        self.rtc_support = dict(trained=True, sampler="training_flow", action_horizon=48,
                                min_prefix_steps=6, max_prefix_steps=12)

    def prepare(self, obs):
        return prepare_acone(obs, self.prompt, self.processor, self.mean, self.std)

    def encode_prefix(self, prefix, state):
        physical = self.ik.encode_prefix(prefix, state)[:, tcp.INDICES]
        values = (physical - self.mean[1]) / self.std[1]
        if not np.isfinite(values).all():
            raise ValueError("Invalid committed TCP14 prefix")
        return torch.from_numpy(values[None]).to(self.device)

    def decode(self, values, state, prefix):
        packed = np.zeros((len(values), 58), np.float32)
        packed[:, tcp.INDICES] = values * self.std[1] + self.mean[1]
        return self.ik.decode(packed, state, prefix)


def load(checkpoint, device, spec):
    from humaniom.models.families.unified.modeling_unified import UnifiedQwen35LTXMoEModel
    from humaniom.models.families.unified.processing_unified import load_unified_processor

    validate(checkpoint)
    if (spec["native_robot"] != ROBOT or spec["dataset_mlp_name"] != "ACone"
            or spec["horizon"] != 48 or spec["denoise_steps"] != 2):
        raise ValueError("Select the humaniom ACone deployment profile")
    torch.set_num_threads(spec["cpu_threads"])
    torch.set_float32_matmul_precision("high")
    processor = load_unified_processor(str(checkpoint), local_files_only=True)
    model, info = UnifiedQwen35LTXMoEModel.from_pretrained(
        str(checkpoint), local_files_only=True, dtype=torch.bfloat16,
        device_map=str(device), output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(str(info)[:500])
    if tuple(model.generator.manipulation_indices) != tuple(range(14)) or model.generator.motion_indices:
        raise ValueError("Incompatible motion partitions")
    model.eval().requires_grad_(False)
    model.prepare_for_inference()
    projection = model.reasoner.model.visual.patch_embed.proj
    projection.forward = single_patch_projection(projection)
    acceleration = UnifiedInferenceAcceleration(
        model, str(device), compile_modules=True, current_frame_vae=True, channels_last_vae=True,
        overlap_vision_encoding=True, full_sampler_graph=True, vae_flex=True, solver_steps=2)
    return TCP14Policy(model, processor, acceleration, checkpoint, device, spec)
