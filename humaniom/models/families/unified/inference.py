"""Offline observation-to-action API for humaniom checkpoints."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from humaniom.contracts.humaniom_robot_state import (
    ACTION_FPS, ACTION_STEPS, ROBOT_INPUTS, VIDEO_FRAMES, VIEW_IDS, validate_rgb_images, validate_robot_clock,
)
from humaniom.models.capabilities.video_action import validate_observation_fields
from humaniom.models.families.unified.components.humaniom_observation import prepare_acone, prepare_sharpa


class ActionPrediction(NamedTuple):
    actions: torch.Tensor
    layout: str
    action_fps: int


PROFILES = {
    "acone_tcp14": (ROBOT_INPUTS["acone_tcp14"], prepare_acone),
    "sharpa_tcp56": (ROBOT_INPUTS["sharpa_tcp56"], prepare_sharpa),
}


def inference_root(source, config, options):
    """Resolve only the policy assets from the same revision as the weights."""
    subfolder = options.get("subfolder") or ""
    if Path(source).is_dir():
        return Path(source) / subfolder
    from huggingface_hub import snapshot_download

    revision = getattr(config, "_commit_hash", None) or options.get("revision")
    if not revision:
        raise ValueError("A fixed policy revision is required for Hub inference")
    assets = ("humaniom_inference.json", "example.npz", "unified_processor.json",
              "processor_config.json", "reasoner_processor/*")
    root = snapshot_download(
        repo_id=str(source), revision=revision, token=options.get("token"),
        local_files_only=bool(options.get("local_files_only")), cache_dir=options.get("cache_dir"),
        allow_patterns=[str(Path(subfolder) / name) for name in assets],
    )
    return Path(root) / subfolder


def _policy(model):
    layout = getattr(model.config, "humaniom_inference_profile", None)
    if layout not in PROFILES or not hasattr(model, "_inference_root"):
        raise ValueError("Load a supported dual-arm policy checkpoint with from_pretrained")
    profile, prepare = PROFILES[layout]
    width = len(profile.slots)
    gen = model.config.generator_config
    validate_robot_clock(gen)
    if (gen["motion_action_layout"], gen["action_dim"], gen["state_dim"]) != (layout, width, width):
        raise ValueError("Policy profile and checkpoint dimensions disagree")
    return layout, width, profile.cameras, prepare


def example_observation(model):
    _, _, cameras, _ = _policy(model)
    with np.load(model._inference_root / "example.npz", allow_pickle=False) as data:
        return read_observation(data, cameras)


def read_observation(data, cameras):
    validate_observation_fields(data, {*cameras, "state", "prompt"})
    return dict(images={k: data[k] for k in cameras}, state=data["state"], prompt=data["prompt"].item())


def validate_observation(obs, cameras, prompts):
    if not isinstance(obs, dict) or not isinstance(obs.get("prompt"), str) or obs["prompt"] not in prompts:
        raise ValueError("Expected an exact task prompt string from 'prompts' in humaniom_inference.json")
    validate_observation_fields(obs, {"images", "state", "prompt"})
    if "state" not in obs:
        raise ValueError("Missing raw state vector")
    validate_rgb_images(obs.get("images"), cameras)


@torch.inference_mode()
def predict(model, observation):
    """Predict one physical action chunk without any controller-side processing."""
    layout, width, cameras, prepare = _policy(model)
    if model.training:
        raise ValueError("Call eval() before inference")
    if not hasattr(model, "_humaniom_processor"):
        from humaniom.models.families.unified.processing_unified import load_unified_processor

        meta = json.loads((model._inference_root / "humaniom_inference.json").read_text())
        mean, std = (np.asarray(meta[key], dtype=np.float32) for key in ("mean", "std"))
        if (meta["layout"] != layout or not isinstance(meta["prompts"], list)
                or mean.shape != (2, width) or std.shape != mean.shape
                or not np.isfinite([mean, std]).all() or (std <= 0).any()):
            raise ValueError("Invalid humaniom policy metadata or normalization")
        processor = load_unified_processor(model._inference_root, local_files_only=True)
        model._humaniom_processor = (processor, mean, std, meta["prompts"])
    processor, mean, std, prompts = model._humaniom_processor
    validate_observation(observation, cameras, prompts)
    _, video, inputs = prepare(observation, observation["prompt"], processor, mean, std)
    device = model.device
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
    generated = model.generate_actions(
        video_values=video.to(device).repeat_interleave(VIDEO_FRAMES, dim=2),
        video_view_indices=torch.tensor([VIEW_IDS], device=device).repeat_interleave(VIDEO_FRAMES, dim=1),
        num_inference_steps=2, generator=torch.Generator(device=device).manual_seed(42),
        return_predicted_video=False, **inputs,
    )
    values = generated.action_values
    if values.shape != (1, ACTION_STEPS, width):
        raise ValueError("Unexpected humaniom action shape")
    actions = values[0].float().cpu() * torch.from_numpy(std[1]) + torch.from_numpy(mean[1])
    if not torch.isfinite(actions).all():
        raise ValueError("Non-finite humaniom actions")
    return ActionPrediction(actions, layout, ACTION_FPS)
