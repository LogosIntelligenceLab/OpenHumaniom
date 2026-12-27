"""Load native SIMPLE Unified checkpoints with their saved training contracts."""

from __future__ import annotations

import json
from pathlib import Path

from humaniom.contracts.robot_identity import supports_robot
from humaniom.contracts.video_action import validate_benchmark_generator, validate_benchmark_statistics
from humaniom.serve.config import ResolvedInferenceConfig
from humaniom.serve.loaders.unified_runtime import load_unified_runtime


def load_policy(config: ResolvedInferenceConfig) -> tuple[object, dict]:
    """Load the explicit native profile through the shared Policy registry."""
    if config.adapter_key != "simple_36":
        raise ValueError("The SIMPLE native profile requires the simple_36 adapter")
    root = config.package.root
    metadata, norms = _read_checkpoint(root)
    expected_norm = (root / metadata["processor"]["artifacts"]["action_norm"]).resolve()
    resolved_norm = config.settings["artifacts"]["norm"]["resolved_path"]
    if Path(resolved_norm).resolve() != expected_norm:
        raise ValueError("The SIMPLE native profile requires checkpoint-local normalization")
    steps = int(config.settings.get("performance", {}).get("video_denoise_steps", 5))
    if steps <= 0:
        raise ValueError("Denoising steps must be positive")
    policy = load_unified_runtime(root, metadata["processor"], norms, device=config.device,
                                  steps=steps, seed=config.seed, profile="SIMPLE")
    return policy, {**metadata, "denoising_steps": steps, "seed": config.seed}


def inspect_checkpoint(root: Path) -> dict:
    """Resolve the explicit SIMPLE training profile without loading weights."""
    metadata, _ = _read_checkpoint(root)
    return metadata


def read_mean_std(root: Path, artifacts: dict) -> dict:
    """Read the same SIMPLE statistics for standalone inspection and inference."""
    norms = {}
    for kind, size in (("action", 36), ("state", 32)):
        path = (root / artifacts[f"{kind}_norm"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Norm artifacts must be checkpoint-local")
        value = json.loads(path.read_text())
        stats = value.get(kind, value) if isinstance(value, dict) else value
        validate_benchmark_statistics(stats, size, f"SIMPLE {kind} norm")
        # Diagnostic quantiles must not select quantile decoding for a mean/std policy.
        norms[kind] = {"mean": stats["mean"], "std": stats["std"]}
    return norms


def _read_checkpoint(root: Path) -> tuple[dict, dict]:
    paths = {
        "model_config": root / "config.json",
        "training_config": root / "training_config.json",
        "norm_manifest": root / "artifacts/norm/manifest.json",
    }
    values = {key: json.loads(path.read_text()) for key, path in paths.items()}
    model, training, norm = (values[key] for key in paths)
    data = training["data"]
    generator = model["generator_config"]
    if model["model_type"] != "unified" or data["action"]["layout"] != "simple_36":
        raise ValueError("This loader only supports SIMPLE Unified checkpoints")
    expected = {"action_layout": "simple_36", "action_dim": 36,
                "future_action_steps": 80, "target_action_fps": 50}
    if norm["interface"] != expected or norm["missing"]:
        raise ValueError("Checkpoint norm manifest does not describe SIMPLE action36")
    validate_benchmark_generator(generator, layout="simple_36", action_dim=36, state_dim=32,
                                 horizon=80, action_fps=50, video_fps=10)
    if not supports_robot(model, "unitree_g1"):
        raise ValueError("Checkpoint requires state32 and a verified unitree_g1 embedding")
    if (data["action"]["future_steps"], data["action"]["target_fps"],
            data["state"]["max_dim"], data["state"]["horizon"]) != (80, 50, 32, 1):
        raise ValueError("Unsupported SIMPLE training action/state contract")
    if data["norm"]["method"] != "mean_std" or data["state"]["anchor"] != "current":
        raise ValueError("Expected mean/std normalization and current state")
    if training["model"]["unified"]["t5_text_conditioning_enabled"]:
        raise ValueError("The SIMPLE training profile requires Qwen-only text conditioning")
    video = data["video"]
    if (video["height"], video["width"], video["future_frames"], video["sparse_history_frames"]) != (224, 384, 16, 0):
        raise ValueError("Unsupported SIMPLE training video contract")
    if ((generator["video_height"], generator["video_width"]) != (video["height"], video["width"])
            or video.get("fps") != generator["video_fps"]):
        raise ValueError("SIMPLE checkpoint image or video clock differs from training")
    key = "observation.images.egocentric"
    artifacts = {f"{kind}_norm": norm["items"][kind]["artifact_path"] for kind in ("action", "state")}
    processor = {
        "image": {"order": [key], "mapping": {key: 0}, "resize_backend": "ffmpeg"},
        "reasoner": {"image_keys": [key]}, "text": {"enabled": False},
        "video": {"height": video["height"], "width": video["width"], "fps": video["fps"],
                  "history_frames": 0, "future_frames": 16},
        "action": {"dim": 36, "output_dim": 36, "steps": 80, "fps": generator["rope_action_fps"],
                   "layout": "simple_36", "output_layout": "simple_36",
                   "active_indices": list(range(36))},
        "state": {"dim": 32, "enabled": True, "required": True, "horizon": 1},
        "identity": {"robot_name": "unitree_g1"},
        "artifacts": artifacts,
    }
    metadata = {"processor": processor,
                "profile": "simple_unified_training_checkpoint_v1",
                "video_size_resolution": {"saved_model": [generator["video_height"], generator["video_width"]],
                                          "saved_training": [video["height"], video["width"]]}}
    return metadata, read_mean_std(root, artifacts)
