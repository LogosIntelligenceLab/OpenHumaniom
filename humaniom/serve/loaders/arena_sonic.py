"""Load a single-identity HumanoidArena SONIC policy."""

import json
from pathlib import Path

from humaniom.contracts.robot_identity import supports_robot
from humaniom.contracts.video_action import validate_benchmark_generator, validate_benchmark_statistics
from humaniom.serve.loaders.unified_runtime import load_unified_runtime

CAMERA = "observation.images.front"
ROBOT = "unitree_g1_dex3"
LAYOUT = "arena_refpose_40"


def load_policy(checkpoint: Path, device: str, *, steps: int = 5, seed: int | None = None):
    model = json.loads((checkpoint / "config.json").read_text())
    if not supports_robot(model, ROBOT):
        raise ValueError("HumanoidArena requires a Unitree G1 Dex3 policy")
    config = model["generator_config"]
    validate_benchmark_generator(config, layout=LAYOUT, action_dim=40, state_dim=64, horizon=20,
                                 action_fps=50, video_fps=10, video_frames=16)
    if (config["video_height"], config["video_width"]) != (192, 256):
        raise ValueError("HumanoidArena requires a 192 × 256 video canvas")
    stats = {}
    for key, width in (("action", 40), ("state", 64)):
        path = checkpoint / "artifacts" / "norm" / f"{key}_norm.json"
        raw = json.loads(path.read_text())
        values = raw.get(key, raw)
        validate_benchmark_statistics(values, width, key)
        stats[key] = {"mean": values["mean"], "std": values["std"]}

    contract = {
        "artifacts": {f"{k}_norm": f"artifacts/norm/{k}_norm.json" for k in stats},
        "image": {"order": [CAMERA], "mapping": {CAMERA: 0}, "resize_backend": "ffmpeg"},
        "reasoner": {"image_keys": [CAMERA]}, "text": {"enabled": False},
        "video": {"height": 192, "width": 256, "history_frames": 0, "future_frames": 16},
        "action": {"dim": 40, "output_dim": 40, "steps": 20, "layout": LAYOUT,
                   "output_layout": LAYOUT, "active_indices": list(range(40))},
        "state": {"dim": 64, "enabled": True, "required": True, "horizon": 1},
        "identity": {"robot_name": ROBOT},
    }
    return load_unified_runtime(checkpoint, contract, stats, device=device, steps=steps,
                                seed=seed, profile="HumanoidArena")


def load_registered_policy(config):
    root = config.package.root
    if config.adapter_key != LAYOUT:
        raise ValueError(f"Expected the {LAYOUT} adapter")
    expected = root / "artifacts/norm/action_norm.json"
    if Path(config.settings["artifacts"]["norm"]["resolved_path"]).resolve() != expected.resolve():
        raise ValueError("Expected the checkpoint's action statistics")
    steps = int(config.settings.get("performance", {}).get("video_denoise_steps", 5))
    if steps <= 0:
        raise ValueError("Denoising steps must be positive")
    policy = load_policy(root, config.device, steps=steps, seed=config.seed)
    return policy, {"profile": config.loader_key, "denoising_steps": steps, "seed": config.seed}
