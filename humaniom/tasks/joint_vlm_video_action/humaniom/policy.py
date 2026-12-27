"""Robot metadata and inference assets for Trainer checkpoints."""

import json

import numpy as np

from humaniom.contracts.artifacts import MODEL_CODE_STATUS, robot_checkpoint_files
from humaniom.models.registry import get_model_provider


PROFILES, validate_observation, load_unified_processor = (
    get_model_provider("unified").humaniom_policy_io()
)


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()
                if k not in ("auto_map", "_name_or_path", "name_or_path", "_commit_hash",
                             "reasoner_source_fingerprint")}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, str) and (value.startswith(("/", "../")) or "work_dirs/" in value):
        raise ValueError("Nonportable asset path in policy metadata")
    return value


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _write_inputs(root, layout, mean, std, prompts):
    profile, prepare = PROFILES[layout]
    cameras = profile.cameras
    # A shape example must never expose a recorded state or camera frame.
    obs = dict(state=profile.example_state(), prompt=prompts[0],
               images={key: np.zeros((256, 320, 3), dtype=np.uint8) for key in cameras})
    validate_observation(obs, cameras, prompts)
    processor = load_unified_processor(root, local_files_only=True)
    prepare(obs, obs["prompt"], processor, mean, std)
    np.savez(root / "example.npz", state=obs["state"], prompt=obs["prompt"], **obs["images"])
    _write(root / "humaniom_inference.json", dict(layout=layout, prompts=prompts,
                                            mean=mean.tolist(), std=std.tolist()))


def _prompts(recipe, rows):
    profile, _ = PROFILES[recipe["layout"]]
    prompts = {}
    for row in rows:
        if row["robot"] != recipe["task"]:
            continue
        for _, _, instruction in row["segments"]:
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("Missing training instruction for the policy")
            prompt = profile.policy_prompt(instruction)
            prompts[prompt] = None
    if not prompts:
        raise ValueError("No training prompts for the policy")
    return list(prompts)


class RobotCheckpoint:
    """Attach the data contract to the Trainer's staged checkpoint without copying weights."""

    def __init__(self, recipe, contract, dataset, schema):
        self.recipe = recipe
        self.contract = contract
        self.dataset = dataset
        self.schema = schema

    def write(self, target, step):
        self.dataset.export_norms(target)
        _write(target / "plan.json", self.recipe)
        _write(target / "batch_schema.json", self.schema.to_dict())
        cfg = json.loads((target / "config.json").read_text())
        layout = self.recipe["layout"]
        gen = cfg["generator_config"]
        if (gen["motion_action_layout"] != layout
                or gen["disable_motion_expert"] is not self.recipe["disable_motion_expert"]):
            raise ValueError("Robot checkpoint layout differs from the training plan")
        cfg["checkpoint_local_processor"] = True
        if layout in PROFILES:
            from humaniom.contracts.humaniom_robot_state import normalization

            stats = json.loads((target / "fullnorm.json").read_text())[self.recipe["task"]]
            mean, std = normalization(layout, stats)
            cfg["humaniom_inference_profile"] = layout
            _write_inputs(target, layout, mean, std, _prompts(self.recipe, self.dataset.data.rows))
        _write(target / "config.json", _clean(cfg))

    def verify(self, target, step):
        status = json.loads((target / MODEL_CODE_STATUS).read_text())
        if status["status"] != "complete":
            raise ValueError(f"Incomplete Transformers checkpoint: {status['warnings']}")
        robot_checkpoint_files(target, self.recipe["task"], published=False)
        receipt = dict(step=step, contract=self.contract)
        _write(target / "verified.json", receipt)
