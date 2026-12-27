"""File identities shared by data preparation, model loading and deployment."""

import hashlib
import math
from pathlib import Path


MODEL_CODE_MANIFEST = "model_manifest.json"
MODEL_CODE_SCHEMA = "humaniom.portable_checkpoint_code.v1"
MODEL_CODE_STATUS = "model_status.json"
NORM_MANIFEST_SCHEMA = "humaniom.norm_manifest.v1"
TEXT_EMBEDDINGS_MANIFEST_SCHEMA = "humaniom.text_embeddings_manifest.v1"
RTC_TRAINING_SCHEMA = "humaniom.rtc_training.v1"
SERVING_MANIFEST_SCHEMA = "humaniom.serving_manifest.v2"


def training_contract(recipe, inputs, root):
    # Equivalent eight-card profiles share the sampler and global batch.
    # The expert split already fixes whether the motion branch is active.
    derived = ("gpu", "gpu_memory_gib", "workers", "micro", "ga", "disable_motion_expert")
    semantic = {k: v for k, v in recipe.items() if k not in derived}
    return dict(recipe=semantic, inputs=inputs, root=str(root))


def rtc_training_contract(
    *,
    prefix_probability: float,
    min_prefix_steps: int,
    max_prefix_steps: int,
    prefix_training_batches: int,
    optimizer_steps: int,
    clean_model_timestep: float,
    uses_absolute_timesteps: bool,
) -> dict:
    """Describe observed training evidence, keeping untrained saves explicit."""

    return {
        "schema": RTC_TRAINING_SCHEMA,
        "rtc_trained": int(prefix_training_batches) > 0 and int(optimizer_steps) > 0,
        "training_flow": "clean_action_prefix_suffix_flow_v1",
        "prefix_probability": float(prefix_probability),
        "min_prefix_steps": int(min_prefix_steps),
        "max_prefix_steps": int(max_prefix_steps),
        "synchronous_probability": 1.0 - float(prefix_probability),
        "clean_time": {
            "physical_sigma": 0.0,
            "model_timestep": float(clean_model_timestep),
            "representation": "physical_timestep" if uses_absolute_timesteps else "descending_schedule_index",
        },
        "loss": "valid_action_suffix_only",
        "evidence": {
            "prefix_training_batches": int(prefix_training_batches),
            "optimizer_steps": int(optimizer_steps),
        },
    }


def rtc_prefix_batches(proof, *, probability, minimum, maximum, step, require_trained):
    """Validate the full training record before restoring or serving an RTC policy."""
    error = "Expected an RTC-trained checkpoint with matching prefix settings and optimizer step"
    if (not isinstance(proof, dict) or not isinstance(proof.get("evidence"), dict)
            or not isinstance(proof.get("clean_time"), dict)):
        raise ValueError(error)
    batches = proof["evidence"].get("prefix_training_batches")
    time = proof["clean_time"]
    absolute = time.get("representation") == "physical_timestep"
    timestep = time.get("model_timestep")
    if (type(step) is not int or step < 0 or type(batches) is not int or batches < 0
            or type(proof["evidence"].get("optimizer_steps")) is not int
            or type(proof.get("rtc_trained")) is not bool
            or type(minimum) is not int or type(maximum) is not int or not 0 < minimum <= maximum
            or type(probability) not in (float, int) or not 0 < probability <= 1
            or type(proof.get("min_prefix_steps")) is not int or type(proof.get("max_prefix_steps")) is not int
            or type(time.get("physical_sigma")) not in (int, float)
            or type(proof.get("prefix_probability")) not in (int, float)
            or type(proof.get("synchronous_probability")) not in (int, float)
            or type(timestep) not in (float, int) or not math.isfinite(timestep)
            or (timestep != 0 if absolute else timestep < 1)):
        raise ValueError(error)
    expected = rtc_training_contract(
        prefix_probability=probability, min_prefix_steps=minimum, max_prefix_steps=maximum,
        prefix_training_batches=batches, optimizer_steps=step, clean_model_timestep=timestep,
        uses_absolute_timesteps=absolute,
    )
    if proof != expected or (require_trained and not expected["rtc_trained"]):
        raise ValueError(error)
    return batches


def artifact_digest(path: str | Path) -> str:
    """Return the manifest's SHA-256 hex value without buffering the whole file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def robot_checkpoint_files(root: Path, task: str, *, published: bool) -> list[str]:
    """Validate the local inference files shared by robot publication and loading."""
    required = {"model.safetensors", "config.json", "plan.json", "unified_processor.json",
                "reasoner_processor/tokenizer.json", "reasoner_processor/tokenizer_config.json",
                "reasoner_processor/processor_config.json"}
    if published:
        required.add("verified.json")
    if (root / "processor_config.json").exists():
        required.add("processor_config.json")
    if task == "G1":
        required.update(("norms/action48_train_only.json", "norms/state44_train_only.json"))
    else:
        required.update(("fullnorm.json", "humaniom_inference.json"))
    processor = root / "reasoner_processor"
    required.update(p.relative_to(root).as_posix() for p in processor.rglob("*") if p.is_file())
    names = sorted(required)
    for name in names:
        path = root / name
        if not path.is_file() or path.resolve(strict=True) != path or not path.stat().st_size:
            raise ValueError(f"Missing or invalid Trainer file: {name}")
    return names
