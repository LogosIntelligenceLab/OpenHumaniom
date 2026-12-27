"""Resolve the humaniom recipe before allocating GPUs or touching a training output."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from humaniom.config.structured import ConfigError, get_path, load_structured_config
from humaniom.contracts.artifacts import training_contract
from humaniom.contracts.robot_identity import HUMANIOM_ROBOTS
from humaniom.training.runtime.coordination import atomic_write_json
from humaniom.utils.env import get_project_env, require_project_env

REPO = Path(__file__).resolve().parents[4]

_READER_FILES = {
    "recorded": {"episodes", "trajectories", "norm", "rgb", "views"},
    "indexed": {"config", "projection"},
    "lerobot_v21": {"info", "episodes", "tasks"},
}

# Translate public training fields to the Trainer and data bundle settings.
_PLAN_FIELDS = {
    "task": "data.robot",
    "gpu": "runtime.gpu_profile",
    "height": "data.video.height",
    "width": "data.video.width",
    "action": "model.action_head.max_dim",
    "state": "model.state_input.max_dim",
    "layout": "model.vla.motion_action_layout",
    "expert_channels": "model.action_head.expert_channels",
    "batch": "batch.global",
    "micro": "batch.per_device_train",
    "workers": "training.num_workers",
    "epochs": "training.train_epochs",
    "steps": "training.max_steps",
    "save_steps": "training.save_steps",
    "save_total_limit": "training.save_total_limit",
    "rtc_enabled": "training.rtc.enabled",
    "rtc": "training.rtc_prefix_steps",
    "rtc_probability": "training.rtc_prefix_probability",
    "noise_beta": "training.video_noise_beta",
    "spatial_enabled": "training.spatial_forcing.enabled",
    "min_lr_rate": "optimizer.min_lr_rate",
    "spatial_weight": "training.spatial_forcing.weight",
    "teacher_checkpoint": "training.spatial_forcing.teacher.checkpoint",
    "learning_rate": "optimizer.learning_rate",
    "bridge_lr": "optimizer.parameter_groups.bridge_learning_rate",
    "warmup": "optimizer.warmup_steps",
}
_PATHS = ("experiment.output_dir", "data.root", "data.manifest", "model.initialization.path", "deepspeed.config")

# New bases only describe the model. The recipe owns the Trainer settings.
_TRAINER_FIELDS = {
    "task_name": "task.name",
    "multiview_layout": "data.video.multiview_layout",
    "add_joint_in_action": "data.action.add_joint",
    "norm_by_robot": "data.norm.by_robot",
    "ignore_missing_norm": "data.norm.ignore_missing",
    "use_precomputed_text_embeddings": "data.text_embeddings.use_precomputed",
    "require_text_embeddings": "data.text_embeddings.required",
    "unified_attention_backend": "model.unified.attention_backend",
    "unified_reasoner_gated_delta_backend": "model.unified.reasoner_gated_delta_backend",
    "ddp_timeout": "training.ddp_timeout",
    "profile_steps": "training.profile_steps",
    **{k: f"diffusion.{k}" for k in (
        "action_hybrid_uniform_ratio", "action_lognormal_mean", "train_cfg_text_dropout_prob",
    )},
    **{f"dataloader_{k}": f"dataloader.{k}" for k in (
        "persistent_workers", "fetch_timeout", "rebuild_warmup_timeout", "hard_worker_shutdown",
        "max_consecutive_rebuild_failures", "rank_ready_guard", "rank_ready_guard_max_fetch_retries",
        "rank_ready_guard_max_global_skips", "retain_workers_on_collate_shape_error",
        "worker_memory_guard", "worker_memory_effective_guard",
    )},
}


def _leaves(mapping, prefix=""):
    for key, value in mapping.items():
        path = prefix + key
        if isinstance(value, dict) and value and path != "runtime.gpu_memory_gib":
            yield from _leaves(value, path + ".")
        else:
            yield path


def _project(config):
    recipe = {key: get_path(config, path) for key, path in _PLAN_FIELDS.items()}
    recipe["gpu"] = str(recipe["gpu"])
    return recipe


def validate_recipe(config):
    """Reject unused fields and inconsistent settings before touching run assets."""
    fixed = {
        "version": 1,
        "kind": "training",
        "task.name": "joint_vlm_video_action",
        "task.execution.profile": "stateless_reasoner",
        "data.format": "prepared_robot",
        "training.checkpoint_publication": "atomic",
        "training.save_strategy": "steps",
        "recipe.phase": "finetune",
        "model.family": "unified",
        "training.spatial_forcing.teacher.kind": "omnivggt",
    }
    expected = {*fixed, *_PATHS, *_PLAN_FIELDS.values(), *_TRAINER_FIELDS.values(), "runtime.gpu_memory_gib"}
    actual = set(_leaves(config))
    if actual != expected:
        raise ConfigError(f"Invalid prepared bundle fields: missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}")
    for key, value in fixed.items():
        if get_path(config, key) != value:
            raise ConfigError(f"Expected {key}={value}")
    for key in (*_PATHS, _PLAN_FIELDS["teacher_checkpoint"]):
        value = get_path(config, key)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"Expected a path for {key}")
    r = _project(config)
    profiles = config["runtime"]["gpu_memory_gib"]
    if (
        not isinstance(profiles, dict) or r["gpu"] not in profiles
        or any(not isinstance(k, str) or not k.strip() or type(v) is not int or v < 1 for k, v in profiles.items())
    ):
        raise ConfigError("Expected a validated GPU profile and memory threshold")
    if not isinstance(r["task"], str) or r["task"] not in HUMANIOM_ROBOTS:
        raise ConfigError("Unknown training robot")
    for key in ("batch", "micro", "workers", "steps", "save_steps", "save_total_limit", "epochs", "height", "width", "action", "state", "warmup"):
        if type(r[key]) is not int or r[key] < (0 if key == "warmup" else 1):
            raise ConfigError(f"Invalid {_PLAN_FIELDS[key]}")
    if r["batch"] % (8 * r["micro"]):
        raise ConfigError("batch.global must be divisible by 8 * batch.per_device_train")
    for key in ("learning_rate", "bridge_lr", "rtc_probability", "spatial_weight", "min_lr_rate"):
        if type(r[key]) not in (int, float) or not math.isfinite(r[key]) or r[key] < 0:
            raise ConfigError(f"Invalid {_PLAN_FIELDS[key]}")
    if r["min_lr_rate"] > 1:
        raise ConfigError("optimizer.min_lr_rate must be between zero and one")
    if r["spatial_enabled"] is not (r["spatial_weight"] > 0):
        raise ConfigError("Spatial forcing must be enabled exactly when its weight is positive")
    for key in ("rtc", "noise_beta", "expert_channels"):
        pair = r[key]
        if not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int or n < 0 for n in pair):
            raise ConfigError(f"Invalid {_PLAN_FIELDS[key]}")
    if type(r["rtc_enabled"]) is not bool:
        raise ConfigError("training.rtc.enabled must be a boolean")
    if not (0 <= r["rtc"][0] <= r["rtc"][1] < 48 and r["rtc_probability"] <= 1):
        raise ConfigError("Invalid RTC prefix settings")
    if r["rtc_enabled"] and (not r["rtc"][0] or not r["rtc_probability"]):
        raise ConfigError("Enabled RTC requires positive prefix lengths and probability")
    if not all(r["noise_beta"]) or r["warmup"] > r["steps"]:
        raise ConfigError("Invalid video noise or warmup schedule")
    _validated_manifest(config, r)


def load_data_manifest(path, task):
    """Resolve one humaniom bundle once, before staging or starting training ranks."""
    data = load_structured_config(REPO / path, [])
    reader = data.get("reader")
    roles = _READER_FILES.get(reader) if isinstance(reader, str) else None
    keys = {"task", "reader", "shape", "root", "files"}
    if reader == "lerobot_v21":
        keys.update(("layout", "state_key", "action_key"))
        keys.update(("camera_hw", "sources", "source_scale") if task == "G1" else ("video_keys",))
        if "files" in data:
            raise ValueError("LeRobot metadata paths are fixed by the v2.1 format")
        data["files"] = dict(info="meta/info.json", episodes="meta/episodes.jsonl", tasks="meta/tasks.jsonl")
    if reader == "indexed":
        keys.add("sampling")
        sampling = data.get("sampling")
        if (not isinstance(sampling, dict)
                or set(sampling) != {"batch", "steps_per_epoch", "train_samples", "eval_samples", "buckets"}
                or any(type(n) is not int or n < 1 for n in sampling.values())):
            raise ValueError(f"Invalid sampler contract in manifest: {path}")
    shape = data.get("shape")
    root = data.get("root")
    files = data.get("files")
    if (
        not roles or set(data) != keys or data["task"] != task
        or not isinstance(shape, dict) or set(shape) != {"height", "width", "state", "action"}
        or any(type(n) is not int or n < 1 for n in shape.values())
        or not isinstance(root, str) or not root.strip() or Path(root).is_absolute()
        or not isinstance(files, dict) or set(files) != roles
        or not all(isinstance(name, str) for name in files.values())
    ):
        raise ValueError(f"Invalid humaniom data manifest for {task}: {path}")
    paths = [Path(name) for name in files.values()]
    if len(set(paths)) != len(roles) or any(not p.name or p.is_absolute() or ".." in p.parts for p in paths):
        raise ValueError(f"Expected distinct bundle-relative files in {path}")
    if reader == "lerobot_v21":
        from humaniom.data.sources.lerobot.robot_v21 import adapter

        adapter(task).validate_mapping(data)
    elif reader == "indexed" and task == "G1":
        from humaniom.contracts.unitree_g1_camera import flash_geometry

        data["image_geometry"] = flash_geometry()
        if [shape["height"], shape["width"]] != data["image_geometry"]["canvas_hw"]:
            raise ValueError("Indexed G1 shape differs from the Household25 camera profile")
    return dict(data, manifest=str(path))


def _validated_manifest(config, recipe):
    try:
        data = load_data_manifest(config["data"]["manifest"], recipe["task"])
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot resolve data manifest: {exc}") from exc
    if data["reader"] == "lerobot_v21" and recipe["layout"] != data["layout"]:
        raise ConfigError("LeRobot layout must match the policy layout")
    if recipe["spatial_enabled"] and data["reader"] != "indexed" and "image_geometry" not in data:
        raise ConfigError("Spatial forcing is unsupported for recorded bundles")
    if any(recipe[k] != value for k, value in data["shape"].items()):
        raise ConfigError(f"Training recipe does not match bundle dimensions: {data['shape']}")
    if "sampling" in data:
        sampling = data["sampling"]
        if recipe["batch"] != sampling["batch"] or recipe["steps"] != sampling["steps_per_epoch"] * recipe["epochs"]:
            raise ConfigError("Batch size or update count differs from the bundle sampler")
    return data


def resolve(config):
    """Resolve the selected bundle and optimizer config once, before starting workers."""
    recipe = _project(config)
    if not recipe["rtc_enabled"]:
        recipe.update(rtc=[0, 0], rtc_probability=0.0)
    recipe.update(profile=config["task"]["execution"]["profile"],
                  disable_motion_expert=recipe["expert_channels"][1] == 0,
                  checkpoint_publication=config["training"]["checkpoint_publication"],
                  save_strategy=config["training"]["save_strategy"])
    recipe["ga"] = recipe["batch"] // (8 * recipe["micro"])
    recipe["deepspeed"] = json.loads((REPO / config["deepspeed"]["config"]).read_text())
    data = _validated_manifest(config, recipe)
    recipe["gpu_memory_gib"] = config["runtime"]["gpu_memory_gib"][recipe["gpu"]]
    recipe["data"] = data
    # Only manifest files are relative to data.root. Pin the independent base in the training contract.
    checkpoint = Path(config["model"]["initialization"]["path"]).resolve()
    inputs = [str(checkpoint / "config.json")]
    recipe["trainer"] = {key: get_path(config, path) for key, path in _TRAINER_FIELDS.items()}
    recipe["teacher_kind"] = config["training"]["spatial_forcing"]["teacher"]["kind"]
    for folder in data.get("sources", [""]):
        inputs.extend(str(Path(data["root"]) / folder / name) for name in data["files"].values())
    if len(set(inputs)) != len(inputs):
        raise ConfigError("Duplicate humaniom input")
    return recipe, inputs


def snapshot_inputs(root, inputs, data):
    """Bind a run to its actual inputs without pinning one release in the recipe."""
    if "trajectories" in data["files"]:
        import numpy as np

        path = root / data["root"] / data["files"]["trajectories"]
        try:
            packed = np.load(path, mmap_mode="r", allow_pickle=False)
        except (ValueError, EOFError) as exc:
            raise ValueError(f"Invalid humaniom trajectories: {path}") from exc
        if packed.ndim != 3 or packed.shape[1:] != (2, 58) or not len(packed):
            raise ValueError(f"Invalid humaniom trajectory shape: {path}")
    for name in inputs:
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    sizes = {name: (root / name).stat().st_size for name in inputs}
    if data["reader"] == "lerobot_v21":
        from humaniom.data.sources.lerobot.robot_v21 import adapter

        sizes["lerobot_inventory"] = adapter(data["task"]).snapshot(root / data["root"], data)
    return sizes


@contextmanager
def local_environment(config):
    """Own the output lock, staging cache for one job."""
    recipe, inputs = resolve(config)
    root = Path(config["data"]["root"]).resolve(strict=True)
    data = recipe["data"]
    base = (root / data["root"]).resolve(strict=True)
    checkpoint = Path(config["model"]["initialization"]["path"]).resolve(strict=True)
    out = Path(config["experiment"]["output_dir"]).resolve()
    if os.getenv("RANK") is not None or any(
        out.is_relative_to(p) or p.is_relative_to(out) for p in (root, base, checkpoint)
    ):
        raise ValueError("Launch once, with a new output separate from the humaniom inputs")
    if not any(checkpoint.glob("*.safetensors")):
        raise FileNotFoundError(f"Missing base weights in {checkpoint}")
    if out.exists():
        raise FileExistsError(out)
    snapshot = snapshot_inputs(root, inputs, data)
    contract = training_contract(recipe, snapshot, root)
    with TemporaryDirectory(prefix="humaniom-native-", dir="/tmp") as local:
        if data["reader"] == "lerobot_v21":
            from humaniom.data.sources.lerobot.robot_v21 import adapter, steps_for_groups

            counts = adapter(data["task"]).prepare(base, data, Path(local))
            expected = steps_for_groups(counts.values(), recipe["batch"], recipe["epochs"])
            if recipe["steps"] != expected:
                raise ConfigError(
                    f"training.max_steps must match the sampler total of {expected} for {sum(counts.values())} anchors"
                )
        out.mkdir(parents=True, exist_ok=False)
        with (out / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (out / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")
            (out / "plan.json").write_text(json.dumps(recipe, indent=2) + "\n")
            logs = out / "logs"
            logs.mkdir(exist_ok=True)
            env = dict(
                os.environ,
                HUMANIOM_LAUNCH_CONTROL_ROOT=str(Path(local) / "control"),
                HUMANIOM_RUN_ATTEMPT_ID=Path(local).name,
                HUMANIOM_RECIPE=json.dumps(recipe),
                HUMANIOM_CONTRACT=json.dumps(contract),
                HUMANIOM_CHECKPOINT_ROOT=str(checkpoint),
                HUMANIOM_DATA_ROOT=str(base),
                HUMANIOM_OUTPUT=str(out),
                HUMANIOM_LOCAL=local,
                ATTEMPT=Path(local).name,
                TRITON_CACHE_DIR=local + "/triton",
                TORCH_EXTENSIONS_DIR=local + "/ext",
                TORCHINDUCTOR_CACHE_DIR=local + "/inductor",
                MALLOC_ARENA_MAX="2",
                GPUS_PER_NODE="8",
                NNODES="1",
                NODE_RANK="0",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                PYTHONUNBUFFERED="1",
            )
            if data["reader"] == "lerobot_v21":
                yield env, logs
            else:
                with (logs / "stage.log").open("a") as log:
                    stage = subprocess.Popen(
                        [sys.executable, "-m", __package__ + ".stage"],
                        env=env,
                        cwd=REPO,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    try:
                        yield env, logs
                    finally:
                        if stage.poll() is None:
                            stage.terminate()
                        elif stage.returncode:
                            print(
                                "Local staging failed. Check logs/stage.log. Shared reads remain available.",
                                file=sys.stderr,
                            )
                        stage.wait()
            final = out / f"checkpoint-{recipe['steps']}"
            receipt = json.loads((final / "verified.json").read_text())
            if receipt["step"] != recipe["steps"] or receipt["contract"] != contract:
                raise ValueError("Final checkpoint differs from the training plan")
            atomic_write_json(out / "finished.json", dict(step=receipt["step"], contract=contract, checkpoint=final.name))


def worker_config(config):
    """Resolve the locked launch into inputs for the shared rank-aware preflight."""
    if not __debug__ or not get_project_env("CONTRACT"):
        raise ConfigError("Start the local bundle launcher once outside torchrun")
    root = Path(config["data"]["root"]).resolve(strict=True)
    checkpoint = Path(config["model"]["initialization"]["path"]).resolve(strict=True)
    out = Path(config["experiment"]["output_dir"]).resolve()
    recipe, inputs = resolve(config)
    contract = training_contract(recipe, snapshot_inputs(root, inputs, recipe["data"]), root)
    if (recipe != json.loads(require_project_env("RECIPE"))
            or contract != json.loads(require_project_env("CONTRACT"))
            or checkpoint != Path(require_project_env("CHECKPOINT_ROOT"))
            or out != Path(require_project_env("OUTPUT"))):
        raise ConfigError("Worker inputs differ from the locked launch")
    from .model import base_training_values

    projection = base_training_values(checkpoint, recipe)
    resolved = deepcopy(config)
    resolved["experiment"].update(output_dir=str(out), run_name=out.name, dataset_name=recipe["task"], seed=42)
    resolved["batch"]["per_node"] = recipe["batch"]
    resolved["runtime"]["expected_topology"] = dict(world_size=8, local_world_size=8, nnodes=1)
    resolved["model"]["initialization"].update(enabled=True, path=str(checkpoint),
                                              reset_action_state_projections=True)
    resolved["model"]["state_input"]["enabled"] = True
    resolved["model"]["variant"] = projection["model_variant"]
    resolved["model"]["vla"].update(variant=projection["vla_model_variant"],
                                    disable_motion_expert=recipe["disable_motion_expert"])
    resolved["data"].update(
        root=str(root), manifest=recipe["data"]["manifest"], batch_schema="joint_vlm_video_action_v1",
        execution={"kind": "paired_joint_batch", "sampler_kind": recipe["data"]["reader"]},
        action=dict(config["data"]["action"], layout=recipe["layout"]),
    )
    return resolved


def project_arguments(config, batch, decision):
    """Combine the resolved robot recipe and model settings for the shared Trainer."""
    from .model import training_values

    recipe = json.loads(require_project_env("RECIPE"))
    checkpoint = Path(config["model"]["initialization"]["path"])
    if batch["grad_acc"] != recipe["ga"] or decision.pretrained_model_path != str(checkpoint):
        raise ConfigError("Runtime decision differs from the locked training plan")
    values = training_values(Path(config["data"]["root"]), recipe, False,
                             checkpoint=checkpoint, output=Path(decision.output_dir))
    if (values["task_name"] != config["task"]["name"] or values["model_family"] != config["model"]["family"]
            or values["model_variant"] != config["model"]["variant"] or values.get("smoke_test")):
        raise ConfigError("Incompatible base projection for the selected task or model")
    values.update(
        unified_base_projection=str(checkpoint),
        reset_action_state_projections=config["model"]["initialization"]["reset_action_state_projections"],
    )
    return values


def validate_device(config, local_rank):
    import torch

    profile = str(config["runtime"]["gpu_profile"])
    dev = torch.cuda.get_device_properties(local_rank)
    if (torch.cuda.device_count() != 8 or profile not in dev.name
            or dev.total_memory <= config["runtime"]["gpu_memory_gib"][profile] * 1024**3):
        raise ValueError("GPU does not match the selected training recipe")
    torch.backends.cudnn.allow_tf32 = True


def validate_launch(args):
    if not __debug__:
        raise RuntimeError("humaniom requires validation")
    if args.world_size not in (None, 8) or args.local_world_size not in (None, 8) or args.nnodes not in (None, 1):
        raise ConfigError("Prepared bundle training requires one eight-GPU node")
    if args.print_projection and not args.dry_run:
        raise ConfigError("--print-projection requires --dry-run")


def preview(config, args):
    try:
        recipe, _ = resolve(config)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Cannot resolve training inputs: {exc}") from exc
    root = Path(config["data"]["root"])
    checkpoint = Path(config["model"]["initialization"]["path"])
    output = Path(config["experiment"]["output_dir"])
    if args.dry_run:
        plan = dict(recipe, root=str(root), output=str(output), checkpoint=str(checkpoint))
        print(json.dumps(plan, indent=2, sort_keys=True))
    elif args.check_model:
        from .model import build, setup

        if recipe["data"]["reader"] == "indexed":
            from .g1 import reader_inputs

            reader_inputs(root.resolve() / recipe["data"]["root"], recipe["data"]["files"])
        try:
            setup(root, recipe, True, checkpoint=checkpoint)
            build(checkpoint, recipe, True)
        except (OSError, ValueError) as exc:
            raise ConfigError(f"Invalid fine-tuning checkpoint: {exc}") from exc
    return 0
