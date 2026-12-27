"""Read the G1 data bundle with the current repository's data and sampler APIs."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from types import SimpleNamespace

from humaniom.config.structured import load_structured_config
from humaniom.contracts.humaniom_robot_state import reasoner_images
from humaniom.contracts.model_grid import ModelGridContract
from humaniom.data.config import build_video_action_data_config
from humaniom.data.sampling import ConcatEpochBatchSampler
from humaniom.training.runtime.environment import worker_env_overrides
from humaniom.utils.env import get_project_env


def reader_inputs(root, files):
    """Resolve data only. The training recipe and model come from humaniom."""
    root = Path(root).resolve(strict=True)
    config = load_structured_config(root / files["config"], [])
    data = config.get("data", {})
    indexed = data.get("indexed_multi_source") or {}
    for section, keys in (
        (data.get("norm"), ("action_path", "state_path")),
        (data.get("optional_paths"), ("camera_info_path", "video_size_map_path")),
        (data.get("text_embeddings"), ("path",)),
        (indexed.get("catalog"), ("cache_dir", "fallback_path")),
        (indexed.get("lerobot_index"), ("cache_dir",)),
    ):
        for key in keys:
            if section and section.get(key):
                section[key] = str(root / section[key])
    text = data.get("text_embeddings") or {}
    if text.get("paths"):
        text["paths"] = [str(root / path) for path in text["paths"] if path]
    env = worker_env_overrides(config)
    if {"PYTHONPATH", "PYTHONHOME"} & env.keys():
        raise ValueError("G1 worker settings must not select a Python package")
    cache = root / "frozen/cache"
    archive = {"root": str(cache / "lz4_archive"), "schema": "household_lossless_lz4_frames_v1",
               "metadata_files": ["mimiclite_labels.json", "camera_contract.json"]}
    if local := env.get("HUMANIOM_LOCAL", get_project_env("LOCAL")):
        staged = Path(local) / "cache"
        archive.update(local_root=str(staged / "lz4_archive"), local_video_root=str(staged / "rendered_cache"))
    env["HUMANIOM_RENDERED_FRAME_CACHE"] = str(cache / "rendered_cache")
    env["HUMANIOM_RENDERED_LZ4_CACHE"] = json.dumps(archive)
    projection = json.loads((root / files["projection"]).read_text())
    grid = ModelGridContract.from_dict(projection["values"]["model_grid_contract"])
    return config, env, grid


@contextmanager
def _data_environment(env):
    previous = {key: os.environ.get(key) for key in env}
    try:
        os.environ.update(env)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def open_lerobot(root, manifest, batch):
    from humaniom.data.sources.lerobot.plugins.unitree_g1_v21 import G1Windows
    from humaniom.utils.env import require_project_env

    cache = Path(require_project_env("LOCAL"))
    train = G1Windows(root, manifest, cache)
    sampler = ConcatEpochBatchSampler(train.shape_buckets, batch_size=batch // 8, world_size=8, rank=0,
                                      seed=42, dataset_plan_digest=train.dataset_plan_digest)
    return SimpleNamespace(train=train, norms=cache / "norms", worker_env={},
                           record=dict(steps=len(sampler), sampler=sampler.sampling_digest))


def open_reader(root, files, *, epochs, sampling):
    root = Path(root).resolve(strict=True)
    config, env, grid = reader_inputs(root, files)
    with _data_environment(env):
        args = build_video_action_data_config(config, repo_root=root)
        train, record = _build(args, grid, epochs, sampling)
    return SimpleNamespace(train=train, record=record, worker_env=env, norms=root / "frozen/inputs/norms",
                           reasoner_images=reasoner_images)


def _build(args, grid, epochs, sampling):
    from humaniom.data.builder import build_video_action_data_bundle
    from humaniom.data.resolved_plan import (
        ResolvedDataPlanRunContext,
        apply_resolved_data_plan_runtime,
        build_resolved_data_plan,
    )

    module = build_video_action_data_bundle(args, include_eval=True)
    local_batch = sampling["batch"] // 8
    ctx = ResolvedDataPlanRunContext(
        model_grid=grid,
        per_device_train_batch_size=local_batch,
        per_device_eval_batch_size=1,
        world_size=8,
        gradient_accumulation_steps=1,
        max_steps=None,
        train_epochs=float(epochs),
        mixed_source_batch=bool(args.indexed_multi_source_mixed_source_batch),
    )
    current = build_resolved_data_plan(args, module, ctx)
    apply_resolved_data_plan_runtime(module, current)
    train, evaluation = module["train_dataset"], module["eval_dataset"]
    counts = len(train), len(evaluation)
    expected_counts = sampling["train_samples"], sampling["eval_samples"]
    if counts != expected_counts or len(train.shape_buckets) != sampling["buckets"]:
        raise ValueError(f"Unexpected G1 train/eval counts or buckets: {counts}, {len(train.shape_buckets)}")
    sampler = ConcatEpochBatchSampler(
        train.shape_buckets,
        batch_size=local_batch,
        world_size=8,
        rank=0,
        seed=42,
        dataset_plan_digest=train.dataset_plan_digest,
        deferred_commit=True,
    )
    if len(sampler) != sampling["steps_per_epoch"]:
        raise ValueError(f"Unexpected G1 epoch length: {len(sampler)}")
    record = dict(
        counts=counts,
        buckets=len(train.shape_buckets),
        steps=len(sampler),
        total=epochs * len(sampler),
        sampler=sampler.sampling_digest,
        plan=train.dataset_plan_digest,
    )
    return train, record
