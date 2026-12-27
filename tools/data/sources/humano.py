"""Prepare immutable local HUMANO manifests for the HUMANO-Joint recipe."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from humaniom.contracts.humano import (
    ACTION_DIM, ACTION_KEYS, CAMERA, DATASET, FPS, IMAGE_PREPROCESSING, LAYOUT, REVISION,
    ROBOT, STATE_DIM, STATE_KEYS, validate_info,
)

ROOT = Path(__file__).resolve().parents[3]
RECIPES = "configs/training/joint_vlm_video_action/finetune"


def _preparation_documents(configs: list[dict], output: Path, checkpoint: Path, max_steps: int) -> dict:
    """Bind the local data, base checkpoint and optimizer budget for this run."""
    return {
        "data-humano.yaml": {"lerobot_datasets": configs},
        "training.yaml": {
            "version": 1, "kind": "training",
            "includes": [f"{RECIPES}/humano_humaniom_joint.yaml"],
            "runtime": {"paths": {"humano_dir": str(output)}},
            "model": {"initialization": {"path": str(checkpoint)}},
            "training": {"max_steps": max_steps},
        },
    }


def prepare(data_root: Path, output: Path, checkpoint: Path, *, max_steps: int) -> dict:
    """Bind all 100 training directories without enumerating evaluation resets."""
    if max_steps < 1:
        raise ValueError("--max-steps must be a positive integer")
    root, output = data_root.resolve(), output.resolve()
    checkpoint = checkpoint.expanduser().absolute()
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(checkpoint / "config.json")
    configs, records = [], []
    paths = sorted(root.glob("*/*/meta/info.json"))
    if root.name != "train":
        raise ValueError("Expected the HUMANO data/train directory")
    expected = yaml.safe_load((ROOT / "experiments/humano/tasks.yaml").read_text())
    if set(expected) != {path.parent.parent.relative_to(root).as_posix() for path in paths}:
        raise ValueError("HUMANO Joint requires the complete published 100-task training pool")
    for path in paths:
        info = json.loads(path.read_text())
        validate_info(info)
        task_root = path.parent.parent
        repo_id = str(task_root.relative_to(root))
        source_id = "humano_" + repo_id.replace("/", "__")
        episodes_path = path.parent / "episodes.jsonl"
        episodes = [json.loads(line) for line in episodes_path.read_text().splitlines() if line.strip()]
        if (info["total_episodes"] != 50 or len(episodes) != 50
                or {entry["episode_index"] for entry in episodes} != set(range(50))):
            raise ValueError(f"HUMANO task requires 50 distinct episodes: {repo_id}")
        if (sum(entry["length"] for entry in episodes) != info["total_frames"]
                or info["total_frames"] != expected[repo_id]):
            raise ValueError(f"HUMANO metadata frame counts differ: {repo_id}")
        for episode in episodes:
            args = dict(episode_chunk=episode["episode_index"] // info["chunks_size"],
                        episode_index=episode["episode_index"], video_key=CAMERA)
            for pattern in (info["data_path"], info["video_path"]):
                if not (task_root / pattern.format(**args)).is_file():
                    raise FileNotFoundError(task_root / pattern.format(**args))
        configs.append(dict(repo_id=repo_id, root=str(root), plugin=DATASET, tag=DATASET,
            robot_name=ROBOT, dataset_mlp_name=DATASET, select_video_keys=[CAMERA],
            select_state_keys=list(STATE_KEYS), select_action_keys=list(ACTION_KEYS),
            use_state_input=True, require_state_input=True, state_input_keys=list(STATE_KEYS),
            filter_static_steps=False, flip_aug=False,
            meta=dict(source_id=source_id, dataset_revision=REVISION, image_preprocessing=IMAGE_PREPROCESSING)))
        records.append(dict(repo_id=repo_id, episodes=len(episodes), frames=info["total_frames"]))
    if (len(configs) != 100 or sum(row["frames"] for row in records) != 3664860):
        raise ValueError("HUMANO preparation requires the complete published 100-task pool")
    output.mkdir(parents=True, exist_ok=True)
    documents = _preparation_documents(configs, output, checkpoint, max_steps)
    # Check every binding before publishing any file into an existing directory.
    for name, document in documents.items():
        target = output / name
        if target.exists() and yaml.safe_load(target.read_text()) != document:
            raise FileExistsError(f"Refusing to replace an existing different binding: {target}")
    for name, document in documents.items():
        target = output / name
        if not target.exists():
            target.write_text(yaml.safe_dump(document, sort_keys=False))
    receipt = dict(revision=REVISION, root=str(root), tasks=len(configs), episodes=sum(row['episodes'] for row in records),
                   frames=sum(row["frames"] for row in records), sources=records)
    (output / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def action_window_weights(length: int, horizon: int):
    """With stride one, row i belongs to the last min(i + 1, horizon) windows."""
    if min(length, horizon) < 1:
        raise ValueError("Action windows require positive sizes")
    return np.minimum(np.arange(1, length + 1), horizon)


def compute_norms(training_config: Path) -> None:
    """Count valid action windows exactly, then use the shared current-state norm CLI."""
    import torch
    from tools.data.norm.compute_norm_from_manifest import _prepare_dataset_plan_norm_inputs
    from tools.data.norm.moments import ACTION_ANCHOR_POLICY, finalize_moments, moment_payload
    from humaniom.data.action.normalization import bind_dataset_plan_norm_artifact, _validate_norm_artifact_for_runtime
    from humaniom.data.sources.lerobot.context import build_source_context
    from humaniom.data.sources.lerobot.loaders.registry import resolve_lerobot_plugin

    inputs = _prepare_dataset_plan_norm_inputs(training_config)
    args = inputs.data_config
    source, = args.dataset_plan.enabled_sources
    if (args.action_layout != LAYOUT or args.norm_method != 'mean_std' or args.norm_by_robot
            or args.clip_anchor_stride != 1 or args.target_action_fps != FPS
            or not inputs.lerobot_configs or any(cfg.plugin != DATASET for cfg in inputs.lerobot_configs)):
        raise ValueError('Exact control pooling requires native50, stride1, global mean/std and one declared plugin')
    total = np.zeros(ACTION_DIM, np.float64)
    squares = total.copy()
    minimum, maximum = np.full(ACTION_DIM, np.inf), np.full(ACTION_DIM, -np.inf)
    rows = episodes = frames = 0
    for cfg in inputs.lerobot_configs:
        ctx = build_source_context(data_config=cfg, image_transforms=None, download_videos=False,
            video_backend='decord', chunk_size=args.future_action_steps, split='train', lazy=True,
            target_image_size=(args.video_height, args.video_width), add_joint_in_action=False,
            target_action_fps=FPS, action_dim=ACTION_DIM, action_layout=LAYOUT)
        dataset = resolve_lerobot_plugin(cfg).load_dataset(ctx)
        for episode, length in dataset._ep_to_length.items():
            arrays = dataset._read_episode_arrays(episode, list(STATE_KEYS + ACTION_KEYS))
            item = {key: torch.from_numpy(arrays[key]) for key in ACTION_KEYS}
            item.update({key: torch.from_numpy(arrays[key][0]) for key in STATE_KEYS})
            item.update({key + '_is_pad': torch.zeros(length, dtype=torch.bool) for key in ACTION_KEYS})
            values = dataset.action_transform(item)['action'].double().numpy()
            if values.shape != (length, ACTION_DIM):
                raise ValueError('Native control rows differ from selected episode metadata')
            weights = action_window_weights(length, args.future_action_steps)[:, None]
            total += (values * weights).sum(axis=0)
            squares += (values * values * weights).sum(axis=0)
            minimum, maximum = np.minimum(minimum, values.min(axis=0)), np.maximum(maximum, values.max(axis=0))
            rows += int(weights.sum())
            frames += length
            episodes += 1
    result = finalize_moments(moment_payload(total, squares, np.full(ACTION_DIM, rows), rows, minimum, maximum), kind='action')
    result['meta'] = dict(method='mean_std', native_frames=frames, episodes=episodes,
        statistics_algorithm='exact_absolute_forward_window_multiplicity_v1',
        norm_anchor_sampling=dict(policy=ACTION_ANCHOR_POLICY, clip_anchor_stride=1))
    result = bind_dataset_plan_norm_artifact(result, args=args, train_pool_identity=inputs.train_pool_identity)
    _validate_norm_artifact_for_runtime(result, args=args, train_pool_identity=inputs.train_pool_identity)
    output = Path(args.norm_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temporary.replace(output)
    print(f'Wrote exact native control norm: {output}; unpadded target rows={rows}', flush=True)
    subprocess.run([
        sys.executable, "-m", "tools.data.norm.compute_state_norm_from_manifest",
        "--manifest", str(source.manifest_path), "--out", str(args.state_norm_path),
        "--sample-fraction", "1", "--batch-current-state", "--num-workers", "1",
        "--worker-backend", "process", "--max-state-dim", str(STATE_DIM),
        "--target-action-fps", str(FPS), "--action-dim", str(ACTION_DIM), "--action-layout", LAYOUT,
    ], check=True)


def _verify_batch_tensors(batch, geometry, canvas_hw):
    import torch

    if geometry['canvas_hw'] != canvas_hw or len(geometry['cameras']) != 1:
        raise ValueError('Native control sample canvas differs from the declared single view')
    top, bottom, left, right = geometry['cameras'][0]['padding_tblr']
    for key in ('current_video', 'future_video'):
        value = batch[key]
        if list(value.shape[-2:]) != canvas_hw:
            raise ValueError('Native control pixels lost their source-scale canvas')
        borders = [(top, value[..., :top, :]), (bottom, value[..., -bottom:, :]),
                   (left, value[..., :left]), (right, value[..., -right:])]
        if any(size and not bool((pixels == -1).all()) for size, pixels in borders):
            raise ValueError('Native control pixels lost their declared black padding')
    shapes = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite production CPU batch: {key}')
            shapes[key] = list(value.shape)
    return shapes


def _source_window(root: Path, index: int, horizon: int) -> tuple[Path, int, int, int]:
    """Locate a stride-one training anchor independently of the compiled index."""
    info = json.loads((root / "meta/info.json").read_text())
    episodes = [json.loads(row) for row in (root / "meta/episodes.jsonl").read_text().splitlines() if row.strip()]
    for episode in sorted(episodes, key=lambda row: row["episode_index"]):
        if 0 <= index < episode["length"]:
            number = episode["episode_index"]
            path = info["data_path"].format(episode_chunk=number // info["chunks_size"], episode_index=number)
            return root / path, number, index, min(horizon, episode["length"] - index)
        index -= episode["length"]
    raise IndexError(f"HUMANO sample outside the published episodes: {root}")


def verify_config(training_config: Path) -> None:
    """Compare the first balanced training microbatch against the original Parquet rows."""
    import pyarrow.parquet as pq
    import torch
    from humaniom.data.config.source import SourceManifest
    from humaniom.training.config.training import load_config
    from humaniom.data.config.runtime_factory import build_video_action_data_config
    from humaniom.data.builder import build_video_action_data_bundle
    from humaniom.data.joint_vlm_video_action import adapt_video_action_bundle_for_joint_reasoner
    from humaniom.models.families.unified.processing_unified import load_unified_processor
    from humaniom.data.sampling import HierarchicalIIDBatchSampler

    config = load_config(training_config, [])
    args = build_video_action_data_config(config)
    bundle = build_video_action_data_bundle(args, include_eval=False)
    dataset = bundle.train_dataset
    batch_config = config['batch']
    global_batch = int(batch_config['global'])
    micro, accumulation = int(batch_config['per_device_train']), int(batch_config['gradient_accumulation_steps'])
    if global_batch % (micro * accumulation):
        raise ValueError('Global batch cannot be expressed by the microbatch and accumulation')
    if dataset.sampling_plan.strategy != HierarchicalIIDBatchSampler.strategy or args.clip_anchor_stride != 1:
        raise ValueError("HUMANO verification requires hierarchical_iid sampling and stride one")
    total_steps = int(config["training"]["max_steps"])
    sampler = HierarchicalIIDBatchSampler(
        buckets=dataset.shape_buckets, batch_size=micro, world_size=global_batch // (micro * accumulation),
        rank=0, seed=dataset.sampling_plan.seed, dataset_plan_digest=dataset.dataset_plan_digest,
        num_microbatches=total_steps * accumulation,
    )
    processor = load_unified_processor(config['model']['initialization']['path'], local_files_only=True)
    paired = adapt_video_action_bundle_for_joint_reasoner(bundle, processor_bundle=processor,
        third_view_id_start=args.third_view_id_start, first_view_id_start=args.first_view_id_start, config=config)
    routes = next(iter(sampler))
    samples = [paired.train_dataset[route] for route in routes]
    geometry = samples[0].get('_image_geometry')
    batch = paired.data_collator(samples)
    geometries = bundle.metadata['data_module_summary'].get('image_geometries', [])
    if not geometry or geometry not in geometries:
        raise ValueError('Production samples lost the declared source-scale geometry')
    shapes = _verify_batch_tensors(batch, geometry, [args.video_height, args.video_width])
    if (batch["dataset_mlp_name"] != [DATASET] * len(routes)
            or batch["robot_name"] != [ROBOT] * len(routes)):
        raise ValueError("HUMANO batch selects the wrong dataset or robot embedding")
    action_stats = json.loads(Path(args.norm_path).read_text())
    state_stats = json.loads(Path(args.state_norm_path).read_text())["state"]
    roots = {cfg.repo_id: Path(cfg.root) / cfg.repo_id for binding in args.dataset_plan.enabled_sources
             for cfg in SourceManifest.from_yaml(binding.manifest_path).lerobot_datasets}
    windows = []
    for position, route in enumerate(routes):
        parquet, episode, start, valid = _source_window(
            roots[route.repo_id], route.local_index, args.future_action_steps)
        windows.append(dict(repo_id=route.repo_id, episode=episode, frame=start, valid_actions=valid))
        table = pq.read_table(parquet, columns=list(STATE_KEYS + ACTION_KEYS)).slice(start, valid)
        raw_action = np.concatenate([np.stack(table[key].to_numpy()) for key in ACTION_KEYS], axis=1).astype(np.float32)
        raw_state = np.concatenate([table[key][0].as_py() for key in STATE_KEYS]).astype(np.float32)
        pad = torch.arange(args.future_action_steps) >= valid
        torch.testing.assert_close(batch["future_action_is_pad"][position], pad)
        torch.testing.assert_close(batch["future_action_component_mask"][position], (~pad[:, None]).expand(-1, ACTION_DIM))
        expected_action = (torch.from_numpy(raw_action) - torch.tensor(action_stats["mean"])) / torch.tensor(action_stats["std"]).clamp_min(1e-6)
        torch.testing.assert_close(batch["future_actions"][position, :valid], expected_action, rtol=1e-4, atol=1e-5)
        expected_state = (torch.from_numpy(raw_state) - torch.tensor(state_stats["mean"])) / torch.tensor(state_stats["std"]).clamp_min(1e-6)
        torch.testing.assert_close(batch["state"][position, 0], expected_state, rtol=1e-5, atol=1e-5)
        if batch["current_view_indices"][position].tolist() != [64]:
            raise ValueError("HUMANO current ego camera must retain first-person view64")
    report = dict(anchors=len(dataset), buckets=len(dataset.shape_buckets), global_batch=global_batch,
        sampling_strategy=sampler.strategy, optimizer_steps_total=total_steps, microbatches_total=len(sampler),
        cpu_batch_passed=True, sample_windows=windows, batch_tensor_shapes=shapes,
        normalized_source_values_checked=True, ego_view_id=64, training_started=False,
        image_geometry=geometry, reasoner_image_grid_thw=batch["reasoner_image_grid_thw"].tolist(),
        video_fps=batch["video_fps"].tolist(), action_fps=batch["action_fps"].tolist())
    (training_config.parent / "cpu-batch.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    bind = modes.add_parser("prepare", help="Validate the full training pool and bind local paths")
    bind.add_argument("--data-root", type=Path, required=True)
    bind.add_argument("--checkpoint", type=Path, required=True)
    bind.add_argument("--output", type=Path, required=True)
    bind.add_argument("--max-steps", type=int, required=True, help="Optimizer updates for this run")
    bind.add_argument("--all", action="store_true", help="Also compute both norms and verify the training batch")
    for mode in ("norm", "verify"):
        command = modes.add_parser(mode)
        command.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        receipt = prepare(args.data_root, args.output, args.checkpoint, max_steps=args.max_steps)
        print(json.dumps({key: receipt[key] for key in ("revision", "tasks", "episodes", "frames")}))
        if args.all:
            config = args.output / "training.yaml"
            compute_norms(config)
            verify_config(config)
    elif args.mode == "norm":
        compute_norms(args.config)
    else:
        verify_config(args.config)


if __name__ == "__main__":
    main()
