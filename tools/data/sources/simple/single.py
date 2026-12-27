"""Prepare SIMPLE manifests and norms. Supply --pretrained to also export a local recipe."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .prepare import compute_norm, staged_directories

SIMPLE = Path(__file__).resolve().parents[4] / "experiments/simple"
BASE = "configs/training/joint_vlm_video_action/finetune/simple_humaniom_single.yaml"


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_records(path, items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items))


def write_config(path, obj):
    path.write_text(yaml.safe_dump(obj, sort_keys=False))


def episode_file(root, info, index, kind):
    return root / info[kind + "_path"].format(
        episode_chunk=index // info.get("chunks_size", 1000),
        episode_index=index, video_key="observation.images.egocentric")


def extract_subset(src, dst, spec):
    """Reindex the XMove Bend Pick demonstrations while retaining the original videos."""
    subset = spec["subset"]
    task_id = subset["task_index"]
    info = json.loads((src / "meta/info.json").read_text())
    episodes = [e for e in records(src / "meta/episodes.jsonl") if e["tasks"] == [task_id]]
    if len(episodes) != spec["episodes"] or any(
            json.loads(e["environment_config"])["uid"] != subset["uid"] for e in episodes):
        raise ValueError(f"Unexpected episode set for {spec['repo_id']}")
    task, = [t for t in records(src / "meta/tasks.jsonl") if t["task_index"] == task_id]
    task["task_index"] = 0
    mapping, offset = [], 0
    for index, episode in enumerate(episodes):
        length = episode["length"]
        mapping.append((episode["episode_index"], index, offset, length))
        episode.update(episode_index=index, tasks=[0], instruction=task,
                       dataset_from_index=offset, dataset_to_index=offset + length)
        offset += length
    if offset != spec["frames"]:
        raise ValueError(f"Unexpected subset length: {offset}")

    def reindex(row):
        original, index, start, length = row
        table = pq.ParquetFile(episode_file(src, info, original, "data")).read()
        if (table.num_rows != length or set(table["task_index"].to_pylist()) != {task_id}
                or set(table["episode_index"].to_pylist()) != {original}):
            raise ValueError(f"Metadata mismatch at source episode {original}")
        for name, values in (("index", np.arange(start, start + length)),
                             ("episode_index", np.full(length, index)), ("task_index", np.zeros(length, dtype=int))):
            field = table.schema.field(name)
            table = table.set_column(table.schema.get_field_index(name), field, pa.array(values, type=field.type))
        data = episode_file(dst, info, index, "data")
        data.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, data)
        video = episode_file(dst, info, index, "video")
        video.parent.mkdir(parents=True, exist_ok=True)
        video.symlink_to(episode_file(src, info, original, "video").resolve(strict=True))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(reindex, mapping))
    meta = dst / "meta"
    meta.mkdir()
    info.update(total_episodes=len(episodes), total_frames=offset, total_tasks=1,
                total_videos=len(episodes), total_chunks=1, splits={"train": f"0:{len(episodes)}"})
    (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    write_records(meta / "tasks.jsonl", [task])
    write_records(meta / "episodes.jsonl", episodes)
    (meta / "xmove_episode_map.json").write_text(json.dumps(mapping, indent=2) + "\n")


def prepare_task(key, spec, args):
    prepare_tasks({key: spec}, args)


def prepare_tasks(tasks, args):
    with staged_directories(args.output, tasks) as stage:
        results = [_write_task(key, spec, args, stage / key) for key, spec in tasks.items()]
    for result in results:
        print(json.dumps(result), flush=True)


def _write_task(key, spec, args, stage):
    repo = spec["repo_id"]
    folder = args.output / key
    root = args.data_root / "simple"
    template = repo
    if "subset" in spec:
        root = stage / "data"
        template = spec["subset"]["template"]
        extract_subset(args.data_root / spec["subset"]["dataset"], root / repo, spec)

    info = json.loads((root / repo / "meta/info.json").read_text())
    if info["total_episodes"] != spec["episodes"] or info["total_frames"] != spec["frames"]:
        raise ValueError(f"Unexpected training split for {repo}")
    for index in range(info["total_episodes"]):
        video = episode_file(root / repo, info, index, "video")
        if not video.is_file() or not video.stat().st_size:
            raise FileNotFoundError(f"Missing or empty video: {video}")

    data = yaml.safe_load((SIMPLE / "data-simple16.yaml").read_text())
    source, = [s for s in data["lerobot_datasets"] if s["repo_id"] == template]
    # Generated configs must refer to the published paths even for extracted subsets.
    source.update(repo_id=repo, tag=f"simple.amo.{repo}", root=str(folder / "data" if "subset" in spec else root))
    data["lerobot_datasets"] = [source]
    manifest = stage / "data.yaml"
    write_config(manifest, data)
    plan = yaml.safe_load((SIMPLE / "data-simple16-plan.yaml").read_text())
    plan["sources"][0]["manifest"] = str(folder / "data.yaml")
    write_config(stage / "plan.yaml", plan)
    camera = yaml.safe_load((SIMPLE / "camera_info.yaml").read_text())
    view, = camera["datasets"]
    view["dataset"] = "data.yaml"
    write_config(stage / "camera.yaml", camera)
    stats = compute_norm(root, manifest, stage / "norm")
    stats["output"] = str(folder / "norm")

    if args.pretrained is None:
        return dict(task=key, **stats, plan=str(folder / "plan.yaml"))

    name = f"humaniom-simple-{key}"
    output = args.output / "weights" / name
    if output.exists():
        raise FileExistsError(output)
    cfg = dict(version=1, kind="training", includes=[BASE],
               experiment=dict(recipe_name=name, exp_name=name, output_dir=str(output)),
               model=dict(initialization=dict(path=str(args.pretrained))),
               data=dict(plan=str(folder / "plan.yaml"),
                         norm=dict(action_path=str(folder / "norm/action.json"), state_path=str(folder / "norm/state.json")),
                         optional_paths=dict(camera_info_path=str(folder / "camera.yaml")),
                         indexed_multi_source=dict(catalog=dict(cache_dir=str(folder / "cache/catalog")),
                                                   lerobot_index=dict(cache_dir=str(folder / "cache/index")))))
    write_config(stage / "train.yaml", cfg)
    return dict(task=key, **stats, config=str(folder / "train.yaml"), weights=str(output))


def main():
    tasks = yaml.safe_load((SIMPLE / "humaniom-single/tasks.yaml").read_text())["tasks"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[*tasks, "all"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, help="humaniom-base directory for local recipe export")
    args = parser.parse_args()
    args.data_root = args.data_root.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.pretrained is not None:
        args.pretrained = args.pretrained.expanduser().absolute()
        if not (args.pretrained / "config.json").is_file():
            raise FileNotFoundError(args.pretrained / "config.json")
    if args.task == "all":
        prepare_tasks(tasks, args)
    else:
        prepare_task(args.task, tasks[args.task], args)


if __name__ == "__main__":
    main()
