"""Shared per-episode LeRobot v2.1 checks, inventory and decoding for real robots."""

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from humaniom.contracts.humaniom_robot_state import ACTION_FPS
from humaniom.data.sources.lerobot.store import LeRobotStore


def adapter(task):
    if task == "G1":
        from .plugins import unitree_g1_v21

        return unitree_g1_v21
    from .plugins import dual_arm

    return dual_arm


def steps_for_groups(counts, batch, epochs):
    """A global batch cannot mix different camera layouts."""
    return epochs * sum(math.ceil(n / batch) for n in counts)


def training_source(root, data):
    store = LeRobotStore(root)
    info = store.info
    if info.get("codebase_version") != "v2.1" or store.fps != ACTION_FPS:
        raise ValueError("Expected LeRobot v2.1 at 30 Hz")
    if any("{episode_index" not in info.get(key, "") for key in ("data_path", "video_path")):
        raise ValueError("Expected per-episode Parquet and video files")
    features = info["features"]
    for key, role in [(data["state_key"], "state"), (data["action_key"], "action")]:
        if features.get(key, {}).get("shape") != [data["shape"][role]]:
            raise ValueError(f"Invalid LeRobot {role} feature: {key}")
    for key in data["video_keys"]:
        if features.get(key, {}).get("dtype") != "video":
            raise ValueError(f"Expected a video feature: {key}")
    episodes = store.episodes()
    count = len(episodes)
    if (
        not count
        or count != info["total_episodes"]
        or sum(e["length"] for e in episodes) != info["total_frames"]
        or any(e["episode_index"] != i or e["length"] < 1 for i, e in enumerate(episodes))
    ):
        raise ValueError("Invalid LeRobot episode counts or frame totals")
    splits = info.get("splits")
    if not isinstance(splits, dict) or "train" not in splits:
        raise ValueError("Expected an explicit train episode range, e.g. 0:10")
    ranges = {}
    for name, value in splits.items():
        parts = str(value).split(":")
        if len(parts) != 2 or not all(v.isdecimal() for v in parts):
            raise ValueError(f"Invalid LeRobot {name} episode range")
        first, last = map(int, parts)
        if not 0 <= first < last <= count:
            raise ValueError(f"Invalid LeRobot {name} split")
        ranges[name] = first, last
    start, stop = ranges.pop("train")
    if any(first < stop and last > start for first, last in ranges.values()):
        raise ValueError("LeRobot train and held-out episodes overlap")
    return store, episodes[start:stop]


def view_paths(store, episode, data):
    paths = [store.video_request(episode, key, [0])[0] for key in data["video_keys"]]
    if len(set(paths)) != len(paths):
        raise ValueError("Expected distinct camera videos")
    return paths


def source_snapshot(root, data):
    """Keep the distributed launch contract small for large episode inventories."""
    store, episodes = training_source(root, data)
    digest = hashlib.sha256()
    for name in data["files"].values():
        digest.update((root / name).read_bytes())
    for row in episodes:
        i = row["episode_index"]
        for path in [store.data_path(i), *view_paths(store, i, data)]:
            stat = path.stat()
            if not path.is_file() or not stat.st_size:
                raise ValueError(f"Missing LeRobot training input: {path}")
            digest.update(json.dumps([str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns]).encode())
    inventory = {"digest": digest.hexdigest(), "train_frames": sum(e["length"] for e in episodes)}
    if any(text.lstrip().startswith("{") for text in store.tasks.values()):
        inventory["task_encoding"] = "global_task_once_v1"
    return inventory


def task_instruction(tasks, task_index):
    """Keep plain text in segments. Training and serving each own their final formatting."""
    text = tasks.get(int(task_index))
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Unknown or empty LeRobot task_index: {task_index}")
    if not text.lstrip().startswith("{"):
        return text
    try:
        # Keep duplicate keys visible instead of silently taking the last instruction.
        ((key, instruction),) = json.loads(text, object_pairs_hook=list)
    except ValueError as exc:
        raise ValueError(f"Expected a single JSON field for LeRobot task_index {task_index}") from exc
    if (
        key != "global_task"
        or not isinstance(instruction, str)
        or not instruction.strip()
        or instruction.lstrip().startswith("{")
    ):
        raise ValueError(f"Expected one plain global_task string for LeRobot task_index {task_index}")
    return instruction


def segments(tasks, values, n, *, preserve_json=False):
    ids = np.asarray(values).reshape(-1)
    if len(ids) != n or ids.dtype.kind not in "iu":
        raise ValueError("Expected one integer task_index per frame")
    cuts = [0, *(np.flatnonzero(ids[1:] != ids[:-1]) + 1).tolist(), n]
    for a, b in itertools.pairwise(cuts):
        text = task_instruction(tasks, ids[a])
        original = tasks[int(ids[a])]
        if preserve_json:
            text = (
                original
                if original.lstrip().startswith("{")
                else json.dumps({"global_task": text}, ensure_ascii=False)
            )
        yield [a, b, text]


def checked_views(store, episode, data, length, *, camera_hw=None):
    import av

    paths = view_paths(store, episode, data)
    for key, path in zip(data["video_keys"], paths):
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            if stream.frames != length or stream.average_rate != ACTION_FPS or stream.start_time != 0:
                raise ValueError(f"Camera timeline differs from episode {episode}: {path}")
            if camera_hw and [stream.height, stream.width] != camera_hw[key]:
                raise ValueError(f"Camera dimensions differ from manifest: {path}")
    return paths


class VideoFrames:
    """Decode requested CFR samples in order, including repeated padding frames."""

    def __init__(self, root):
        self.root = Path(root)

    def frames(self, view, indices):
        import av
        import torch

        path = self.root / view
        frames = {}
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            stream.thread_count = 1
            video.seek(int(indices[0] / (ACTION_FPS * stream.time_base)), stream=stream)
            for frame in video.decode(stream):
                time = float(frame.pts * frame.time_base)
                idx = round(time * ACTION_FPS)
                if abs(time - idx / ACTION_FPS) > 1e-4:
                    raise ValueError(f"Unexpected video timestamp in {path}")
                if idx in indices:
                    frames[idx] = frame.to_ndarray(format="rgb24")
                if idx >= indices[-1]:
                    break
        if any(i not in frames for i in indices):
            raise ValueError(f"Missing requested frames in {path}")
        return torch.from_numpy(np.stack([frames[i] for i in indices])).permute(0, 3, 1, 2)
