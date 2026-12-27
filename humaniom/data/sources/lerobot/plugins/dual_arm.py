"""LeRobot v2.1 training inputs for the two absolute TCP action layouts."""

import json

import numpy as np

from humaniom.contracts.humaniom_robot_state import (
    ACTION_STEPS,
    ROBOT_INPUTS,
    relative_targets,
)
from humaniom.data.sources.lerobot.robot_v21 import (
    checked_views,
    source_snapshot,
    training_source,
)
from humaniom.data.sources.lerobot.robot_v21 import (
    segments as _segments,
)

snapshot = source_snapshot


def validate_mapping(data):
    layout = data["layout"]
    expected = {"ACone": "acone_tcp14", "Sharpa": "sharpa_tcp56"}.get(data["task"])
    if not isinstance(layout, str) or layout != expected or layout not in ROBOT_INPUTS:
        raise ValueError("Expected a matching dual-arm TCP layout")
    profile = ROBOT_INPUTS[layout]
    cameras = data["video_keys"]
    if not isinstance(cameras, list) or len(cameras) != len(profile.cameras):
        raise ValueError("Expected scene, left wrist and right wrist video keys")
    keys = [data["state_key"], data["action_key"], *cameras]
    if (any(not isinstance(k, str) or not k.strip() for k in keys)
            or len(set(keys)) != len(keys) or "task_index" in keys):
        raise ValueError("Expected distinct LeRobot feature names")
    if any(data["shape"][k] != len(profile.slots) for k in ("state", "action")):
        raise ValueError("LeRobot feature width differs from the selected layout")


def _targets(packed, segments):
    """Count every valid training target once per observation window."""
    for start, end, _ in segments:
        for first in range(start, end, 256):
            anchors = np.arange(first, min(first + 256, end))[:, None]
            future = anchors + np.arange(ACTION_STEPS)
            rows, cols = np.nonzero(future < end)
            yield relative_targets(packed[first + rows, 0], packed[future[rows, cols], 1])


def _stats(chunks):
    count = 0
    total = np.zeros(58)
    squares = np.zeros(58)
    for values in chunks:
        x = np.asarray(values, dtype=np.float64)
        count += len(x)
        total += x.sum(axis=0)
        squares += (x * x).sum(axis=0)
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 0))
    return mean.tolist(), np.where(std > 1e-8, std, 1.).tolist()


def prepare(root, data, cache) -> dict[str, int]:
    """Cache numeric rows and return all training starts in the single camera group."""
    store, episodes = training_source(root, data)
    slots = ROBOT_INPUTS[data["layout"]].slots
    nframes = sum(e["length"] for e in episodes)
    packed = np.lib.format.open_memmap(
        cache / "trajectories.npy", mode="w+", dtype=np.float32, shape=(nframes, 2, 58),
    )
    rows, offset = [], 0
    columns = [data["state_key"], data["action_key"], "task_index"]
    for episode in episodes:
        i, n = episode["episode_index"], episode["length"]
        arrays = store.read_episode(i, columns)
        for j, key in enumerate(columns[:2]):
            values = np.asarray(arrays[key], dtype=np.float32)
            if values.shape != (n, len(slots)) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {key} in episode {i}")
            packed[offset:offset + n, j, slots] = values
        views = checked_views(store, i, data, n)
        rows.append({
            "robot": data["task"], "dataset": root.name, "offset": offset, "n": n,
            "episode_index": i, "views": [str(p.relative_to(root)) for p in views],
            "segments": list(_segments(store.tasks, arrays["task_index"], n)),
        })
        offset += n
    packed.flush()
    state = _stats(packed[i:i + 4096, 0] for i in range(0, nframes, 4096))
    action = _stats(
        chunk for r in rows
        for chunk in _targets(packed[r["offset"]:r["offset"] + r["n"]], r["segments"])
    )
    stats = {"mean": [state[0], action[0]], "std": [state[1], action[1]], "mask": [i in slots for i in range(58)]}
    (cache / "norm.json").write_text(json.dumps({data["task"]: stats}, allow_nan=False))
    (cache / "episodes.json").write_text(json.dumps(rows))
    return {root.name: nframes}
