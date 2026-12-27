"""Read compact State44/Pose48 LeRobot recordings without the indexed training bundle."""

import hashlib
import json
from pathlib import Path

import numpy as np

from humaniom.contracts.humaniom_robot_state import (
    ACTION_FPS,
    ACTION_STEPS,
    VIDEO_FPS,
    VIDEO_FRAMES,
    VIDEO_STRIDE,
    reasoner_images,
)
from humaniom.contracts.robot_identity import HUMANIOM_ROBOTS
from humaniom.contracts.unitree_g1_camera import (
    CAMERAS,
    g1_image_geometry,
    model_camera_order,
)
from humaniom.contracts.unitree_g1_pose import HANDS_LAYOUT
from humaniom.data.action.unitree_g1_pose import relative_reference
from humaniom.data.sources.lerobot.robot_v21 import (
    VideoFrames,
    checked_views,
    segments,
    source_snapshot,
    training_source,
)


def validate_mapping(data):
    shape = data["shape"]
    if (
        data["layout"] != HANDS_LAYOUT
        or (shape["state"], shape["action"]) != (44, 48)
        or (data["state_key"], data["action_key"]) != ("observation.state", "action")
    ):
        raise ValueError("Expected compact G1 State44 and Pose48")
    sizes = data["camera_hw"]
    sources = data["sources"]
    if not isinstance(sizes, dict) or not isinstance(sources, dict) or not sources:
        raise ValueError("Expected G1 camera dimensions and source folders")
    for folder, keys in sources.items():
        if (
            not isinstance(folder, str)
            or not folder
            or folder in (".", "..")
            or Path(folder).name != folder
            or not isinstance(keys, list)
            or not all(isinstance(k, str) and k in sizes for k in keys)
            or model_camera_order(keys) != keys
            or keys != sorted(keys, key=lambda k: CAMERAS[k][1])
        ):
            raise ValueError("Expected a G1 folder with a left head and ordered recorded wrists")
    if set(sizes) != {k for keys in sources.values() for k in keys}:
        raise ValueError("Unexpected G1 camera dimensions")
    geometry = g1_image_geometry(sizes, data["source_scale"])
    if [shape["height"], shape["width"]] != geometry["canvas_hw"]:
        raise ValueError("G1 canvas differs from the scaled and padded camera sizes")
    data["image_geometry"] = geometry


def snapshot(root, data):
    groups = {
        name: source_snapshot(root / name, dict(data, video_keys=keys)) for name, keys in data["sources"].items()
    }
    return {"groups": groups, "train_frames": sum(g["train_frames"] for g in groups.values())}


def _group(root, data, name, keys):
    mapping = dict(data, video_keys=keys)
    store, episodes = training_source(root / name, mapping)
    features = store.info["features"]
    cameras = features.get("observation.camera_valid", {})
    if (
        store.info.get("robot_type") != "unitree_g1"
        or features.get("action.valid", {}).get("shape") != [48]
        or cameras.get("names") != keys
        or cameras.get("shape") != [len(keys)]
        or any(features[k]["shape"] != [*data["camera_hw"][k], 3] for k in keys)
    ):
        raise ValueError(f"Invalid G1 camera or validity metadata in {name}")
    return store, episodes, mapping


def _binary(values, n, width, key):
    values = np.asarray(values)
    if width == 1 and values.shape == (n,):
        values = values[:, None]
    if values.shape != (n, width) or not np.isin(values, (0, 1)).all():
        raise ValueError(f"Invalid binary G1 mask: {key}")
    return values.astype(bool)


def _valid_rotations(valid):
    return valid[:, 3:7].all(axis=1)


def eligible_anchors(frames):
    """Require a camera and at least one supervised target at the window start."""
    valid = frames["valid"]
    # XY requires a complete rotation, which is itself a target. Height and joints are absolute.
    supervised = _valid_rotations(valid) | valid[:, 2] | valid[:, 7:].any(axis=1)
    return supervised & frames["camera"].any(axis=1)


def targets(actions, valid):
    """Only anchored XY and orientation need the first target's reference frame."""
    mask = valid.copy()
    rotations = _valid_rotations(valid)
    mask[:, 3:7] = (rotations & rotations[0])[:, None]
    mask[:, :2] = (mask[:, :2].all(axis=1) & mask[0, :2].all() & mask[:, 3])[:, None]
    values = actions.copy()
    if rotations[0]:
        values[rotations] = relative_reference(actions[rotations])
    return values, mask


class _Moments:
    def __init__(self, width):
        self.total = np.zeros(width)
        self.squares = np.zeros(width)
        self.count = np.zeros(width, dtype=np.int64)

    def add(self, values, mask):
        x = np.where(mask, values, 0).astype(np.float64)
        self.total += x.sum(axis=0)
        self.squares += (x * x).sum(axis=0)
        self.count += mask.sum(axis=0)

    def finish(self):
        if not self.count.all():
            raise ValueError(f"No training values for channels {np.flatnonzero(self.count == 0)}")
        mean = self.total / self.count
        std = np.sqrt(np.maximum(self.squares / self.count - mean**2, 0))
        return {
            "mean": mean.tolist(),
            "std": np.where(std > 1e-6, std, 1.0).tolist(),
            "count": self.count.tolist(),
        }


def prepare(root, data, cache) -> dict[str, int]:
    """Cache numeric rows and return eligible training starts per camera group."""
    groups = [_group(root, data, name, keys) for name, keys in sorted(data["sources"].items())]
    total = sum(ep["length"] for _, episodes, _ in groups for ep in episodes)
    dtype = [("state", "f4", 44), ("action", "f4", 48), ("valid", "?", 48), ("camera", "?", 3)]
    packed = np.lib.format.open_memmap(cache / "trajectories.npy", mode="w+", dtype=dtype, shape=(total,))
    state, action = _Moments(44), _Moments(48)
    rows, offset = [], 0
    counts = {}
    for store, episodes, mapping in groups:
        keys = mapping["video_keys"]
        counts[store.root.name] = 0
        for ep in episodes:
            i, n = ep["episode_index"], ep["length"]
            views = checked_views(store, i, mapping, n, camera_hw=data["camera_hw"])
            cols = ["observation.state", "action", "action.valid", "observation.camera_valid", "task_index"]
            arrays = store.read_episode(i, cols)
            part = packed[offset : offset + n]
            for k, key in (("state", "observation.state"), ("action", "action")):
                values = np.asarray(arrays[key], dtype=np.float32)
                if values.shape != part[k].shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid G1 {key}: {store.root.name}/{i}")
                part[k] = values
            part["valid"] = _binary(arrays["action.valid"], n, 48, "action.valid")
            part["camera"][:] = False
            part["camera"][:, : len(keys)] = _binary(
                arrays["observation.camera_valid"], n, len(keys), "observation.camera_valid"
            )
            spans = list(segments(store.tasks, arrays["task_index"], n, preserve_json=True))
            anchors = eligible_anchors(part)
            counts[store.root.name] += int(anchors.sum())
            state.add(part["state"], np.broadcast_to(anchors[:, None], part["state"].shape))
            for start, end, _ in spans:
                for t in start + np.flatnonzero(anchors[start:end]):
                    window = part[t : min(end, t + ACTION_STEPS)]
                    action.add(*targets(window["action"], window["valid"]))
            rows.append(
                {
                    "dataset": store.root.name,
                    "episode_index": i,
                    "n": n,
                    "offset": offset,
                    "views": [str(p.relative_to(root)) for p in views],
                    "segments": spans,
                }
            )
            offset += n
    packed.flush()
    stats = {"state": state.finish(), "action": action.finish()}
    (cache / "norm.json").write_text(json.dumps(stats, allow_nan=False))
    (cache / "episodes.json").write_text(json.dumps(rows))
    norms = cache / "norms"
    norms.mkdir()
    state_norm = {
        "meta": {"state_layout": "unitree_g1_household_state44_v1"},
        "by_robot": {"unitree_g1": stats["state"]},
    }
    (norms / "state44_train_only.json").write_text(json.dumps(state_norm))
    (norms / "action48_train_only.json").write_text(json.dumps(stats["action"]))
    return counts


class G1Windows:
    """Decode a single task window from the shared numeric cache and source MP4s."""

    def __init__(self, root, data, cache):
        from humaniom.data.sampling import ShapeBucket

        self.video = VideoFrames(root)
        self.geometry = data["image_geometry"]
        self.sizes = data["camera_hw"]
        self.sources = data["sources"]
        raw = (cache / "episodes.json").read_bytes()
        self.dataset_plan_digest = hashlib.sha256(raw).hexdigest()
        self.rows = json.loads(raw)
        self.starts = np.array([r["offset"] for r in self.rows])
        self.packed = np.load(cache / "trajectories.npy", mmap_mode="r", allow_pickle=False)
        stats = json.loads((cache / "norm.json").read_text())
        self.stats = {
            k: (np.array(v["mean"], np.float32), np.array(v["std"], np.float32)) for k, v in stats.items()
        }
        self.shape_buckets = []
        offset = 0
        for i, name in enumerate(sorted(self.sources)):
            count = sum(r["n"] for r in self.rows if r["dataset"] == name)
            indices = offset + np.flatnonzero(eligible_anchors(self.packed[offset : offset + count]))
            self.shape_buckets.append(ShapeBucket(name, "G1", name, i, indices, *self.geometry["canvas_hw"]))
            offset += count
        if offset != len(self.packed):
            raise ValueError("G1 training cache differs from the selected camera groups")

    def __len__(self):
        return sum(bucket.sample_count for bucket in self.shape_buckets)

    def _video(self, row, t, end, episode):
        import torch

        from humaniom.data.vision.image_geometry import resize_and_pad_frames

        keys = self.sources[row["dataset"]]
        times = t + np.arange(VIDEO_FRAMES) * VIDEO_STRIDE
        indices = times.clip(max=end - 1)
        available = episode["camera"][indices, : len(keys)]
        pad = torch.from_numpy((~available | (times >= end)[:, None]).T.copy())
        clips = []
        for i, path in enumerate(row["views"]):
            pixels = self.video.frames(path, indices.tolist())
            clip = (
                resize_and_pad_frames(
                    pixels,
                    source_hw=self.sizes[keys[i]],
                    canvas_hw=self.geometry["canvas_hw"],
                    scale_numerator=self.geometry["scale_numerator"],
                    scale_denominator=self.geometry["scale_denominator"],
                )
                .mul_(2)
                .sub_(1)
            )
            clip[~torch.from_numpy(available[:, i])] = 0
            clips.append(clip)
        current = torch.stack([clip[0] for clip in clips], dim=1)
        future = torch.cat([clip[1:] for clip in clips], dim=0).transpose(0, 1)
        ids = torch.tensor([CAMERAS[key][1] for key in keys])
        future_pad = pad[:, 1:].flatten()
        images = ((current.transpose(0, 1) + 1) * 127.5).round().clamp(0, 255).byte()
        return {
            "current_video": current,
            "current_video_is_pad": pad[:, 0],
            "current_view_indices": ids,
            "raw": list(reasoner_images(images)),
            "future_video": future,
            "future_view_indices": ids.repeat_interleave(VIDEO_FRAMES - 1),
            "future_video_is_pad": future_pad,
            "future_video_loss_mask": ~future_pad,
            "sparse_history_video": torch.empty(3, 0, *self.geometry["canvas_hw"]),
            "sparse_history_view_indices": ids[:0],
            "sparse_history_video_is_pad": future_pad[:0],
        }

    def __getitem__(self, route):
        import torch

        anchor = route.local_index
        row = self.rows[self.starts.searchsorted(anchor, "right") - 1]
        if row["dataset"] != route.repo_id:
            raise ValueError("G1 sample route crosses a camera group")
        t = anchor - row["offset"]
        _, end, prompt = next(s for s in row["segments"] if s[0] <= t < s[1])
        episode = self.packed[row["offset"] : row["offset"] + row["n"]]
        clip = episode[t : min(end, t + ACTION_STEPS)]
        action, mask = targets(clip["action"], clip["valid"])
        mean, std = self.stats["action"]
        future = torch.zeros(ACTION_STEPS, 48)
        valid = torch.zeros_like(future, dtype=torch.bool)
        future[: len(clip)] = torch.from_numpy(np.where(mask, (action - mean) / std, 0))
        valid[: len(clip)] = torch.from_numpy(mask)
        mean, std = self.stats["state"]
        state = torch.from_numpy((episode[t]["state"] - mean) / std)[None]
        return dict(
            task=prompt,
            robot_name=HUMANIOM_ROBOTS["G1"],
            source_id="G1",
            repo_id=row["dataset"],
            sample_valid=torch.tensor(route.sample_valid),
            state=state,
            state_dim_mask=torch.ones_like(state, dtype=torch.bool),
            state_token_mask=torch.ones(1, dtype=torch.bool),
            has_state=torch.tensor(True),
            future_actions=future,
            future_action_component_mask=valid,
            future_action_is_pad=torch.arange(ACTION_STEPS) >= len(clip),
            action_dim_mask=torch.ones(48, dtype=torch.bool),
            history_actions=torch.empty(0, 48),
            history_action_is_pad=torch.empty(0, dtype=torch.bool),
            action_fps=torch.tensor(float(ACTION_FPS)),
            video_fps=torch.tensor(float(VIDEO_FPS)),
            **self._video(row, t, end, episode),
        )
