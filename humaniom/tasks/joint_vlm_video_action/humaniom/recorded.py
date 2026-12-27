from collections import OrderedDict
from functools import cached_property
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from humaniom.contracts.humaniom_robot_state import (
    ACTION_FPS, ACTION_STEPS, VIDEO_FPS, VIDEO_FRAMES, VIDEO_STRIDE, VIEW_IDS, global_instruction,
    reasoner_images, relative_targets,
)
from humaniom.contracts.robot_identity import HUMANIOM_ROBOTS
from humaniom.data.vision.video_reader_frame_cache import (
    SCHEMA, ChunkedRGB, FrameCacheIntegrityError, digest, identity,
)
from humaniom.utils.env import get_project_env, require_project_env


class RecordedFrames:
    """Read published lossless RGB blocks without mounting the recording host."""

    def __init__(self, root, data):
        self.config = root / data["files"]["rgb"]
        self.root = self.config.parent
        self.stamp = identity(self.config)
        raw = self.config.read_bytes()
        self.settings = json.loads(raw)
        if self.settings["schema"] != SCHEMA or self.settings["encoding"]["codec"] != "zstd":
            raise FrameCacheIntegrityError("Expected lossless humaniom RGB blocks")
        self.records = {}
        self.arrays = OrderedDict()
        local = get_project_env("LOCAL")
        self.local = Path(local) if local else None

    @cached_property
    def _published_keys(self):
        """Index older read-only bundles by their declared view without renaming any assets."""
        keys = {}
        for path in (self.root / "entries").glob("*.json"):
            identity(path)
            row = json.loads(path.read_bytes())
            if row["contract"] != self.settings["contract"]:
                continue
            view = row["source"]
            if view in keys:
                raise FrameCacheIntegrityError(f"Ambiguous RGB inventory for {view}")
            keys[view] = path.stem
        return keys

    def entry(self, view):
        # The original absolute filename is an opaque inventory ID, never a local path.
        if identity(self.config) != self.stamp:
            raise FrameCacheIntegrityError("humaniom RGB inventory changed")
        if view not in self.records:
            if view not in self.settings["sources"]:
                raise FrameCacheIntegrityError("humaniom view is outside the published RGB inventory")
            key = digest([view, self.settings["contract"]])
            path = self.root / "entries" / (key + ".json")
            if not path.exists():
                key = self._published_keys.get(view)
                if not key:
                    raise FrameCacheIntegrityError(f"Missing RGB entry for {view}")
                path = self.root / "entries" / (key + ".json")
            stamp = identity(path)
            row = json.loads(path.read_bytes())
            if (
                path.stat().st_mode & 0o222
                or row["schema"] != SCHEMA
                or row["source"] != view
                or row["contract"] != self.settings["contract"]
                or not row["random_access_pixels_exact"]
                or row["file"] != key + ".rgb.zst"
                or row["index_file"] != key + ".index.npy"
            ):
                raise FrameCacheIntegrityError(f"Invalid humaniom RGB record: {key}")
            self.records[view] = path, stamp, row
        path, stamp, row = self.records[view]
        if identity(path) != stamp:
            raise FrameCacheIntegrityError("humaniom RGB record changed")
        return row

    def frames(self, view, indices):
        row = self.entry(view)
        if view not in self.arrays:
            paths = [self.root / "arrays" / row[k] for k in ("file", "index_file")]
            if self.local is not None:
                local = [self.local / "arrays" / p.name for p in paths]
                if all(p.is_file() for p in local):
                    paths = local
            for path in paths:
                if path.stat().st_mode & 0o222:
                    raise FrameCacheIntegrityError(f"Writable humaniom RGB payload: {path.name}")
            self.arrays[view] = ChunkedRGB(*paths, row["shape"], self.settings["encoding"]["frames_per_chunk"])
        self.arrays.move_to_end(view)
        if len(self.arrays) > 8:
            self.arrays.popitem(last=False)
        ids = np.clip(indices, 0, row["shape"][0] - 1)
        return torch.from_numpy(self.arrays[view][ids].transpose(0, 3, 1, 2).copy())


class Recorded(torch.utils.data.Dataset):
    augmentation_roles = ("primary", "wrist", "wrist")

    def __init__(self, root, data):
        files = data["files"]
        self.size = data["shape"]["height"], data["shape"]["width"]
        if data["reader"] == "lerobot_v21":
            from humaniom.data.sources.lerobot.robot_v21 import VideoFrames

            self.cache = VideoFrames(root)
            root = Path(require_project_env("LOCAL"))
            files = dict(episodes="episodes.json", trajectories="trajectories.npy", norm="norm.json")
        else:
            self.cache = RecordedFrames(root, data)
        self.rows = json.loads((root / files["episodes"]).read_text())
        self.offset = np.array([r["offset"] for r in self.rows])
        self.norm_path = root / files["norm"]
        self.norm = json.loads(self.norm_path.read_text())
        self.data = np.load(root / files["trajectories"], mmap_mode="r", allow_pickle=False)

    def at(self, anchor):
        r = self.rows[int(self.offset.searchsorted(anchor, "right")) - 1]
        rob = r["robot"]
        t = anchor - r["offset"]
        start, end, inst = next(seg for seg in r["segments"] if seg[0] <= t < seg[1])
        n = min(ACTION_STEPS, end - t)
        s = self.data[anchor, 0].copy()
        a = relative_targets(s, self.data[anchor : anchor + n, 1])
        norm = self.norm[rob]
        mu = np.array(norm["mean"], np.float32)
        std = np.array(norm["std"], np.float32)
        valid = torch.tensor(norm["mask"], dtype=torch.bool)
        actions = torch.zeros(ACTION_STEPS, 58)
        actions[:n] = torch.from_numpy((a - mu[1]) / std[1])
        state = torch.from_numpy((s - mu[0]) / std[0])[None]
        ids = np.arange(VIDEO_FRAMES) * VIDEO_STRIDE + t
        pad = ids >= end
        idx = ids.clip(max=end - 1).tolist()
        frames = []
        if len(r["views"]) != len(VIEW_IDS):
            raise ValueError("Recorded camera count does not match the input layout")
        for view in r["views"]:
            x = self.cache.frames(view, idx)
            assert x.shape[:2] == (VIDEO_FRAMES, 3) and x.dtype == torch.uint8
            frames.append(x)
        prompt = global_instruction(inst)
        # Scene and both wrists in LTX. The processor uses left wrist, scene, right wrist.
        raw = [x[0] for x in frames]
        video = torch.stack(
            [
                F.interpolate(
                    x.float(), size=self.size, mode="bilinear", align_corners=False, antialias=True
                )
                for x in frames
            ]
        )
        video = video.div_(127.5).sub_(1.0)
        v = torch.tensor(VIEW_IDS, dtype=torch.long)
        pv = torch.from_numpy(pad[1:]).repeat(len(v))
        return dict(
            task=prompt,
            robot_name=HUMANIOM_ROBOTS[rob],
            repo_id=r["dataset"],
            source_id=rob,
            raw=list(reasoner_images(raw)),
            future_actions=actions,
            action_dim_mask=valid,
            future_action_is_pad=torch.arange(ACTION_STEPS) >= n,
            state=state,
            state_dim_mask=valid[None],
            state_token_mask=torch.ones(1, dtype=torch.bool),
            has_state=torch.tensor(True),
            current_video=video[:, 0].transpose(0, 1).contiguous(),
            current_view_indices=v,
            current_video_is_pad=torch.zeros(len(v), dtype=torch.bool),
            future_video=video[:, 1:].flatten(0, 1).transpose(0, 1).contiguous(),
            future_view_indices=v.repeat_interleave(VIDEO_FRAMES - 1),
            future_video_is_pad=pv,
            future_video_loss_mask=~pv,
            video_fps=torch.tensor(float(VIDEO_FPS)),
            action_fps=torch.tensor(float(ACTION_FPS)),
            history_actions=torch.empty(0, 58),
            history_action_is_pad=torch.zeros(0, dtype=torch.bool),
            sample_valid=torch.tensor(True),
            sparse_history_video=torch.empty(3, 0, *self.size),
            sparse_history_view_indices=v[:0],
            sparse_history_video_is_pad=pv[:0],
        )
