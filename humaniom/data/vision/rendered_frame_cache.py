"""Read immutable source-scale training views prepared offline.

This cache replaces decode and deterministic resize only. Temporal sampling,
camera ordering, padding masks and model normalization remain owned by Wan.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from humaniom.utils.env import get_project_env

SCHEMA = "source_scale_float32_frame_cache_v1"
VIDEO_SCHEMA = "source_scale_video_cache_v1"
ENV = "HUMANIOM_RENDERED_FRAME_CACHE"


def digest_json(value):
    return hashlib.blake2s(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_identity(root, metadata_files=()):
    """Bind portable dataset metadata, including the frozen media inventory."""
    root = Path(root)
    names = {"info.json", "episodes.jsonl", *metadata_files}
    if any(not name or Path(name).name != name or name == ".." for name in names):
        raise ValueError("Expected source metadata filenames under meta/")
    return {name: hashlib.blake2s((root / "meta" / name).read_bytes()).hexdigest()
            for name in sorted(names) if (root / "meta" / name).is_file()}


def entry_key(repo_id, episode, geometry):
    return digest_json([str(repo_id), int(episode), geometry])


class RenderedFrameCache:
    def __init__(self, root, max_open=12, expected_schema=SCHEMA):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest.get("schema") != expected_schema or not self.manifest.get("complete"):
            raise ValueError("Rendered frame cache is incomplete or has an unknown schema")
        self.entries = self.manifest["entries"]
        self.metadata_files = ()
        self.validated = set()
        self.arrays = OrderedDict()
        self.max_open = max_open

    def _array(self, name, shape, dtype):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Rendered frame cache path escapes its root")
        if name not in self.arrays:
            value = np.load(path, mmap_mode="r", allow_pickle=False)
            if list(value.shape) != list(shape) or value.dtype != np.dtype(dtype):
                raise ValueError("Rendered frame cache shape or dtype mismatch")
            self.arrays[name] = value
        self.arrays.move_to_end(name)
        while len(self.arrays) > self.max_open:
            self.arrays.popitem(last=False)
        return self.arrays[name]

    def _request(self, dataset, episode, timestamps, geometry, target_size):
        if not geometry or list(target_size) != geometry["canvas_hw"]:
            raise ValueError("Rendered frame cache requires the exact source-scale geometry")
        if getattr(dataset, "image_transforms", None) is not None:
            raise ValueError("Rendered frame cache cannot bypass image augmentation")
        source = (str(dataset.root), str(dataset.repo_id))
        if source not in self.validated:
            expected = self.manifest["sources"][str(dataset.repo_id)]
            if source_identity(dataset.root, (*expected, *self.metadata_files)) != expected:
                raise ValueError("Rendered frame cache source identity changed")
            self.validated.add(source)
        key = entry_key(dataset.repo_id, episode, geometry)
        record = self.entries[key]
        if record["geometry"] != geometry or record["repo_id"] != str(dataset.repo_id):
            raise ValueError("Rendered frame cache entry identity mismatch")
        times = self._array(record["timestamps"], [record["frames"]], "float64")
        requested = np.asarray(timestamps, dtype=np.float64)
        ids = np.searchsorted(times, requested)
        if (ids >= len(times)).any() or not np.array_equal(times[ids], requested):
            raise ValueError("Rendered frame cache has no exact requested timestamps")
        return key, record, ids

    def query(self, dataset, episode, timestamps, keys, geometry, target_size):
        _, record, ids = self._request(dataset, episode, timestamps, geometry, target_size)
        output = {}
        for key in keys:
            row = record["cameras"][key]
            frames = self._array(row["path"], [record["frames"], 3, *target_size], "float32")
            # Advanced indexing copies only the requested clip; mmap stays read-only.
            output[key] = torch.from_numpy(frames[ids])
        return output


class RenderedVideoCache(RenderedFrameCache):
    """Read compact rendered views without changing timestamps or geometry."""

    def __init__(self, root, *, archive=None):
        super().__init__(root, expected_schema=VIDEO_SCHEMA)
        if not self.manifest.get("pixel_validation", {}).get("all_cpu_roundtrips_passed"):
            raise ValueError("Rendered video cache has no complete pixel validation")
        self.lz4 = None
        if archive is not None:
            from .lz4_frame_cache import open_lz4_cache

            self.metadata_files = archive.get("metadata_files", ())
            self.lz4 = open_lz4_cache(archive["root"], archive["schema"], archive.get("local_root"))
            local = archive.get("local_video_root")
            self.local_root = Path(local).resolve() if local else None
            self.readers = OrderedDict()
            return

        from humaniom.data.sources.lerobot.lazy.decode_process import get_shared_decode_process_client

        self.client = get_shared_decode_process_client(
            Path(__file__).parents[1] / "sources/lerobot/lazy/decode_worker.py",
            ipc_timeout_s=30.0,
        )

    def _video_path(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Rendered video path escapes its cache root")
        return path

    def query(self, dataset, episode, timestamps, keys, geometry, target_size):
        key, record, ids = self._request(dataset, episode, timestamps, geometry, target_size)
        if self.lz4 is not None:
            frames = self.lz4.query(key, record, ids, keys, target_size)
            if frames is not None:
                return frames
            return self._query_compact_video(record, ids, keys, target_size)
        backend = get_project_env("RENDERED_VIDEO_BACKEND", "decord").lower()
        if backend not in {"decord", "nvcodec"}:
            raise ValueError("Rendered video backend must be decord or nvcodec")
        result = {}
        for key in keys:
            row = record["cameras"][key]
            path = self._video_path(row["path"])
            response = self.client.decode({
                "cmd": "decode", "backend": backend, "video_path": str(path),
                "frame_indices": ids.tolist(), "num_threads": 1,
                "canvas_hw": list(target_size), "frames": record["frames"],
                "fps": row["stream"]["avg_frame_rate"],
                "time_base": row["stream"]["time_base"],
            }, timeout_s=60.0)
            if response.get("status") != "ok":
                raise RuntimeError("Rendered video decode failed: " + str(response.get("message")))
            value = self.client.response_tensor(response)
            if tuple(value.shape) != (len(ids), 3, *target_size):
                raise ValueError("Rendered video returned an unexpected frame shape")
            if value.dtype == torch.uint8:
                value = value.float() / 255.0
            elif value.dtype != torch.float32:
                raise ValueError("Rendered video returned an unexpected dtype")
            result[key] = value
        return result

    def _query_compact_video(self, record, indexes, keys, target_size):
        """Decode a verified compact video directly when its LZ4 entry is absent."""
        import decord

        selected = {}
        root = self.root.resolve(strict=True)
        for key in keys:
            video = self._video_path(record["cameras"][key]["path"])
            if self.local_root:
                candidate = (self.local_root / video.relative_to(root)).resolve()
                if not candidate.is_relative_to(self.local_root):
                    raise ValueError("Local video path escapes its cache root")
                if candidate.is_file():
                    video = candidate
            reader = self.readers.get(video)
            if reader is None:
                reader = decord.VideoReader(str(video), ctx=decord.cpu(0), num_threads=1)
                if len(reader) != record["frames"]:
                    raise ValueError("Compact reader frame count differs from its qualified manifest")
                self.readers[video] = reader
            self.readers.move_to_end(video)
            if len(self.readers) > 8:
                self.readers.popitem(last=False)
            rgb = reader.get_batch(indexes.tolist()).asnumpy()
            if tuple(rgb.shape) != (len(indexes), *target_size, 3):
                raise ValueError("Compact reader received frames outside the training canvas")
            selected[key] = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous().float() / 255.0
        return selected


def query_rendered_frames(dataset, episode, timestamps, keys, target_size):
    root = get_project_env("RENDERED_FRAME_CACHE")
    if not root:
        return None
    cache = getattr(dataset, "_rendered_frame_cache", None)
    if cache is None:
        manifest = json.loads((Path(root) / "manifest.json").read_text())
        if manifest.get("schema") == VIDEO_SCHEMA:
            archive = get_project_env("RENDERED_LZ4_CACHE")
            cache = RenderedVideoCache(root, archive=json.loads(archive) if archive else None)
        else:
            cache = RenderedFrameCache(root)
        dataset._rendered_frame_cache = cache
    elif cache.root != Path(root):
        raise ValueError("Rendered frame cache root changed during sampling")
    return cache.query(dataset, episode, timestamps, keys,
                       getattr(dataset, "image_geometry", None), target_size)
