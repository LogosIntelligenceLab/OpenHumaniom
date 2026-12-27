"""Read indexed, lossless RGB frames from an LZ4 archive."""

import json
import mmap
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch


class Lz4FrameCache:
    def __init__(self, root, schema, local_root=None):
        self.root = Path(root).resolve(strict=True)
        self.local_root = Path(local_root).resolve() if local_root else None
        manifest = json.loads((self.root / "manifest.json").read_bytes())
        if manifest["schema"] != schema:
            raise ValueError("Unexpected LZ4 frame cache schema")
        self.entries = manifest["entries"]
        self.streams = OrderedDict()
        self.codec = pa.Codec("lz4_raw")

    def path(self, relative):
        resolved = (self.root / relative).resolve(strict=True)
        if not resolved.is_relative_to(self.root):
            raise ValueError("LZ4 cache entry escapes its root")
        if self.local_root:
            candidate = (self.local_root / relative).resolve()
            if not candidate.is_relative_to(self.local_root):
                raise ValueError("Local LZ4 cache entry escapes its root")
            if candidate.is_file():
                return candidate
        return resolved

    def query(self, key, record, indexes, cameras, size):
        if key not in self.entries:
            return None
        entry = self.entries[key]
        if (entry["geometry"] != record["geometry"] or entry["frames"] != record["frames"]
                or entry["source_files"] != record["files"]):
            raise ValueError("LZ4 frames do not match the rendered video record")
        return {
            name: self.frames(entry["cameras"][name], indexes, size, record["frames"]) for name in cameras
        }

    def frames(self, camera, indexes, size, frame_count):
        name = camera["blob"]
        stream = self.streams.get(name)
        if stream is None:
            offsets = np.load(self.path(camera["index"]), allow_pickle=False)
            if (offsets.dtype != np.uint64 or offsets.shape != (frame_count + 1,)
                    or offsets[0] != 0 or offsets[-1] != camera["bytes"]
                    or not np.all(offsets[1:] > offsets[:-1])):
                raise ValueError("Invalid LZ4 cache frame offsets")
            with self.path(name).open("rb") as file:
                blob = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
            if len(blob) != camera["bytes"]:
                blob.close()
                raise ValueError("LZ4 cache byte count changed")
            stream = (offsets, blob)
            self.streams[name] = stream
        self.streams.move_to_end(name)
        if len(self.streams) > 12:
            _, (_, stale) = self.streams.popitem(last=False)
            stale.close()
        offsets, blob = stream
        frame_size = size[0] * size[1] * 3
        frames = np.empty((len(indexes), *size, 3), dtype=np.uint8)
        for output, i in zip(frames, indexes, strict=True):
            packed = memoryview(blob)[int(offsets[i]) : int(offsets[i + 1])]
            data = self.codec.decompress(packed, frame_size)
            output.reshape(-1)[:] = np.frombuffer(data, dtype=np.uint8)
        return torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().float() / 255.0


@lru_cache(maxsize=1)
def open_lz4_cache(root, schema, local_root=None):
    """Share the archive index and bounded stream cache across datasets in a worker."""
    return Lz4FrameCache(root, schema, local_root)
