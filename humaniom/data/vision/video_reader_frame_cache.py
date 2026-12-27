"""Consume immutable outputs of the original CPU video reader before augmentation."""
from collections import OrderedDict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from humaniom.utils.env import get_project_env

SCHEMA = 'humaniom.video_reader_uint8_cache.v1'
_CACHES = {}


class FrameCacheIntegrityError(ValueError):
    """A cache error must stop the sample, never trigger another data route."""
    fatal_data_integrity = True


def identity(path):
    """Bind immutable shared files without depending on a node's mount-device id."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise FrameCacheIntegrityError('Frame cache requires regular, contained files')
    s = path.stat()
    return [s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def digest(value):
    return hashlib.blake2s(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def cache_key(source, contract):
    return digest([str(Path(source).resolve()), contract])


class VideoReaderFrameCache:
    """Only published uint8 frames replace decoding, never transforms."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        config = self.root / 'settings.json'
        raw = config.read_bytes()
        self.settings = json.loads(raw)
        if self.settings['schema'] != SCHEMA or self.settings['decoder_version'] != importlib.metadata.version('video-reader-rs-next'):
            raise FrameCacheIntegrityError('CPU frame-cache decoder contract differs')
        self.config_stat = identity(config)
        self.sources = self.settings['sources']
        self.records = {}
        self.arrays = OrderedDict()
        self.local_root = str(get_project_env('VIDEO_READER_FRAME_CACHE_LOCAL_DIR', '') or '')
        self.hits = self.misses = 0

    def frames(self, source, indices, contract):
        if identity(self.root / 'settings.json') != self.config_stat:
            raise FrameCacheIntegrityError('CPU frame-cache settings changed after admission')
        source = str(Path(source).resolve())
        if contract != self.settings['contract']:
            raise FrameCacheIntegrityError('CPU frame-cache decode/resize/fallback parameters differ')
        if source not in self.sources:
            raise FrameCacheIntegrityError('CPU frame-cache request is outside the frozen RGB inventory')
        key = cache_key(source, contract)
        record_path = self.root / 'entries' / (key + '.json')
        if not record_path.exists():
            self.misses += 1
            return None
        record_stat = identity(record_path)
        if key not in self.records:
            row = json.loads(record_path.read_text())
            if self.settings.get('encoding', {}).get('codec') == 'zstd' and row.get('index_file') != key + '.index.npy':
                raise FrameCacheIntegrityError('Invalid cache index filename')
            if (row['schema'] != SCHEMA or row['source'] != source or row['contract'] != contract
                    or row['file'] != key + ('.rgb.zst' if self.settings.get('encoding', {}).get('codec') == 'zstd' else '.npy')
                    or not row['random_access_pixels_exact']):
                raise FrameCacheIntegrityError('CPU frame-cache publication has an invalid source/pixel proof')
            self.records[key] = (row, record_stat)
        row, accepted_stat = self.records[key]
        array_path = self.root / 'arrays' / row['file']
        if (record_stat != accepted_stat or identity(source) != row['source_stat']
                or identity(array_path) != row['array_stat']
                or array_path.stat().st_mode & 0o222 or record_path.stat().st_mode & 0o222):
            raise FrameCacheIntegrityError('An immutable frame-cache file or source changed')
        if self.settings.get('encoding', {}).get('codec') == 'zstd':
            if identity(self.root / 'arrays' / row['index_file']) != row['index_stat']:
                raise FrameCacheIntegrityError('Immutable CPU frame-cache index changed')
        if key not in self.arrays:
            if self.settings.get('encoding', {}).get('codec') == 'zstd':
                index_path = self.root / 'arrays' / row['index_file']
                if identity(index_path) != row['index_stat'] or index_path.stat().st_mode & 0o222:
                    raise FrameCacheIntegrityError('Immutable CPU frame-cache index changed')
                paths = self._local_paths(key, row, array_path, index_path)
                self.arrays[key] = ChunkedRGB(paths[0], paths[1], row['shape'], self.settings['encoding']['frames_per_chunk'])
            else:
                array = np.load(array_path, mmap_mode='r', allow_pickle=False)
                if array.dtype != np.uint8 or list(array.shape) != row['shape'] or array.ndim != 4 or array.shape[-1] != 3:
                    raise FrameCacheIntegrityError('CPU frame-cache tensor shape/dtype differs')
                self.arrays[key] = array
        self.arrays.move_to_end(key)
        while len(self.arrays) > 8:
            self.arrays.popitem(last=False)
        ids = np.asarray(indices, dtype=np.int64)
        if ids.ndim != 1 or not len(ids):
            raise FrameCacheIntegrityError('Frame indices must be a nonempty one-dimensional sequence')
        ids = np.clip(ids, 0, row['shape'][0] - 1)
        values = np.ascontiguousarray(self.arrays[key][ids].transpose(0, 3, 1, 2))
        self.hits += 1
        if self.hits == 1 or self.hits % 1000 == 0:
            print(f'[video-frame-cache] pid={os.getpid()} hit={self.hits} miss={self.misses} uint8_exact=true', flush=True)
        return torch.from_numpy(values)

    def _local_paths(self, key, row, array_path, index_path):
        """Stage only admitted derived bytes, with an immutable local receipt."""
        if not self.local_root:
            return array_path, index_path
        import fcntl
        local = Path(self.local_root).resolve()
        local.mkdir(parents=True, exist_ok=True)
        ready = local / (key + '.ready.json')
        paths = [local / array_path.name, local / index_path.name]
        if ready.is_file():
            receipt = json.loads(ready.read_text())
            if (receipt.get('sources') == [row['array_stat'], row['index_stat']] and len(receipt['stats']) == 2
                    and all(p.is_file() and identity(p) == expected for p, expected in zip(paths, receipt['stats']))):
                return paths
            raise FrameCacheIntegrityError('A qualified node-local cache file changed')
        lock = (local / (key + '.lock')).open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            return array_path, index_path
        capacity = (local / 'stage.lock').open('a')
        try:
            fcntl.flock(capacity, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            capacity.close()
            lock.close()
            return array_path, index_path
        try:
            requested_bytes = array_path.stat().st_size + index_path.stat().st_size
            free = shutil.disk_usage(local).free
            used = sum(p.stat().st_size for p in local.iterdir() if p.is_file())
            budget = min(512 * 1024**3, int(free * .25))
            if free < requested_bytes * 1.1 + 16 * 1024**3 or used + requested_bytes > budget:
                return array_path, index_path
            for source, target in zip((array_path, index_path), paths):
                temporary = target.with_name(target.name + f'.{os.getpid()}.partial')
                shutil.copyfile(source, temporary)
                if temporary.stat().st_size != source.stat().st_size:
                    raise FrameCacheIntegrityError('Incomplete node-local frame-cache copy')
                temporary.chmod(0o444)
                temporary.replace(target)
            temporary = ready.with_suffix('.pending')
            temporary.write_text(json.dumps(dict(sources=[row['array_stat'], row['index_stat']], stats=[identity(p) for p in paths])))
            temporary.chmod(0o444)
            temporary.replace(ready)
            return paths
        finally:
            capacity.close()
            lock.close()


class ChunkedRGB:
    """Random access to independently lossless-compressed native RGB blocks."""
    def __init__(self, path, index, shape, frames_per_chunk):
        import zstandard
        self.stream = Path(path).open('rb')
        self.pid = os.getpid()
        self.paths = [Path(path), Path(index)]
        self.path_stats = [identity(p) for p in self.paths]
        self.index = np.load(index, mmap_mode='r', allow_pickle=False)
        self.shape = tuple(shape)
        self.block_size = int(frames_per_chunk)
        if self.index.dtype != np.int64 or self.index.shape != ((shape[0] + self.block_size - 1) // self.block_size, 2):
            raise FrameCacheIntegrityError('Invalid lossless RGB block index')
        self.decoder = zstandard.ZstdDecompressor()
        self.blocks = OrderedDict()
        self.max_blocks = max(1, (128 * 1024**2) // (self.block_size * int(np.prod(shape[1:]))))

    def __getitem__(self, ids):
        if self.pid != os.getpid():
            self.stream.close()
            self.stream = self.paths[0].open('rb')
            self.pid = os.getpid()
            self.blocks.clear()
        if any(identity(p) != expected for p, expected in zip(self.paths, self.path_stats)):
            raise FrameCacheIntegrityError('An opened immutable RGB block file or index changed')
        result = []
        for value in ids:
            block, within = divmod(int(value), self.block_size)
            if block not in self.blocks:
                offset, length = map(int, self.index[block])
                self.stream.seek(offset)
                data = self.stream.read(length)
                count = min(self.block_size, self.shape[0] - block * self.block_size)
                expected = count * int(np.prod(self.shape[1:]))
                import zstandard
                try:
                    raw = self.decoder.decompress(data, max_output_size=expected)
                except zstandard.ZstdError as exc:
                    raise FrameCacheIntegrityError("Invalid lossless RGB block") from exc
                if len(raw) != expected:
                    raise FrameCacheIntegrityError('Lossless RGB block has the wrong decoded length')
                self.blocks[block] = np.frombuffer(raw, dtype=np.uint8).reshape(count, *self.shape[1:])
            self.blocks.move_to_end(block)
            result.append(self.blocks[block][within])
            while len(self.blocks) > self.max_blocks:
                self.blocks.popitem(last=False)
        return np.stack(result)

    def __del__(self):
        if hasattr(self, 'stream'):
            self.stream.close()


def cached_video_reader_frames(dataset, source, indices):
    root = str(get_project_env('VIDEO_READER_FRAME_CACHE', '') or '').strip()
    if not root:
        return None
    try:
        return _cached_video_reader_frames(dataset, source, indices, root)
    except FrameCacheIntegrityError:
        raise
    except Exception as exc:
        raise FrameCacheIntegrityError('Admitted CPU frame cache could not be read') from exc


def _cached_video_reader_frames(dataset, source, indices, root):
    if dataset._video_backend != 'video_reader':
        raise FrameCacheIntegrityError('This CPU cache only supports the original video_reader backend')
    signature = (os.getpid(), root)
    if signature not in _CACHES:
        _CACHES[signature] = VideoReaderFrameCache(root)
    contract = dict(backend='video_reader', height=dataset._decord_height,
                    width=dataset._decord_width,
                    resize_algo=str(get_project_env('LAZY_VIDEO_READER_RESIZE_ALGO', 'fast_bilinear') or ''),
                    with_fallback=dataset._video_reader_with_fallback,
                    num_threads=int(get_project_env('LAZY_VIDEO_READER_THREADS', '1') or 1),
                    oob_mode=str(get_project_env('LAZY_VIDEO_READER_OOB_MODE', '') or ''))
    return _CACHES[signature].frames(source, indices, contract)
