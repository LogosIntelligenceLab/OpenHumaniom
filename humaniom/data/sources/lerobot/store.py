"""Metadata-driven LeRobot episode tables, media ranges and prepared-file checks."""

from functools import cached_property, lru_cache
from fractions import Fraction
import json
import math
from pathlib import Path
from types import MappingProxyType

import numpy as np

from humaniom.data.storage.parquet import numeric_table, read_table_span, table_arrays


class LeRobotStore:
    """Read per-episode or shared tables through the same source storage contract.

    Metadata determines row ranges and media offsets. Source plugins declare
    whether a complete preparation receipt is required; no dataset selects a
    storage implementation. Shared numeric reads use the bounded worker cache.
    """

    def __init__(self, root, *, source_fps=None, require_receipt=False,
                 video_frame_index_key=None, timestamp_tolerance_s=1e-4,
                 metadata_files=None, video_metadata_path=None):
        import pyarrow as pa
        import pyarrow.dataset as ds

        self.root = Path(root)
        self.metadata_files = tuple(metadata_files or ())
        self.video_metadata_path = video_metadata_path
        bound_stamps = {}
        for relative in self.metadata_files:
            path = self.root / relative
            if (not relative.startswith('meta/') or not path.resolve().is_relative_to(self.root.resolve())
                    or not path.is_file()):
                raise ValueError(f'LeRobot source metadata path is invalid: {relative}')
            bound_stamps[path] = self._stamp(path)
        if video_metadata_path is not None and (
                video_frame_index_key is None or video_metadata_path not in self.metadata_files):
            raise ValueError('Episode video metadata requires a pinned index and explicit frame mapping')
        receipt_path = self.root / 'release_receipt.json'
        self.receipt = {}
        if require_receipt or receipt_path.exists():
            receipt_bytes = receipt_path.read_bytes()
            self.receipt = json.loads(receipt_bytes)
            if self.receipt.get('status') != 'complete':
                raise ValueError('Archive-backed LeRobot source requires a complete preparation receipt')
        info_path = self.root / 'meta/info.json'
        self._verify(info_path)
        self.info = json.loads(info_path.read_text())
        self.video_frame_index_key = video_frame_index_key
        self._media_rates = {}
        if video_frame_index_key is not None:
            if not isinstance(video_frame_index_key, str) or not video_frame_index_key:
                raise ValueError('Explicit video frame mapping requires a named scalar integer feature')
            feature = self.info.get('features', {}).get(video_frame_index_key, {})
            if feature.get('dtype') not in {'int32', 'int64'} or feature.get('shape') != [1]:
                raise ValueError('Explicit video frame mapping requires a declared scalar integer feature')
        self._source_fps_override = source_fps is not None
        self.fps = float(self.info['fps'] if source_fps is None else source_fps)
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError('LeRobot source FPS must be finite and positive')
        self.timestamp_tolerance_s = float(timestamp_tolerance_s)
        if (not np.isfinite(self.timestamp_tolerance_s) or self.timestamp_tolerance_s < 0
                or self.timestamp_tolerance_s != 1e-4 and self.timestamp_tolerance_s >= .5 / self.fps):
            raise ValueError('Explicit source timestamp tolerance must be below half a native frame')
        if self._source_fps_override:
            self.info['fps'] = self.fps
        direct = self.root / 'meta/episodes.jsonl'
        paths = sorted((self.root / 'meta/episodes').rglob('*.parquet'))
        if (self.root / 'meta/episodes.parquet').is_file():
            paths.append(self.root / 'meta/episodes.parquet')
        if direct.exists() and paths:
            raise ValueError('Ambiguous LeRobot episode metadata; publish one authoritative table')
        if direct.exists():
            paths = [direct]
            self._verify(direct)
            if self.metadata_files:
                self._metadata = _episode_metadata(str(direct.resolve()), self._stamp(direct))
            else:
                records = [json.loads(line) for line in direct.read_text().splitlines() if line.strip()]
                self._metadata = pa.Table.from_pylist(records)
        elif paths:
            for path in paths:
                self._verify(path)
            dataset = ds.dataset(paths, format='parquet')
            columns = [name for name in dataset.schema.names if not name.startswith('stats/')]
            self._metadata = dataset.to_table(columns=columns, use_threads=False)
        else:
            raise ValueError('Missing LeRobot episode metadata')
        if not (direct.exists() and self.metadata_files):
            self._metadata = self._metadata.sort_by('episode_index')
        self._episode_ids = self._metadata['episode_index'].combine_chunks().to_numpy()
        if len(np.unique(self._episode_ids)) != len(self._episode_ids):
            raise ValueError('Duplicate LeRobot episode identity')
        if 'tasks' not in self._metadata.column_names:
            self._metadata = self._metadata.append_column('tasks', pa.array([[]] * len(self._metadata)))
        ranges = {'dataset_from_index', 'dataset_to_index', 'data/chunk_index', 'data/file_index'}
        present = ranges & set(self._metadata.column_names)
        episode_files = ('{episode_index' in self.info.get('data_path', '')
            and str(self.info.get('codebase_version', '')).startswith('v2.')
            and present == {'dataset_from_index', 'dataset_to_index'})
        if present and present != ranges and not episode_files:
            raise ValueError('Incomplete LeRobot shared row-range metadata')
        self._shared_rows = present == ranges
        self._metadata_stamps = {path: self._stamp(path) for path in [info_path, *paths]}
        self._metadata_stamps.update(bound_stamps)
        self._data_stamps, self._episode_paths = {}, {}
        if self.receipt:
            self._metadata_stamps[receipt_path] = self._stamp(receipt_path)
        if self.receipt or self.metadata_files:
            if (len(self._metadata) != self.info['total_episodes']
                    or sum(self._metadata['length'].to_pylist()) != self.info['total_frames']):
                raise ValueError('Archive episode/frame metadata differs from the declared source')
            self.tasks

    @staticmethod
    def _stamp(path):
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns

    def _verify(self, path):
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError('Unsafe LeRobot repository path')
        if self.receipt:
            expected = self.receipt['files'].get(str(path.relative_to(self.root)))
            if expected is None or self._stamp(path) != (expected['fingerprint']['bytes'], expected['fingerprint']['mtime_ns']):
                raise ValueError(f'Prepared LeRobot file changed or was not published: {path}')

    def _check_metadata(self):
        if any(self._stamp(path) != stamp for path, stamp in self._metadata_stamps.items()):
            raise ValueError('LeRobot metadata or preparation receipt changed during reading')

    @cached_property
    def tasks(self):
        import pyarrow.parquet as pq

        path = self.root / 'meta/tasks.jsonl'
        if path.exists():
            self._verify(path)
            if self.metadata_files:
                self._metadata_stamps[path] = self._stamp(path)
                return _metadata_tasks(str(path.resolve()), self._stamp(path))
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        else:
            path = self.root / 'meta/tasks.parquet'
            self._verify(path)
            table = pq.read_table(path)
            text = 'task' if 'task' in table.column_names else '__index_level_0__'
            rows = [{'task_index': row['task_index'], 'task': row[text]} for row in table.select(['task_index', text]).to_pylist()]
        self._metadata_stamps[path] = self._stamp(path)
        result = {int(row['task_index']): str(row['task']) for row in rows}
        if len(result) != len(rows):
            raise ValueError('Duplicate LeRobot task index')
        return result

    def record(self, episode):
        episode = int(episode)
        position = int(np.searchsorted(self._episode_ids, episode))
        if position >= len(self._episode_ids) or self._episode_ids[position] != episode:
            raise KeyError(f'Unknown LeRobot episode: {episode}')
        row = self._metadata.slice(position, 1).to_pylist()[0]
        if self._shared_rows and int(row['dataset_to_index']) - int(row['dataset_from_index']) != int(row['length']):
            raise ValueError(f'Episode row range disagrees with length: {episode}')
        return row

    def episodes(self, selected=None):
        import pyarrow as pa
        import pyarrow.compute as pc

        self._check_metadata()
        columns = ['episode_index', 'length', 'tasks']
        if 'split_group' in self._metadata.column_names:
            columns.append('split_group')
        table = self._metadata.select(columns)
        if selected is not None:
            selected = list(map(int, selected))
            if not set(selected) <= set(map(int, self._episode_ids)):
                raise ValueError('Requested LeRobot episode identity is absent')
            table = table.filter(pc.is_in(table['episode_index'], value_set=pa.array(selected, type=table['episode_index'].type)))
        return table.to_pylist()

    @cached_property
    def data_files(self):
        return sorted((self.root / 'data').rglob('*.parquet'))

    def _path(self, template, row, *, camera=None):
        values = {'episode_index': int(row['episode_index']),
                  'episode_chunk': int(row['episode_index']) // int(self.info.get('chunks_size', 1000))}
        prefix = f'videos/{camera}/' if camera is not None else 'data/'
        values.update({name: int(row[prefix + name]) for name in ('chunk_index', 'file_index') if prefix + name in row})
        if camera is not None:
            values['video_key'] = camera
        path = self.root / template.format(**values)
        self._verify(path)
        return path

    def data_path(self, episode):
        return self._path(self.info['data_path'], self.record(episode))

    def check_episode(self, episode):
        self._check_metadata()
        self.data_path(episode)
        for path in self._episode_paths.get(int(episode), ()):
            if self._stamp(path) != self._data_stamps[path]:
                raise ValueError(f'Consumed LeRobot Parquet changed: {path}')

    def read_episode(self, episode, columns, *, start=0, stop=None):
        import pyarrow.dataset as ds
        import pyarrow.parquet as pq

        self.check_episode(episode)
        row = self.record(episode)
        stop = int(row['length']) if stop is None else int(stop)
        if not 0 <= start < stop <= int(row['length']):
            raise ValueError('Invalid episode-local row range')
        lower, upper = (start, stop) if self._shared_rows else (0, int(row['length']))
        begin = int(row['dataset_from_index']) + lower if self._shared_rows else lower
        end = begin + upper - lower
        required = list(dict.fromkeys([*columns, 'episode_index', 'frame_index', 'timestamp', *(['index'] if self._shared_rows else [])]))
        first = self.data_path(episode)
        paths = [first]
        if self._shared_rows:
            try:
                paths = self.data_files[self.data_files.index(first):]
            except ValueError as error:
                raise ValueError(f'Missing episode data file: {first}') from error

        def read(path):
            self._verify(path)
            stamp = self._stamp(path)
            if not self._shared_rows:
                table = pq.ParquetFile(path).read(columns=required, use_threads=False)
            elif 'language_persistent' in required:
                predicate = (ds.field('index') >= begin) & (ds.field('index') < end)
                table = ds.dataset(path, format='parquet').to_table(columns=required, filter=predicate, use_threads=False)
            else:
                table = numeric_table(path, required, stamp, row_range=(begin, end))
            if len(table):
                if path in self._data_stamps and self._data_stamps[path] != stamp:
                    raise ValueError(f'Consumed LeRobot Parquet changed: {path}')
                self._data_stamps[path] = stamp
            return table

        table, consumed = read_table_span(paths, length=upper-lower, read_table=read)
        arrays = self._numeric_arrays(table)
        for name in ('episode_index', 'frame_index', 'timestamp', *(['index'] if self._shared_rows else [])):
            values = arrays[name]
            if values.ndim == 2 and values.shape[1] == 1:
                arrays[name] = values[:, 0]
            elif values.ndim != 1:
                raise ValueError('LeRobot identity and time columns require one scalar per row')
        if (not np.all(arrays['episode_index'] == int(episode))
                or not np.array_equal(arrays['frame_index'], np.arange(lower, upper))
                or (self._shared_rows and not np.array_equal(arrays['index'], np.arange(begin, end)))):
            raise ValueError(f'Episode frame identity or row ordering mismatch: {episode}')
        times = self.observation_times(int(episode), arrays['timestamp'], arrays['frame_index'])
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError(f'Episode timestamps are nonfinite or nonincreasing: {episode}')
        self._validate_timestamps(times, lower, upper, episode)
        arrays['timestamp'] = times
        self._episode_paths[int(episode)] = tuple(set(self._episode_paths.get(int(episode), ())) | set(consumed))
        return {name: arrays[name] if self._shared_rows else arrays[name][start:stop] for name in columns}

    def _validate_timestamps(self, times, lower, upper, episode):
        """Require CFR unless a source explicitly owns a different clock contract."""
        relative_tolerance = 1e-6 if self.timestamp_tolerance_s == 1e-4 else 0.
        if not np.allclose(times, np.arange(lower, upper) / self.fps,
                           atol=self.timestamp_tolerance_s, rtol=relative_tolerance):
            raise ValueError(f'Episode timestamps differ from the declared CFR observation timeline: {episode}')

    @staticmethod
    def _numeric_arrays(table):
        """Keep strict conversion unless a source declares nullable observations."""
        return table_arrays(table)

    def observation_times(self, episode, native_times, frame_indices):
        """Use native time unless a source owns an explicit derived clock contract."""
        return native_times

    def video_request(self, episode, key, local_times):
        """Map native observation times to media ordinals with an exclusive end."""
        self._check_metadata()
        row = self.record(episode)
        times = np.asarray(local_times, dtype=np.float64)
        maximum = (int(row['length']) - 1) / self.fps
        if times.ndim != 1 or not np.isfinite(times).all() or np.any(times < -1e-7) or np.any(times > maximum + 1e-7):
            raise ValueError(f'Requested time is outside episode observation range: {episode}')
        if self.video_frame_index_key is not None:
            return self._mapped_video_request(episode, key, row, times)
        prefix = f'videos/{key}/'
        if self._shared_rows or prefix + 'from_timestamp' in row:
            begin, end = (float(row[prefix + field]) for field in ('from_timestamp', 'to_timestamp'))
            media_times = begin + times
            if np.any(media_times >= end - 1e-9):
                raise ValueError(f'Requested frame reaches exclusive media boundary: {episode}/{key}')
            feature = self.info['features'][key]
            video_info = feature.get('video_info') or feature.get('info') or {}
            fps = self.fps if self._source_fps_override else float(video_info.get('video.fps', self.fps))
        else:
            media_times, fps = times, self.fps
        path = self._path(self.info['video_path'], row, camera=key)
        return path, np.rint(media_times * fps).astype(np.int64)

    def media_fps(self, path):
        """Keep the decoder's native media clock separate from observation sampling."""
        if self.video_frame_index_key is None:
            return self.fps
        try:
            return self._media_rates[str(path)]
        except KeyError as error:
            raise ValueError('Mapped media path has not been registered by video_request') from error

    def _mapped_video_request(self, episode, key, row, times):
        feature = self.info['features'][key]
        video_info = feature.get('video_info') or feature.get('info') or {}
        raw_fps = video_info.get('video.fps')
        native_frames = None
        if self.video_metadata_path is not None:
            metadata_path = self.root / self.video_metadata_path
            table, identifiers = _episode_video_metadata(str(metadata_path.resolve()), self._stamp(metadata_path))
            position = int(np.searchsorted(identifiers, int(episode)))
            if position >= len(identifiers) or identifiers[position] != int(episode):
                raise ValueError(f'Episode is absent from pinned video metadata: {episode}')
            media = table.slice(position, 1).to_pylist()[0]
            expected_path = self.info['video_path'].format(
                episode_index=int(episode), episode_chunk=int(episode)//int(self.info.get('chunks_size', 1000)),
                video_key=key)
            if media['path'] != expected_path or int(media['native_frames']) < 1:
                raise ValueError(f'Episode video metadata path/frame count differs: {episode}/{key}')
            raw_fps = float(Fraction(media['native_fps']))
            native_frames = int(media['native_frames'])
        if isinstance(raw_fps, bool) or not isinstance(raw_fps, (int, float)) or not np.isfinite(raw_fps) or raw_fps <= 0:
            raise ValueError('Explicit frame mapping requires a finite positive native media FPS')
        fps = float(raw_fps)
        path = self._path(self.info['video_path'], row, camera=key)
        previous = self._media_rates.setdefault(str(path), fps)
        if previous != fps:
            raise ValueError('Conflicting native media FPS for the same video path')
        if not len(times):
            return path, np.empty(0, dtype=np.int64)
        requested = np.rint(times * self.fps).astype(np.int64)
        start, stop = int(requested.min()), int(requested.max()) + 1
        mapping = np.asarray(self.read_episode(episode, [self.video_frame_index_key], start=start, stop=stop)[self.video_frame_index_key])
        if mapping.ndim == 2 and mapping.shape[1] == 1:
            mapping = mapping[:, 0]
        if (mapping.ndim != 1 or not np.issubdtype(mapping.dtype, np.signedinteger)
                or np.any(mapping < 0) or np.any(mapping[1:] < mapping[:-1])):
            raise ValueError('Video frame mapping must contain nonnegative nondecreasing integer ordinals')
        if native_frames is not None and np.any(mapping >= native_frames):
            raise ValueError('Video frame mapping reaches outside the declared native media frames')
        prefix = f'videos/{key}/'
        if self._shared_rows or prefix + 'from_timestamp' in row:
            begin, end = (float(row[prefix + field]) for field in ('from_timestamp', 'to_timestamp'))
            if (not np.isfinite([begin, end]).all() or begin < 0 or end <= begin
                    or np.any(mapping / fps < begin - 1e-7) or np.any(mapping / fps >= end - 1e-9)):
                raise ValueError('Video frame mapping reaches outside the declared media boundary')
        return path, mapping[requested - start].astype(np.int64)


@lru_cache(maxsize=4)
def _episode_metadata(path, stamp):
    import pyarrow.json as paj

    return paj.read_json(path).sort_by('episode_index')


@lru_cache(maxsize=4)
def _metadata_tasks(path, stamp):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    tasks = {int(row['task_index']): str(row['task']) for row in rows}
    if len(tasks) != len(rows):
        raise ValueError('Duplicate LeRobot task index')
    return tasks


@lru_cache(maxsize=4)
def _episode_video_metadata(path, stamp):
    """Share the compact native-clock index across resolution routes in one worker."""
    import pyarrow as pa
    import pyarrow.json as paj

    schema = pa.schema([('episode_index', pa.int64()), ('path', pa.string()),
                        ('native_frames', pa.int64()), ('native_fps', pa.string())])
    table = paj.read_json(path, parse_options=paj.ParseOptions(
        explicit_schema=schema, unexpected_field_behavior='ignore')).sort_by('episode_index')
    identifiers = table['episode_index'].combine_chunks().to_numpy()
    if len(np.unique(identifiers)) != len(identifiers) or any(column.null_count for column in table.columns):
        raise ValueError('Episode video metadata requires unique identities and complete native clocks')
    return table, identifiers


@lru_cache(maxsize=8)
def _load_recording_clocks(path, stamp):
    raw = Path(path).read_bytes()
    value = json.loads(raw)
    if value.get('format') != 'humaniom.lerobot_episode_timebase.v1':
        raise ValueError('Unknown episode timebase format')
    table = value['fps_by_episode']
    if not table or any(str(int(key)) != key or isinstance(fps, bool)
            or not math.isfinite(float(fps)) or float(fps) <= 0 for key, fps in table.items()):
        raise ValueError('Episode timebase has invalid identities or recording rates')
    return Path(value['root']).resolve(), MappingProxyType({int(k):float(v) for k,v in table.items()})


def load_recording_fps_table(binding, root):
    path = Path(binding['path'])
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[4] / path
    stamp = path.stat()
    recorded_root, table = _load_recording_clocks(str(path), (stamp.st_size,stamp.st_mtime_ns,stamp.st_ctime_ns))
    if recorded_root != Path(root).resolve():
        raise ValueError('Episode timebase belongs to another source root')
    return table


def recording_fps(metadata, root, episode, default):
    binding = metadata.get('episode_timebase')
    if binding:
        table = load_recording_fps_table(binding, root)
        if int(episode) not in table:
            raise ValueError('Episode recording clock is absent from the pinned table')
        return table[int(episode)]
    return float(metadata.get('recording_fps', default))


def recording_view_episode_ids(metadata, root, available, requested=None):
    available = set(map(int, available))
    binding = metadata.get('episode_timebase')
    eligible = available
    if binding:
        table = load_recording_fps_table(binding, root)
        if not available <= table.keys() or metadata.get('recording_fps') is None:
            raise ValueError('Recording view requires complete episode clocks and an explicit FPS')
        eligible = {episode for episode in available if table[episode] == float(metadata['recording_fps'])}
    if requested is None:
        return sorted(eligible)
    selected = set(map(int, requested))
    if not selected <= eligible:
        raise ValueError('Requested episodes do not belong to the declared recording FPS view')
    return sorted(selected)


def resolve_local_episode_ids(cfg, repo_root, requested, *, require_receipt=False):
    """Resolve explicit episode identities against the source's recording view."""
    root = Path(cfg.root)
    root = (root if root.is_absolute() else repo_root / root) / cfg.repo_id
    meta = cfg.meta or {}
    store = LeRobotStore(root, source_fps=meta.get('recording_fps'), require_receipt=require_receipt,
                         video_frame_index_key=meta.get('video_frame_index_key'))
    return set(recording_view_episode_ids(meta, root, store._episode_ids, requested))
