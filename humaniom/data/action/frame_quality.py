"""Verify published source-frame quality masks for recorded hand joints."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from humaniom.data.path_aliases import resolve_portable_path


def _read(path):
    path = Path(resolve_portable_path(path))
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _check_field_width(name, width):
    if name.startswith("raw.") or name in ("motion.root_orient_aa", "motion.root_position_m"):
        return
    if name == "motion.body_pose_aa" and width == 23:
        return
    if name == "hand.local_rotation_aa" and width == 42:
        return
    if name.startswith("native."):
        _, side, field = name.split(".")
        if side in ("left", "right") and (
            (field == "joints" and width <= 7) or (field in ("position", "rotation", "gripper") and width == 1)
        ):
            return
    raise ValueError(f"Unsupported frame QC field or width: {name} ({width})")


@lru_cache(maxsize=16)
def _episode_source(root, metadata):
    from humaniom.data.sources.lerobot.store import LeRobotStore

    return LeRobotStore(root, metadata_files=metadata)


def _source_identity(row, episode, source_path, source_store=None):
    """Resolve pinned logical rows instead of treating a shared file as one episode."""
    view = row.get('source_view')
    if view is None:
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(source_path)
        explicit = 'frame_index' in parquet.schema_arrow.names
        table = parquet.read(columns=['timestamp'] + (['frame_index'] if explicit else []), use_threads=False)
        return (np.asarray(table['frame_index']) if explicit else np.arange(len(table)),
                np.asarray(table['timestamp'], dtype=np.float64), explicit)
    files = tuple(view.get('metadata_files') or ())
    if (view.get('format') != 'lerobot_episode_v1' or view.get('episode_index') != episode
            or not files):
        raise ValueError('Frame QC logical source view is incomplete or belongs to another episode')
    root=resolve_portable_path(view['root'])
    if source_store is None:
        source = _episode_source(root, files)
    else:
        if Path(source_store.root).resolve()!=Path(root).resolve():
            raise ValueError('Frame QC logical source reader belongs to another root')
        for relative in files:
            if not relative.startswith('meta/') or '..' in Path(relative).parts:
                raise ValueError('Frame QC logical metadata escapes its source')
            _read(Path(root)/relative)
        source=source_store
    if source.data_path(episode).resolve() != Path(source_path).resolve():
        raise ValueError('Frame QC logical episode starts in another source file')
    declared = {Path(resolve_portable_path(p)).resolve() for p in row.get('inputs', {})}
    if not {(source.root / p).resolve() for p in files}.issubset(declared):
        raise ValueError('Frame QC logical source metadata is not declared')
    arrays = source.read_episode(episode, ['frame_index', 'timestamp'])
    consumed = {Path(p).resolve() for p in source._episode_paths[episode]}
    if not consumed.issubset(declared | {Path(source_path).resolve()}):
        raise ValueError('Frame QC logical episode includes an unbound source file')
    return arrays['frame_index'], arrays['timestamp'], True


def component_dependencies(rules):
    """Compile optional QC-only dependency closure; absent labels are not failures."""
    graph = {i: set() for i in range(225)}
    if not isinstance(rules, list):
        raise ValueError('Frame QC component dependencies must be a list')
    for rule in rules:
        if not isinstance(rule, dict) or set(rule) != {'source_dims', 'target_dims'}:
            raise ValueError('Invalid frame QC component dependency')
        for values in rule.values():
            if (not isinstance(values, list) or not values or len(set(values)) != len(values)
                    or any(type(i) is not int or not 0 <= i < 225 for i in values)):
                raise ValueError('Invalid frame QC dependency dimensions')
        for source in rule['source_dims']:
            graph[source].update(rule['target_dims'])
    result, visiting = {}, set()
    def visit(source):
        if source in visiting:
            raise ValueError('Cyclic frame QC component dependencies')
        if source not in result:
            visiting.add(source)
            targets = {source}
            for target in graph[source]:
                targets.update(visit(target))
            visiting.remove(source)
            result[source] = targets
        return result[source]
    return {source: sorted(visit(source)) for source in graph}


class FrameQualityStore:
    def __init__(self, reference):
        self.index = json.loads(_read(reference['index']).read_bytes())
        if self.index.get('format') != 'source_frame_qc_v1' or not self.index.get('complete'):
            raise ValueError('Frame QC publication is incomplete or unsupported')
        if self.index.get('producer') != 'humanoid':
            raise ValueError('Scalar hand QC requires a reviewed raw-coordinate producer')
        component_dependencies(self.index.get('component_dependencies', []))

    @lru_cache(maxsize=2)
    def read(self, episode, source_path, frames, source_store=None):
        row = self.index['episodes'][str(episode)]
        if Path(source_path).resolve() != Path(resolve_portable_path(row['source'])).resolve() or row['frames'] != frames:
            raise ValueError('Frame QC source identity/length differs')
        _read(source_path)
        for path in row.get('inputs', {}):
            if Path(path).resolve() != Path(source_path).resolve():
                _read(path)
        report_path = _read(row['report'])
        report = json.loads(report_path.read_bytes())
        path = _read(row['mask'])
        source_ids, source_times, explicit_ids = _source_identity(row, episode, source_path, source_store)
        if not explicit_ids and 'source_frame_index_from_verified_row_order' not in report.get('notices', []):
            raise ValueError('Frame QC implicit row order lacks verified producer evidence')
        with np.load(path, allow_pickle=False) as masks:
            if (len(source_ids) != frames or not np.array_equal(source_ids, masks['source_frame_index'])
                    or not np.allclose(source_times, masks['source_time_sec'], rtol=0, atol=1e-6)):
                raise ValueError('Frame QC source frame/time alignment differs')
            for name in report['fields']:
                width = masks[name + '.invalid'].reshape(frames, -1).shape[1]
                _check_field_width(name, width)
                key = name + '.review_transition'
                if key in masks and masks[key].reshape(frames - 1, -1).shape[1] != width:
                    raise ValueError('Frame QC observation/edge channels differ')
            gaps = np.asarray(report.get('gap_transitions', []), dtype=int)
            if np.any(gaps < 0) or np.any(gaps >= frames - 1):
                raise ValueError('Invalid frame QC gap indices')

    def scalar_observations(self, episode, source_path, frames, source_store=None, *, unscored_shapes=()):
        """Expose verified raw-coordinate QC for absolute targets, without anchor dependence."""
        self.read(episode,source_path,frames,source_store)
        row=self.index['episodes'][str(episode)]
        report=json.loads(_read(row['report']).read_bytes())
        result={}
        with np.load(_read(row['mask']),allow_pickle=False) as masks:
            for name in report['fields']:
                if not name.startswith('raw.'):
                    continue
                invalid=np.asarray(masks[name+'.invalid']).reshape(frames,-1)
                edges=(np.asarray(masks[name+'.review_transition']).reshape(frames-1,-1)
                       if name+'.review_transition' in masks else np.zeros((frames-1,invalid.shape[1]),bool))
                if edges.shape!=(frames-1,invalid.shape[1]) or not np.isin(invalid,[0,1]).all() or not np.isin(edges,[0,1]).all():
                    raise ValueError('Scalar hand QC requires aligned binary coordinate masks')
                edges=edges.astype(bool,copy=True)
                edges[np.asarray(report.get('gap_transitions',[]),dtype=int)]=True
                result[name[4:]]=(~invalid.astype(bool),edges)
        for field,width in unscored_shapes:
            if field not in result:
                # A source-owned declaration distinguishes unscored encoders from invalid geometry.
                edges=np.zeros((frames-1,width),bool)
                edges[np.asarray(report.get('gap_transitions',[]),dtype=int)]=True
                result[field]=(np.ones((frames,width),bool),edges)
        return result


@lru_cache(maxsize=32)
def _store(index):
    return FrameQualityStore({'index': index})
