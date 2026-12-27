"""Audit the SIMPLE training pool and compute native action/state norms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import yaml


def read_episode(path):
    table = pq.ParquetFile(path).read(columns=['action', 'states'])
    action, state = (np.asarray(table[key].to_pylist(), np.float32) for key in ['action', 'states'])
    if action.shape != (len(table), 36) or state.shape != (len(table), 32):
        raise ValueError(f'Unexpected SIMPLE native dimensions: {path}')
    if not np.isfinite(action).all() or not np.isfinite(state).all():
        raise ValueError(f'Nonfinite SIMPLE values: {path}')
    return action, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('experiments/simple/data-simple16.yaml'))
    parser.add_argument('--output', type=Path, required=True, help='New directory for both norm files')
    args = parser.parse_args()
    print(json.dumps(compute_norm(args.root, args.manifest, args.output)))


@contextmanager
def staged_directories(parent, names):
    """Validate all requested outputs before publishing each complete directory."""
    targets = [parent / name for name in names]
    for target in targets:
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp)
        for target in targets:
            (stage / target.name).mkdir()
        yield stage
        for target in targets:
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            (stage / target.name).rename(target)


def compute_norm(root_dir: Path, manifest: Path, output: Path) -> dict:
    """Compute native, frame-weighted statistics for the supplied training sources."""
    with staged_directories(output.parent, [output.name]) as stage:
        stats = _write_norm(root_dir, manifest, stage / output.name)
    return dict(**stats, output=str(output))


def _write_norm(root_dir, manifest, output):
    sources = yaml.safe_load(manifest.read_text())['lerobot_datasets']
    chunks, evidence = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for source in sources:
            root = root_dir/source['repo_id']
            info = json.loads((root/'meta/info.json').read_text())
            paths = sorted((root/'data').rglob('*.parquet'))
            if info['fps'] != 50 or not paths or len(paths) != info['total_episodes']:
                raise ValueError(f'Unexpected SIMPLE count or clock: {root}')
            episodes = list(pool.map(read_episode, paths))
            frames = sum(len(action) for action, _ in episodes)
            if frames != info['total_frames']:
                raise ValueError(f"Parquet frame count mismatch for {root}: {frames} != {info['total_frames']}")
            chunks.extend(episodes)
            evidence.append(dict(repo_id=source['repo_id'], episodes=len(paths), frames=frames))
    for column, key in enumerate(['action', 'state']):
        values = np.concatenate([row[column] for row in chunks]).astype(np.float64)
        stats = {name: func(values, axis=0).tolist() for name, func in
                 [('mean', np.mean), ('min', np.min), ('max', np.max)]}
        stats['std'] = np.maximum(values.std(axis=0), 1e-6).tolist()
        stats['q_low'], stats['q_high'] = np.quantile(values, [.01, .99], axis=0).tolist()
        stats['count'] = len(values)
        stats['meta'] = dict(control_profile='simple_amo_absolute_36', action_frame_offset=0,
            target_action_fps=50, norm_method='mean_std', sources=evidence)
        if key == 'action':
            stats['action_layout'] = 'simple_36'
        (output/f'{key}.json').write_text(json.dumps(stats, indent=2))
    return dict(tasks=len(sources), episodes=len(chunks), frames=sum(row["frames"] for row in evidence))


if __name__ == '__main__':
    main()
