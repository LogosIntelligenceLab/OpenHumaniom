"""Resolve dataset-scoped robot statistics without changing robot identities."""

from collections.abc import Mapping
from pathlib import Path


def action_statistics(record):
    """Select the declared action block and reject ambiguous statistics."""
    if not isinstance(record, Mapping):
        raise ValueError("Expected a mapping of action statistics")
    action = record.get("action")
    stats = action if isinstance(action, Mapping) else record
    for block in (record, stats):
        unsupported = {"stats_by_robot", "norm_stats", "q01", "q99"}.intersection(block)
        if unsupported:
            raise ValueError(f"Unsupported action statistics fields: {sorted(unsupported)}")
    return stats


def effective_action_norm_scale(std):
    """Match LeRobot Normalize's MEAN_STD denominator, including its epsilon."""
    import torch

    scale = torch.as_tensor(std, dtype=torch.float32)
    scale = torch.where(scale.abs() <= 1e-8, torch.ones_like(scale), scale)
    return scale + 1e-8


def _manifest_binding(bindings, path):
    """Use the resolved source path, never a potentially ambiguous basename."""
    if not path.is_file():
        raise ValueError(f"Missing source manifest: {path}")
    value = bindings.get(path.as_posix())
    if path.is_relative_to(Path.cwd()):
        relative = bindings.get(path.relative_to(Path.cwd()).as_posix())
        if value and relative and value != relative:
            raise ValueError(f"Conflicting source manifest bindings: {path}")
        return value or relative
    return value


def scoped_robot_statistics(norm, *, robot_name, source_yaml):
    """Return a strict dataset/robot block, or None for a global or per-robot lookup."""
    grouping = norm.get('norm_grouping') or {}
    scope = grouping.get('scope')
    if scope not in ('dataset_robot', 'dataset_body_end_effector'):
        return None
    if not source_yaml or (scope == 'dataset_robot' and not robot_name):
        raise ValueError('Scoped normalization requires its bound source manifest')
    path = Path(source_yaml).resolve()
    if scope == 'dataset_body_end_effector':
        group = _manifest_binding(grouping.get('manifest_to_group') or {}, path)
        stats = (norm.get('by_dataset_body_end_effector') or {}).get(group)
        if not group or not isinstance(stats, dict):
            raise ValueError('Source manifest is not bound to the dataset/body/end-effector norm')
        return group, stats
    dataset_id = _manifest_binding(grouping.get('manifest_to_dataset') or {}, path)
    if not dataset_id:
        raise ValueError('Source manifest is not bound to this dataset/robot norm')
    statistics = (norm.get('by_dataset_robot') or {}).get(dataset_id, {}).get(robot_name)
    if not isinstance(statistics, dict):
        raise ValueError(f'Missing dataset/robot norm: {dataset_id}/{robot_name}')
    return dataset_id, statistics


def validate_scoped_robot_statistics(norm, *, dimension):
    """Check the complete scoped table, including entries not used by one worker."""
    grouping = norm.get('norm_grouping') or {}
    scope = grouping.get('scope')
    if scope not in ('dataset_robot', 'dataset_body_end_effector'):
        return
    import math

    if scope == 'dataset_body_end_effector':
        bindings = grouping.get('manifest_to_group')
        table = norm.get('by_dataset_body_end_effector')
        if isinstance(table, dict):
            table = {group: {group: stats} for group, stats in table.items()}
    else:
        bindings = grouping.get('manifest_to_dataset')
        table = norm.get('by_dataset_robot')
    if (not isinstance(bindings, dict) or not bindings or not isinstance(table, dict)
            or set(bindings.values()) != set(table)):
        raise ValueError('Scoped norm table and manifest bindings differ')
    for name in bindings:
        if not isinstance(name, str) or not name.strip() or '..' in Path(name).parts:
            raise ValueError('Scoped norm requires explicit manifest paths')
    for dataset, robots in table.items():
        if not isinstance(robots, dict) or not robots:
            raise ValueError(f'Empty dataset norm table: {dataset}')
        for robot, stats in robots.items():
            for key in ('mean', 'std'):
                values = stats.get(key) if isinstance(stats, dict) else None
                if (not isinstance(values, list) or len(values) != dimension
                        or any(not isinstance(v, (float, int)) or isinstance(v, bool)
                               or not math.isfinite(v) or (key == 'std' and v < 0) for v in values)):
                    raise ValueError(f'Invalid scoped norm {dataset}/{robot}/{key}')
