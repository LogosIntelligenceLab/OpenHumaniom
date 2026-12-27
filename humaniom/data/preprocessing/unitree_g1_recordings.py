"""Read G1 inventories and validate recording boundaries."""

import json
from pathlib import Path


SCHEMA = 'unitree_g1_original_recording_v1'


def require_training_boundaries(source):
    """Fail closed when a direct training loader cannot account for retained seams."""
    source = Path(source)
    path = source/'meta/unitree_g1_original_recordings.json'
    if not path.exists():
        return
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != SCHEMA:
        raise ValueError('Unknown original-recording boundary schema')
    raise ValueError('This native pool preserves original episode identities and documented gaps. '
                     'Prepare a discontinuity-aware training view before loading action/video chunks; '
                     'do not sample across gaps in unitree_g1_original_recordings.json.')


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines() if row.strip()]


def inventory_entries(records):
    """Compare the artifact path and size fields."""
    return [{"path": row["path"], "bytes": row["bytes"]} for row in records]


def inventory(root: Path) -> list[dict]:
    files = []
    for path in sorted(root.rglob("*")):
        if any(part in {".cache", "__pycache__"} for part in path.relative_to(root).parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Dataset links require explicit review: {path}")
        if not path.is_file():
            continue
        files.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size})
    return files



def selected_startup_alignment(source: Path, info: dict, startup: dict) -> dict:
    """Require exact alignment with the published recording identities."""
    rows = startup.get("episodes", [])
    episodes = read_rows(Path(source) / "meta/episodes.jsonl")
    count, frames = info["total_episodes"], info["total_frames"]
    if (len(episodes) != count or [row["episode_index"] for row in episodes] != list(range(count))
            or sum(row["length"] for row in episodes) != frames):
        raise ValueError("Published compact episode inventory differs")
    if (startup.get("frames") != frames or len(rows) != count or any(
            row.get("episode_index") != index or row.get("frames") != episode["length"]
            for index, (row, episode) in enumerate(zip(rows, episodes)))):
        raise ValueError("Compact startup inventory differs from the published episodes")
    return startup
