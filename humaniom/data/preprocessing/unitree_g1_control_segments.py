"""Validate complete G1 control-interval manifests against immutable source rows."""

from __future__ import annotations

import json
from pathlib import Path


CONTROL_SEGMENTS_SCHEMA = "unitree_g1_control_segments_v1"


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def require_complete_mcap_source_groups(controls, selected_source_ids):
    """Keep all exported visits of the same recording ID or original path together."""
    episodes = controls.get("episodes") if isinstance(controls, dict) else None
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("MCAP grouping requires a nonempty control episode list")
    sources, groups = set(), {"recording_id": {}, "mcap_path": {}}
    for episode in episodes:
        if not isinstance(episode, dict):
            raise ValueError("MCAP grouping requires control episode mappings")
        source = _integer(episode.get("source_episode_index"), "source_episode_index")
        if source in sources:
            raise ValueError("MCAP grouping requires unique source episode ids")
        sources.add(source)
        provenance = episode.get("provenance")
        if not isinstance(provenance, dict):
            raise ValueError("MCAP grouping requires source provenance")
        recording = provenance.get("recording_id")
        if not isinstance(recording, str) or not recording.strip() or recording != recording.strip():
            raise ValueError("MCAP grouping requires an explicit recording_id")
        path = provenance.get("mcap_path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("MCAP grouping requires a nonempty original mcap_path")
        for key, by_identity in groups.items():
            by_identity.setdefault(provenance[key], set()).add(source)
    if selected_source_ids is None:
        chosen = sources
    else:
        if isinstance(selected_source_ids, (str, bytes, dict)):
            raise ValueError("Selected source ids require an integer sequence")
        try:
            selected = list(selected_source_ids)
        except TypeError as error:
            raise ValueError("Selected source ids require an integer sequence") from error
        selected = [_integer(value, "selected source episode id") for value in selected]
        chosen = set(selected)
        if len(selected) != len(chosen):
            raise ValueError("Selected source ids contain duplicates")
    if not chosen or not chosen <= sources:
        raise ValueError("MCAP source selection is empty or references unknown source episodes")
    for key, by_identity in groups.items():
        for members in by_identity.values():
            if chosen.intersection(members) and not members <= chosen:
                raise ValueError(f"Selection splits MCAP {key} group {sorted(members)}; all visits must share a split")
    return sorted(chosen)


def _times(episode, key, count):
    values = episode.get(key)
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f"{key} must have exactly num_frames elements")
    for value in values:
        _integer(value, key)
    return values


def _validate_episode(episode, source, expected_index, frame_count):
    import pyarrow.parquet as pq

    if _integer(episode.get("source_episode_index"), "source_episode_index") != expected_index:
        raise ValueError("Source episodes must be ordered and cover every source episode exactly once")
    count = _integer(episode.get("num_frames"), "num_frames", 1)
    if count != frame_count:
        raise ValueError("Manifest num_frames does not match source episode metadata")
    paths = list((source / "data").glob(f"chunk-*/episode_{expected_index:06d}.parquet"))
    if len(paths) != 1:
        raise ValueError("Every source episode must resolve to exactly one Parquet file")
    path = paths[0]
    before = path.stat()
    table = pq.read_table(path, columns=["episode_index", "frame_index", "action"])
    if table.num_rows != count or table["episode_index"].to_pylist() != [expected_index] * count:
        raise ValueError("Source row count or episode identity does not match manifest")
    if table["frame_index"].to_pylist() != list(range(count)):
        raise ValueError("Source frame_index must cover a complete ordered episode")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Source Parquet changed during manifest validation")
    ticks = _times(episode, "raw_tick_ns", count)
    storage = _times(episode, "human_storage_ns", count)
    sample = _times(episode, "human_sample_ns", count)
    if any(after <= before for before, after in zip(ticks, ticks[1:])):
        raise ValueError("Raw ticks must be strictly increasing")
    if any(stamp > tick or tick - stamp > 200_000_000 for stamp, tick in zip(storage, ticks)):
        raise ValueError("Human storage time must precede each tick by at most 200 ms")
    if any(after < before for before, after in zip(storage, storage[1:])):
        raise ValueError("Human storage time must be nondecreasing")
    segments = episode.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("Each source episode requires at least one segment")
    cursor, previous_interval, previous_end = 0, -1, -1
    for index, segment in enumerate(segments):
        if (_integer(segment.get("segment_index"), "segment_index") != index
                or _integer(segment.get("start_frame"), "start_frame") != cursor):
            raise ValueError("Segments must be ordered, disjoint and cover every source frame exactly once")
        end = _integer(segment.get("end_frame"), "end_frame", cursor + 1)
        if end > count:
            raise ValueError("Segment extends past the source episode")
        interval = _integer(segment.get("raw_interval_index"), "raw_interval_index")
        start_ns = _integer(segment.get("raw_interval_start_ns"), "raw_interval_start_ns")
        end_ns = _integer(segment.get("raw_interval_end_ns"), "raw_interval_end_ns", start_ns + 1)
        if interval <= previous_interval or start_ns < previous_end:
            raise ValueError("Raw intervals must be disjoint and strictly ordered")
        if not start_ns <= ticks[cursor] <= ticks[end - 1] < end_ns:
            raise ValueError("Segment ticks lie outside their active raw interval")
        if segment.get("first_tick_ns") != ticks[cursor] or segment.get("last_tick_ns") != ticks[end - 1]:
            raise ValueError("Segment endpoint ticks do not match per-frame ticks")
        if any(value < start_ns for value in storage[cursor:end]):
            raise ValueError("Human samples must not carry across an inactive interval")
        if any(after < before for before, after in zip(sample[cursor:end], sample[cursor + 1:end])):
            raise ValueError("Human sample clock must not reset inside a segment")
        if any(after - before != round(1e9 / 30) for before, after in zip(ticks[cursor:end], ticks[cursor + 1:end])):
            raise ValueError("Ticks must remain uniform inside each segment")
        for key in ("fsm_state", "stream_id", "human_stream_id"):
            if not isinstance(segment.get(key), str) or not segment[key]:
                raise ValueError(f"Segment requires a nonempty {key}")
        cursor, previous_interval, previous_end = end, interval, end_ns
    if cursor != count:
        raise ValueError("Segments do not cover the end of the source episode")
    provenance = episode.get("provenance", {})
    schemas = provenance.get("decoded_schemas")
    if not isinstance(schemas, list) or not schemas:
        raise ValueError("MCAP embedded message schemas are required")
    for schema in schemas:
        if not isinstance(schema.get("name"), str) or not schema["name"]:
            raise ValueError("Embedded schema name is required")
    names = {value["name"] for value in schemas}
    required = {"robot_policy_deploy_msgs/msg/HumanMotion", "robot_policy_deploy_msgs/msg/RobotState"}
    if provenance.get("control_source") != "control_status":
        raise ValueError("Control eligibility requires the recorded ControlStatus stream")
    required.add("robot_policy_deploy_msgs/msg/ControlStatus")
    if not required <= names:
        raise ValueError("Recorded HumanMotion, RobotState and control schemas are required")
    if provenance.get("root_translation_max_abs_error") != 0.0:
        raise ValueError("Published root fields must exactly match the reconstructed raw source")
    width = len(table["action"][0].as_py())
    if width not in (103, 333) or provenance.get("matched_action_components") != f"all{width}" or provenance.get("action_max_abs_error") != 0.0:
        raise ValueError("Complete published HumanMotion must exactly match the reconstructed raw action")
    if width == 333 and provenance.get("hand_metadata_match") is not True:
        raise ValueError("Hand validity, source and timestamps must match the recorded HumanMotion")


def validate_control_segments(manifest, source: Path) -> dict:
    """Load a complete manifest and fail closed on stale source identity or gaps."""
    source = Path(source)
    if isinstance(manifest, (str, Path)):
        manifest = json.loads(Path(manifest).read_text())
    if not isinstance(manifest, dict) or manifest.get("schema") != CONTROL_SEGMENTS_SCHEMA:
        raise ValueError("Unsupported G1 control segmentation schema")
    if manifest.get("complete") is not True or manifest.get("source_modified") is not False:
        raise ValueError("Only complete manifests from unmodified source data may be consumed")
    if manifest.get("task") != source.name or manifest.get("fps") != 30:
        raise ValueError("Manifest task or FPS does not match the source contract")
    info = json.loads((source / "meta/info.json").read_text())
    if info.get("fps") != 30:
        raise ValueError("Published source FPS does not match the verified 30 Hz contract")
    rows = [json.loads(line) for line in (source / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != info["total_episodes"] or len(rows) != len(episodes):
        raise ValueError("Manifest must cover every published source episode")
    selection_path = source / "meta/unitree_g1_episode_selection.json"
    if selection_path.is_file():
        selection = json.loads(selection_path.read_text())
        if manifest.get("published_source_selection") != selection:
            raise ValueError("Published source selection provenance does not match the source")
        mapping = selection["episode_index_map"]
        if [row["episode_index"] for row in mapping] != list(range(len(episodes))):
            raise ValueError("Published selection must map every source episode exactly once")
        for episode, mapped in zip(episodes, mapping):
            if episode.get("provenance", {}).get("producer_output_episode") != mapped["source_episode_index"]:
                raise ValueError("Producer episode identity does not match the published selection")
    elif "published_source_selection" in manifest:
        raise ValueError("Manifest claims a source selection that is absent from the published source")
    for index, (episode, row) in enumerate(zip(episodes, rows)):
        if row.get("episode_index") != index:
            raise ValueError("Source episode metadata must be complete and ordered")
        _validate_episode(episode, source, index, row["length"])
    if sum(row["num_frames"] for row in episodes) != info["total_frames"]:
        raise ValueError("Manifest total frames do not match the source")
    return manifest
