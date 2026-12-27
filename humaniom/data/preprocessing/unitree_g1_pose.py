"""Validate continuous G1 pose references and their recorded parents."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from humaniom.contracts.unitree_g1_pose import HANDS_LAYOUT, contract
from humaniom.data.action.unitree_g1_pose import relative_reference
from humaniom.data.preprocessing.unitree_g1_mimiclite_validation import (
    _check_stats, _check_video_correspondence, _require,
)
from humaniom.data.preprocessing.unitree_g1_recordings import inventory, inventory_entries, read_json, read_rows


FORMAT = "unitree_g1_continuous_pose48_v1"
REVIEWS = {"meta/mimiclite_labels.json", "meta/mimiclite_validation.json"}


def root_intervals(actions, *, max_step_m, max_angle_deg):
    """Keep all rows, cutting before excessive translation or geodesic rotation."""
    values = np.asarray(actions, np.float32)
    if (values.ndim != 2 or values.shape[1] not in (36, 48) or not len(values)
            or not np.isfinite(values).all() or not np.isfinite(max_step_m)
            or not np.isfinite(max_angle_deg) or max_step_m <= 0 or not 0 < max_angle_deg <= 180):
        raise ValueError("Root continuity requires finite physical poses and positive thresholds")
    q = values[:, 3:7].astype(np.float64)
    lengths = np.linalg.norm(q, axis=1, keepdims=True)
    if not np.allclose(lengths, 1, atol=1e-3, rtol=0):
        raise ValueError("Root continuity requires unit quaternions")
    q /= lengths
    distance = np.linalg.norm(np.diff(values[:, :3].astype(np.float64), axis=0), axis=1)
    angle = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0, 1)))
    cuts = np.flatnonzero((distance > max_step_m) | (angle > max_angle_deg)) + 1
    bounds = [0, *cuts.tolist(), len(values)]
    findings = [{"frame": int(i), "root_step_m": float(distance[i-1]),
                 "root_angle_deg": float(angle[i-1])} for i in cuts]
    return list(zip(bounds[:-1], bounds[1:])), findings


def pose48_rows(table):
    """Absent fingers are zero-filled storage with zero supervision validity."""
    pose = np.asarray(table["action"].to_pylist(), np.float32)
    valid = np.asarray(table["action.valid"].to_pylist(), np.float32)
    if (pose.shape != valid.shape or pose.shape[1] not in (36, 48)
            or not np.all(valid[:, :36] == 1) or not np.all((valid == 0) | (valid == 1))):
        raise ValueError("Physical body targets and binary validity are required")
    if pose.shape[1] == 36:
        pose = np.c_[pose, np.zeros((len(pose), 12), np.float32)]
        valid = np.c_[valid, np.zeros((len(pose), 12), np.float32)]
    return relative_reference(pose), valid


def _path(root, info, index, camera=None):
    params = dict(episode_index=index, episode_chunk=index // info["chunks_size"])
    return root / info["video_path" if camera else "data_path"].format(**params, video_key=camera)


def _camera(record):
    return dict(record, source_hw=record["output_hw"], source_key=record["key"], crop_xywh=None)


def _table(parent, first, last, index, offset):
    selected = parent.slice(first, last-first)
    poses, valid = pose48_rows(selected)
    columns = {key: selected[key] for key in selected.column_names}
    for key, values in (("action", poses), ("action.valid", valid)):
        columns[key] = pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1)), 48)
    for key, values in (("episode_index", np.full(len(selected), index)),
                        ("frame_index", np.arange(len(selected))),
                        ("index", np.arange(offset, offset+len(selected))),
                        ("timestamp", np.arange(len(selected), dtype=np.float32) / 30)):
        columns[key] = pa.array(values, type=selected[key].type)
    return pa.table(columns)


def _boundary_intervals(actions, policy):
    """Keep each control-only interval intact and split other intervals at root jumps."""
    mode = policy.get("mode", "threshold")
    if mode == "threshold":
        return root_intervals(actions, max_step_m=policy["max_step_m"], max_angle_deg=policy["max_angle_deg"])
    if mode != "control_only" or set(policy) != {"mode"}:
        raise ValueError("Unknown root boundary policy")
    values = np.asarray(actions, np.float32)
    if (values.ndim != 2 or values.shape[1] not in (36, 48) or not len(values)
            or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values[:, 3:7], axis=1), 1, atol=1e-3, rtol=0)):
        raise ValueError("Control intervals require finite physical poses and unit quaternions")
    return [(0, len(values))], []


def audit_pose(root, *, check_videos=False):
    """Verify immutable lineage, every target/mask, source coverage and new seams."""
    root = Path(root)
    labels = read_json(root / "meta/mimiclite_labels.json")
    _require(labels["labels_format"] == FORMAT and labels["contract"] == contract(HANDS_LAYOUT), "unknown pose view")
    parent = Path(labels["parent"])
    _require(inventory(parent) == inventory_entries(labels["parent_inventory"]), "pose parent changed")
    actual_inventory = [row for row in inventory(root) if row["path"] not in REVIEWS]
    _require(actual_inventory == inventory_entries(labels["prepared_inventory"]), "pose publication changed")
    info, parent_info = read_json(root / "meta/info.json"), read_json(parent / "meta/info.json")
    parent_labels = read_json(parent / "meta/mimiclite_labels.json")
    episodes, stats = read_rows(root / "meta/episodes.jsonl"), read_rows(root / "meta/episodes_stats.jsonl")
    _require(len(episodes) == len(stats) == len(labels["segments"]) == info["total_episodes"], "pose episode count differs")
    cursor, covered, hashes, short = 0, {}, {}, []
    for index, (segment, episode, stat) in enumerate(zip(labels["segments"], episodes, stats)):
        original = segment["parent_episode_index"]
        first, last = segment["parent_start_frame"], segment["parent_end_frame_exclusive"]
        old = pq.read_table(_path(parent, parent_info, original))
        table = pq.read_table(_path(root, info, index))
        _require(segment["episode_index"] == index and episode["length"] == last-first, "pose segment identity differs")
        _require(first == covered.get(original, 0), "pose coverage gap or overlap")
        covered[original] = last
        expected = _table(old, first, last, index, cursor)
        _require(table.equals(expected), "pose target, mask or preserved source field differs")
        source_segment = parent_labels["segments"][original]
        for key in ("source_episode_index", "recording_group"):
            if key in source_segment:
                _require(segment[key] == source_segment[key], "pose recording identity changed")
        _require(segment["source_start_frame"] == source_segment["source_start_frame"]+first
                 and segment["source_end_frame_exclusive"] == source_segment["source_start_frame"]+last, "pose source range differs")
        if labels["root_policy"].get("mode") == "control_only":
            _require(first == 0 and last == len(old) and not labels["root_cuts"],
                     "control-only pose changed a verified parent interval")
        _, cuts = _boundary_intervals(table["action"].to_pylist(), labels["root_policy"])
        _require(not cuts, "pose contains an unhandled root discontinuity")
        for key in ("action", "action.valid", "observation.state"):
            _check_stats(stat["stats"][key], np.asarray(table[key].to_pylist()), f"pose/{index}/{key}")
        if check_videos:
            for camera in labels["camera_contract"]["cameras"]:
                _check_video_correspondence(_path(parent, parent_info, original, camera["key"]),
                    _path(root, info, index, camera["key"]), _camera(camera), first, last, len(old), hashes)
        if len(table) < 48:
            short.append({"episode_index": index, "frames": len(table)})
        cursor += len(table)
    _require(covered == {row["episode_index"]: row["length"] for row in read_rows(parent / "meta/episodes.jsonl")}, "pose source coverage differs")
    _require(cursor == info["total_frames"] == parent_info["total_frames"] == labels["frames"], "pose frame count differs")
    review = labels["parent_review"]
    return dict(schema="unitree_g1_mimiclite_validation_v1", integrity_status="passed",
                training_qualification="not_qualified", frames=cursor, episodes=len(episodes),
                findings=review["findings"] + [{"kind": "root_boundaries", "cuts": labels["root_cuts"],
                    "policy": labels["root_policy"], "short_segments": short, "dropped_frames": 0}],
                not_verified=review["not_verified"],
                checks=["parent_and_publication_inventories", "exact_targets_masks_and_source_rows", "complete_recording_coverage",
                        "declared_boundary_policy", "segment_statistics", "video_correspondence_at_publication"])
