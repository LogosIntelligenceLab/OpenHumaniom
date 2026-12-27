"""Validate segmented Mimic Lite integrity and report advisory quality findings."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from numbers import Integral
from pathlib import Path
import subprocess
from xml.etree import ElementTree

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from humaniom.contracts.artifacts import artifact_digest
from humaniom.contracts.unitree_g1_pose import contract
from .unitree_g1_recordings import inventory, inventory_entries
from humaniom.contracts.unitree_g1_joints import REAL_JOINT_NAMES


LABELS_FORMAT = "unitree_g1_mimiclite_segments_v2"
STORAGE_FRAME = "segment_anchor_xy_yaw_relative_with_absolute_root_height"
VALIDATION_SCHEMA = "unitree_g1_mimiclite_validation_v1"
QUALIFICATION_SCHEMA = "unitree_g1_mimiclite_qualification_v1"
SOURCE_ACTION_SCHEMA = "unitree_g1_mimiclite_source_action_v1"
_REVIEW_FILES = {"meta/mimiclite_validation.json", "meta/mimiclite_qualification.json"}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _require(condition, message):
    if not condition:
        raise ValueError("Mimic Lite integrity: " + message)


def _inventory(root, *, exclude_reviews=False):
    return [row for row in inventory(root) if not exclude_reviews or row["path"] not in _REVIEW_FILES]


def _array(table, key, width=None):
    _require(key in table.column_names, f"missing parquet field {key}")
    values = np.asarray(table[key].to_pylist())
    _require(values.shape == ((len(table), width) if width else (len(table),)), f"shape differs for {key}")
    _require(np.isfinite(values).all(), f"nonfinite values in {key}")
    return values


def _arrow_type(table, key, expected, width=None):
    field_type = table.schema.field(key).type
    if width is None:
        _require(field_type == expected, f"Parquet scalar dtype differs: {key}")
    else:
        listed = (pa.types.is_fixed_size_list(field_type) or pa.types.is_list(field_type)
                  or pa.types.is_large_list(field_type))
        _require(listed and field_type.value_type == expected, f"Parquet list element dtype differs: {key}")
        _require(_array(table, key, width).shape == (len(table), width), f"Parquet list width differs: {key}")


def source_action_preservation(source_info):
    """Declare the lossless source payload independently from body36 control."""
    features = source_info["features"]
    _require("source.action" not in features, "source.action is reserved for the recorded HumanMotion payload")
    _require(features["action"].get("dtype") == "float32" and features["action"].get("shape") in ([103], [333]),
             "recorded HumanMotion action requires the complete float32[103] or float32[333] source feature")
    return {"schema": SOURCE_ACTION_SCHEMA, "source_column": "action", "stored_column": "source.action",
            "source_action_feature": features["action"],
            "hand_metadata_features": {key: value for key, value in features.items() if key.endswith(".hand_metadata")},
            "control_scope": "body_pose36_only", "hand_control": "not_implemented",
            "hand_retarget_targets": "not_published"}


def _source_action_contract(labels, info, source_info):
    metadata_features = {key: value for key, value in source_info["features"].items() if key.endswith(".hand_metadata")}
    published_metadata = {key: value for key, value in info["features"].items() if key.endswith(".hand_metadata")}
    _require(published_metadata == metadata_features, "preserved hand metadata features differ from the source")
    declaration = labels.get("source_action_preservation")
    _require(declaration is not None, "source.action preservation is undeclared")
    expected = source_action_preservation(source_info)
    _require(declaration == expected,
             "source action preservation provenance differs")
    _require(info["features"].get("source.action") == source_info["features"]["action"],
             "preserved source.action feature differs from the original action")
    return declaration


def _source_action_rows(table, original, declaration, source_info):
    """Compare complete original values, including masked fingers and int64 clocks."""
    metadata = {key for key in original.column_names if key.endswith(".hand_metadata")}
    declared_metadata = {key for key in source_info["features"] if key.endswith(".hand_metadata")}
    _require(metadata == declared_metadata, "source hand metadata columns and features differ")
    _require({key for key in table.column_names if key.endswith(".hand_metadata")} == metadata,
             "published hand metadata columns differ from the source")
    for key in metadata:
        feature = source_info["features"][key]
        shape = feature.get("shape")
        _require(feature.get("dtype") == "int64" and isinstance(shape, list) and len(shape) == 1
                 and type(shape[0]) is int and shape[0] > 0, f"recorded hand metadata feature requires int64 values: {key}")
        _arrow_type(original, key, pa.int64(), shape[0])
        _arrow_type(table, key, pa.int64(), shape[0])
        _require(key in table.column_names and table[key].type == original[key].type
                 and table[key].to_pylist() == original[key].to_pylist(), f"recorded hand metadata changed: {key}")
    _require(declaration is not None, "source.action requires preservation provenance")
    width = source_info["features"]["action"]["shape"][0]
    _require(width in (103, 333), "preserved HumanMotion action must contain all 103 or 333 components")
    _require("source.action" in table.column_names, "missing parquet field source.action")
    _arrow_type(original, "action", pa.float32(), width)
    _arrow_type(table, "source.action", pa.float32(), width)
    _require(table["source.action"].type == original["action"].type
             and table["source.action"].to_pylist() == original["action"].to_pylist(),
             "recorded complete HumanMotion source.action changed")


def _stats(values):
    values = np.asarray(values, np.float64)
    return {"min": values.min(0).tolist(), "max": values.max(0).tolist(),
            "mean": values.mean(0).tolist(), "std": values.std(0).tolist(), "count": [len(values)]}


def _check_stats(recorded, values, where):
    expected = _stats(values)
    _require(isinstance(recorded, dict) and set(expected) <= set(recorded), f"statistics missing at {where}")
    for key, value in expected.items():
        actual = np.asarray(recorded[key])
        _require(actual.shape == np.shape(value) and np.allclose(actual, value, rtol=1e-6, atol=1e-7),
                 f"statistics differ at {where}/{key}")


def _video(path, length, feature):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,nb_read_frames,r_frame_rate,avg_frame_rate,duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True)
    _require(not result.stderr.strip(), f"video decoding reported errors: {path}: {result.stderr.strip()}")
    streams = json.loads(result.stdout)["streams"]
    _require(len(streams) == 1, f"video stream missing: {path}")
    stream = streams[0]
    numerator, denominator = map(int, stream["r_frame_rate"].split("/"))
    average_num, average_den = map(int, stream["avg_frame_rate"].split("/"))
    _require(int(stream["nb_read_frames"]) == length and numerator / denominator == 30
             and average_num / average_den == 30 and abs(float(stream["duration"]) - length / 30) < 2e-6
             and [int(stream["height"]), int(stream["width"]), 3] == feature["shape"],
             f"video frame count, dimensions or FPS differ: {path}")


def _decoded_video_hashes(path, crop=None):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-filter_threads", "1",
               "-i", str(path), "-map", "0:v:0", "-an"]
    if crop is not None:
        x, y, width, height = crop
        command.extend(["-vf", f"crop={width}:{height}:{x}:{y}"])
    command.extend(["-vsync", "0", "-pix_fmt", "yuv420p", "-threads", "1", "-f", "framemd5", "-"])
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    _require(not result.stderr.strip(), f"video frame hashing reported errors: {path}: {result.stderr.strip()}")
    rows = [line.split(",") for line in result.stdout.splitlines() if line.strip() and not line.startswith("#")]
    _require(bool(rows) and all(len(row) == 6 for row in rows), f"decoded frame hashes are missing: {path}")
    return [(int(row[-2]), row[-1].strip()) for row in rows]


def _same_video_bytes(source_path, target_path):
    with Path(source_path).open("rb") as source, Path(target_path).open("rb") as target:
        while block := source.read(1024 * 1024):
            if target.read(len(block)) != block:
                return False
        return not target.read(1)


def _check_video_correspondence(source_path, target_path, record, first, last, source_length, cache):
    """Compare full copies byte for byte and decoded frames for segments and crops."""
    crop = record["crop_xywh"]
    if first == 0 and last == source_length and crop is None:
        _require(_same_video_bytes(source_path, target_path), f"uncropped full video copy differs: {target_path}")
        return
    cache_key = (str(source_path), tuple(crop) if crop is not None else None)
    if cache_key not in cache:
        cache[cache_key] = _decoded_video_hashes(source_path, crop)
        _require(len(cache[cache_key]) == source_length, f"decoded source video frame count differs: {source_path}")
    expected = cache[cache_key][first:last]
    actual = _decoded_video_hashes(target_path)
    _require(expected == actual, f"decoded video frames do not match the declared source range: {target_path}")


def _limits(root, labels):
    limits = labels["joint_limits"]
    relative = Path(limits["asset_path"])
    _require(not relative.is_absolute() and ".." not in relative.parts, "mechanical asset must be dataset-local")
    path = root / relative
    _require(limits["names"] == list(REAL_JOINT_NAMES), "mechanical joint order differs")
    _require(path.is_file() and artifact_digest(path) == limits["asset_sha256"], "mechanical asset missing or changed")
    provider_files = labels["retarget_provider"]["files"]
    provider_digest = hashlib.sha256(json.dumps(provider_files, sort_keys=True).encode()).hexdigest()
    _require(labels["retarget_provider"].get("sha256") == provider_digest, "retarget provider fingerprint differs")
    _require(any(record["sha256"] == limits["asset_sha256"] and record["path"] == limits["asset_provider_relative_path"]
                 for record in provider_files), "mechanical asset is not bound to the retarget provider")
    xml = ElementTree.parse(path).getroot()
    compiler = xml.find("compiler")
    _require(compiler is not None and compiler.get("angle") == "radian", "mechanical XML must declare radians")
    ranges = []
    for name in REAL_JOINT_NAMES:
        joints = xml.findall(f".//joint[@name='{name}']")
        _require(len(joints) == 1 and joints[0].get("range") is not None, f"explicit mechanical range missing: {name}")
        values = np.fromstring(joints[0].get("range"), sep=" ")
        _require(values.shape == (2,) and np.isfinite(values).all() and values[0] < values[1], f"invalid mechanical range: {name}")
        ranges.append(values)
    ranges = np.asarray(ranges)
    lower, upper = np.asarray(limits["lower"]), np.asarray(limits["upper"])
    _require(lower.shape == upper.shape == (29,)
             and np.array_equal(lower, ranges[:, 0]) and np.array_equal(upper, ranges[:, 1]),
             "declared mechanical limits differ from the asset")
    return lower, upper


def _episode_id(value, name):
    _require(isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)) and value >= 0,
             f"{name} must contain nonnegative integer episode ids, excluding booleans")
    return int(value)


def _episode_ids(values, name):
    _require(not isinstance(values, (str, bytes, dict)), f"{name} requires an episode id sequence")
    try:
        items = list(values)
    except TypeError as error:
        raise ValueError(f"Mimic Lite integrity: {name} requires an episode id sequence") from error
    items = [_episode_id(value, name) for value in items]
    _require(len(items) == len(set(items)), f"{name} contains duplicate episode ids")
    return items


def require_complete_source_groups(segments, selected):
    """Reject an episode selection that separates siblings from one recording."""
    groups = {}
    episode_ids = _episode_ids([segment["episode_index"] for segment in segments], "segment episode ids")
    for episode_id, segment in zip(episode_ids, segments):
        source = _episode_id(segment["source_episode_index"], "source episode ids")
        groups.setdefault(source, set()).add(episode_id)
    available = set().union(*groups.values()) if groups else set()
    chosen = available if selected is None else set(_episode_ids(selected, "selected episode ids"))
    _require(chosen <= available and bool(chosen), "episode selection is empty or references unknown segments")
    for source, members in groups.items():
        _require(not chosen.intersection(members) or members <= chosen,
                 f"selection splits source episode {source}; all sibling segments must share a split")
    return sorted(chosen)


def audit_prepared_mimiclite(root):
    """Verify every published row and asset without granting training acceptance."""
    from humaniom.data.action.unitree_g1_motion import motion_state
    from humaniom.data.preprocessing.unitree_g1_control_segments import validate_control_segments
    from humaniom.data.sources.lerobot.plugins.unitree_g1_camera import camera_view_ids

    root = Path(root).resolve()
    labels = _read(root / "meta/mimiclite_labels.json")
    if labels.get("labels_format") == "unitree_g1_continuous_pose48_v1":
        from humaniom.data.preprocessing.unitree_g1_pose import audit_pose

        return audit_pose(root)
    if labels.get("labels_format") == "unitree_g1_compact_mimiclite_v1":
        from humaniom.data.preprocessing.unitree_g1_compact_wbc import audit_compact_wbc

        return audit_compact_wbc(root)
    _require(labels.get("labels_format") == LABELS_FORMAT, "unsegmented or unknown labels; rebuild a v2 candidate")
    _require(labels.get("storage_frame") == STORAGE_FRAME and labels.get("contract") == contract(), "pose frame or frozen WBC identity differs")
    _require(labels.get("source_modified") is False and labels.get("execute") is True, "candidate publication provenance is incomplete")
    source = Path(labels["source"])
    _require(source.is_dir(), "immutable source is unavailable; relocate and re-audit explicitly")
    before = _inventory(root, exclude_reviews=True)
    source_inventory = _inventory(source)
    _require(source_inventory == inventory_entries(labels["source_inventory"]), "immutable source inventory changed")
    control_path = root / "meta/control_segments.json"
    controls = validate_control_segments(control_path, source)
    control_by_episode = {entry["source_episode_index"]: entry for entry in controls["episodes"]}
    info, source_info = _read(root / "meta/info.json"), _read(source / "meta/info.json")
    _require(float(info["fps"]) == float(source_info["fps"]) == 30, "native 30 Hz required")
    source_width = int(source_info["features"]["observation.state"]["shape"][0])
    action_width = int(source_info["features"]["action"]["shape"][0])
    _require((source_width, action_width) in ((72, 103), (92, 333)), "complete human reference source required")
    _require(labels["source_state_dim"] == source_width, "source feedback width differs from provenance")
    preserved_action = _source_action_contract(labels, info, source_info)
    widths = {"action": 36, "action.valid": 36, "observation.state": 34,
              "observation.wbc_state": source_width, "retarget.quality": 4}
    for key, width in widths.items():
        expected_dtype = "float64" if key == "retarget.quality" else "float32"
        _require(info["features"][key]["shape"] == [width] and info["features"][key]["dtype"] == expected_dtype,
                 f"feature contract differs: {key}")
    scalar_types = {"episode_index": pa.int64(), "frame_index": pa.int64(), "index": pa.int64(),
                    "timestamp": pa.float32()}
    for key, dtype in scalar_types.items():
        expected_dtype = "float32" if dtype == pa.float32() else "int64"
        _require(info["features"][key]["dtype"] == expected_dtype, f"scalar feature dtype differs: {key}")
    lower, upper = _limits(root, labels)
    episodes = _rows(root / "meta/episodes.jsonl")
    source_episodes = _rows(source / "meta/episodes.jsonl")
    _require(labels["source_episodes"] == len(source_episodes) == source_info["total_episodes"], "source episode inventory differs")
    stats_rows = _rows(root / "meta/episodes_stats.jsonl")
    segments = labels["segments"]
    _require(len(episodes) == len(segments) == len(stats_rows) == info["total_episodes"] == labels["episodes"], "episode inventory differs")
    _require([segment["episode_index"] for segment in segments] == list(range(len(segments))), "segment ids must be contiguous")
    _require([episode["episode_index"] for episode in episodes] == list(range(len(segments)))
             and [row["episode_index"] for row in stats_rows] == list(range(len(segments))), "episode/stat ids differ")
    cameras = {key: feature for key, feature in info["features"].items() if feature["dtype"] == "video"}
    _require(bool(cameras) and info["total_videos"] == len(cameras) * len(segments), "camera inventory differs")
    _require(_read(root / "meta/camera_contract.json") == labels["camera_contract"], "camera contract differs")
    camera_view_ids(root / "meta/camera_contract.json", list(cameras))
    camera_records = {record["key"]: record for record in labels["camera_contract"]["cameras"]}
    _require(set(camera_records) == set(cameras), "camera contract does not cover every video feature")
    _require(_rows(root / "meta/tasks.jsonl") == _rows(source / "meta/tasks.jsonl"), "task text changed")
    numeric = {key: [] for key in ("observation.state", "action", "action.valid")}
    findings, peak_steps, covered, completed, limit_hits = [], [], {}, 0, 0
    source_tables, source_video_hashes = {}, {}
    for episode, segment, stats in zip(episodes, segments, stats_rows):
        index, source_index = segment["episode_index"], segment["source_episode_index"]
        first, last = segment["source_start_frame"], segment["source_end_frame_exclusive"]
        length = last - first
        _require(type(first) is int and type(last) is int and 0 <= first < last and length == episode["length"], f"invalid segment range: {index}")
        for key in ("source_episode_index", "source_start_frame", "source_end_frame_exclusive"):
            _require(episode[key] == segment[key], f"episode provenance differs: {index}/{key}")
        control = control_by_episode[source_index]
        bounds = [(entry["start_frame"], entry["end_frame"]) for entry in control["segments"]]
        _require((first, last) in bounds, f"control segment differs: {index}")
        covered.setdefault(source_index, []).append((first, last))
        if source_index not in source_tables:
            params = {"episode_index": source_index, "episode_chunk": source_index // source_info["chunks_size"]}
            source_path = source / source_info["data_path"].format(**params)
            source_tables[source_index] = pq.read_table(source_path)
        original = source_tables[source_index].slice(first, length)
        params = {"episode_index": index, "episode_chunk": index // info["chunks_size"]}
        table = pq.read_table(root / info["data_path"].format(**params))
        _require(len(table) == length, f"parquet length differs: {index}")
        _source_action_rows(table, original, preserved_action, source_info)
        for key, dtype in scalar_types.items():
            _arrow_type(table, key, dtype)
        for key, expected in (("episode_index", np.full(length, index)), ("frame_index", np.arange(length)),
                              ("index", np.arange(completed, completed + length))):
            _require(np.array_equal(_array(table, key), expected), f"published index differs: {index}/{key}")
        _require(np.array_equal(_array(table, "timestamp"), np.arange(length, dtype=np.float32) / 30),
                 f"published timeline differs: {index}")
        for key in ("episode_index", "frame_index", "index", "timestamp"):
            _arrow_type(table, "source." + key, original.schema.field(key).type)
            _require(np.array_equal(_array(table, "source." + key), _array(original, key)), f"source provenance differs: {index}/{key}")
        for key in ("raw_tick_ns", "human_sample_ns", "human_storage_ns"):
            _arrow_type(table, "source." + key, pa.int64())
            _require(np.array_equal(_array(table, "source." + key), control[key][first:last]), f"raw clock provenance differs: {index}/{key}")
        values = {key: _array(table, key, width) for key, width in widths.items()}
        for key in widths:
            expected_type = pa.float64() if key == "retarget.quality" else pa.float32()
            _arrow_type(table, key, expected_type, widths[key])
        quaternion_offset = 61 if source_width == 72 else 58
        measured_quaternion = values["observation.wbc_state"][:, quaternion_offset:quaternion_offset + 4]
        _require(np.all(np.abs(np.linalg.norm(measured_quaternion, axis=1) - 1) <= 1e-3),
                 f"recorded feedback root quaternion must be unit length: {index}")
        _require(np.array_equal(values["observation.wbc_state"], _array(original, "observation.state", source_width)), f"measured feedback changed: {index}")
        expected_state = motion_state(values["observation.wbc_state"], "body64" if action_width == 103 else "body64_revo2_12")[:, :34]
        _require(np.array_equal(values["observation.state"], expected_state), f"measured state mapping differs: {index}")
        poses, quality = values["action"], values["retarget.quality"]
        _require(np.all(values["action.valid"] == 1), f"physical targets must all be valid: {index}")
        _require(np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1, rtol=0, atol=2e-6), f"root quaternion is not unit length: {index}")
        _require(np.all(np.sum(poses[1:, 3:7] * poses[:-1, 3:7], axis=1) >= 0), f"root quaternion signs are discontinuous: {index}")
        w, x, y, z = poses[0, 3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        _require(np.allclose(poses[0, :2], 0, rtol=0, atol=2e-6) and abs(yaw) < 2e-6, f"segment reference anchor differs: {index}")
        _require(np.all(poses[:, 7:] >= lower - 1e-6) and np.all(poses[:, 7:] <= upper + 1e-6), f"mechanical joint range violation: {index}")
        _require(np.all(quality >= 0) and np.all(np.isin(quality[:, 3], [0, 1])), f"invalid solver diagnostics: {index}")
        for key, value in values.items():
            _check_stats(stats["stats"].get(key), value, f"episode/{index}/{key}")
            if key in numeric:
                numeric[key].append(value)
        hits = int(quality[:, 3].sum())
        limit_hits += hits
        if hits:
            findings.append({"id": f"solver_limits:{index}", "kind": "solver_limit_proximity", "episode_index": index,
                             "frames": np.flatnonzero(quality[:, 3]).tolist(), "semantics": "Configured solver-limit proximity; not a mechanical range violation."})
        if length < 48:
            findings.append({"id": f"short_segment:{index}", "kind": "short_segment", "episode_index": index,
                             "frames": length, "semantics": "Retained; existing temporal padding and masks apply."})
        peak_steps.append({"episode_index": index, "root_step_max_m": float(np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1).max(initial=0)),
                           "joint_step_max_rad": float(np.abs(np.diff(poses[:, 7:], axis=0)).max(initial=0)),
                           "weighted_mixed_residual_max": float(quality[:, 0].max())})
        for key, feature in cameras.items():
            target_video = root / info["video_path"].format(**params, video_key=key)
            _video(target_video, length, feature)
            record = camera_records[key]
            original_params = {"episode_index": source_index, "episode_chunk": source_index // source_info["chunks_size"]}
            source_video = source / source_info["video_path"].format(**original_params, video_key=record["source_key"])
            _check_video_correspondence(source_video, target_video, record, first, last,
                                        len(source_tables[source_index]), source_video_hashes)
        completed += length
    for episode in source_episodes:
        index, cursor = episode["episode_index"], 0
        for first, last in sorted(covered.get(index, [])):
            _require(first == cursor, f"source coverage gap or duplication: {index}/{cursor}")
            cursor = last
        _require(cursor == episode["length"], f"source frames omitted: {index}")
    _require(set(covered) == {episode["episode_index"] for episode in source_episodes}, "source episode coverage differs")
    _require(completed == info["total_frames"] == source_info["total_frames"] == labels["frames"], "full frame coverage differs")
    diagnostics = labels["retarget_diagnostics"]
    _require(diagnostics["frames"] == completed and diagnostics["limit_hit_frames"] == limit_hits
             and diagnostics["residual_max"] == max(row["weighted_mixed_residual_max"] for row in peak_steps),
             "retarget diagnostic totals differ")
    global_stats = _read(root / "meta/stats.json")
    for key, values in numeric.items():
        _check_stats(global_stats.get(key), np.concatenate(values), f"global/{key}")
    _require(before == _inventory(root, exclude_reviews=True), "candidate changed during audit")
    _require(source_inventory == _inventory(source), "source changed during audit")
    findings.append({"id": "numerical_quality_review", "kind": "review_required",
                     "semantics": "Integrity does not establish retarget fidelity, entry transitions or closed-loop tracking quality."})
    report = {"schema": VALIDATION_SCHEMA, "integrity_status": "passed", "training_qualification": "not_qualified",
            "dataset_inventory": before,
            "frames": completed, "episodes": len(episodes), "source_episodes": len(source_episodes),
            "solver_limit_hit_frames": limit_hits, "segment_metrics": peak_steps, "findings": findings,
            "checks": ["source_and_candidate_inventories", "control_manifest_and_all_source_rows", "indices_and_timestamps",
                       "finite_complete_pose36", "unit_sign_continuous_root_quaternion", "segment_xy_yaw_anchor",
                       "mechanical_joint_ranges", "unit_measured_root_quaternion", "recorded_feedback_mapping", "episode_and_global_statistics",
                       "video_frame_count_dimensions_fps", "all_decoded_video_frames_match_source_range", "task_and_camera_metadata"],
            "not_verified": ["retarget_pose_fidelity", "safe_reference_entry_transition", "closed_loop_tracking_acceptance", "physical_robot_execution"]}
    report["source_action_preservation"] = preserved_action
    report["checks"].append("complete_source_action_and_all_hand_metadata_match_original")
    return report


def audit_with_local_cache(root, audit):
    """Opt-in cache for the compact format whose full dependency roots are known."""
    from humaniom.utils.env import get_project_env
    from .qualification_cache import singleflight_audit

    folder = get_project_env("DATA_AUDIT_CACHE")
    if not folder or os.name != "posix":
        return audit()
    root = Path(root)
    labels = json.loads((root / "meta/mimiclite_labels.json").read_text())
    if labels.get("labels_format") != "unitree_g1_compact_mimiclite_v1":
        return audit()
    from humaniom.data.path_aliases import resolve_portable_path

    source = Path(resolve_portable_path(labels["source"]))
    if not source.exists() and source.parent.parent.name == "data":
        canonical = source.parent.parent / "unitree_g1" / source.name
        if canonical.is_dir() and not canonical.is_symlink():
            source = canonical
    package = Path(__file__).resolve().parents[2]
    code = [[str(path.relative_to(package)), hashlib.blake2s(path.read_bytes()).hexdigest()]
            for path in sorted(package.rglob("*.py"))]
    return singleflight_audit(folder, [root, source], code, audit)


def require_training_qualification(root):
    """Check training integrity; the historical qualification status is advisory."""
    root = Path(root)
    labels = _read(root / "meta/mimiclite_labels.json")
    if labels.get("labels_format") == "unitree_g1_mimiclite_hands_v1":
        from .unitree_g1_mimiclite_hands import audit_mimiclite_hands

        audit = lambda: audit_mimiclite_hands(root)
    else:
        audit = lambda: audit_prepared_mimiclite(root)

    actual = audit_with_local_cache(root, audit)
    report_path = root / "meta/mimiclite_validation.json"
    _require(report_path.is_file() and _read(report_path) == actual, "validation report missing or stale")
    logging.getLogger(__name__).warning(
        "G1_DATA_QUALITY_ADVISORY: training may continue; dataset=%s review=%s",
        root, json.dumps({key: actual[key] for key in
                         ("training_qualification", "findings", "not_verified")}, sort_keys=True),
    )
    return dict(actual, training_allowed=True)
