"""Verify compact G1 WBC reference data and camera contracts."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from humaniom.contracts import unitree_g1_compact as compact
from humaniom.contracts.unitree_g1_pose import HANDS_LAYOUT, LAYOUT, contract as mimic_contract
from humaniom.data.action.unitree_g1_pose import relative_poses
from humaniom.data.action.unitree_g1_motion import motion_state
from humaniom.data.path_aliases import resolve_portable_path
from humaniom.data.preprocessing.unitree_g1_recordings import (
    inventory_entries, inventory, read_json, read_rows, selected_startup_alignment,
)


CAMERA_SCHEMA = "unitree_g1_camera_contract_v1"
LEFT = "observation.images.head_left"
RIGHT = "observation.images.head_right"
SLOTS = {LEFT: ("base", 0), RIGHT: ("head_right", 1),
         "observation.images.left_wrist_rgb": ("wrist_left", 64),
         "observation.images.right_wrist_rgb": ("wrist_right", 65)}


def camera_plan(info):
    """Split only confirmed 1856x800 stereo, without inventing missing eyes."""
    features = info["features"]
    head = next((key for key in features if key.startswith("observation.images.head")
                 and features[key]["dtype"] == "video"), None)
    if head is None:
        raise ValueError("A recorded head camera is required")
    height, width, channels = features[head]["shape"]
    if channels != 3 or (height, width) not in ((800, 1856), (800, 928), (224, 224)):
        raise ValueError("Unreviewed head image layout")
    stereo = width == 1856
    records = []
    for key, crop in [(LEFT, [0, 0, 928, 800] if stereo else None)] + (
            [(RIGHT, [928, 0, 928, 800])] if stereo else []):
        role, slot = SLOTS[key]
        records.append({"key": key, "role": role, "slot_id": slot, "source_key": head,
                        "crop_xywh": crop, "source_hw": [height, width],
                        "output_hw": [800, 928] if stereo else [height, width]})
    for key, feature in features.items():
        if feature["dtype"] != "video" or key == head:
            continue
        if key not in SLOTS:
            raise ValueError(f"Unreviewed camera identity: {key}")
        role, slot = SLOTS[key]
        records.append({"key": key, "role": role, "slot_id": slot, "source_key": key,
                        "crop_xywh": None, "source_hw": feature["shape"][:2],
                        "output_hw": feature["shape"][:2]})
    return {"schema": CAMERA_SCHEMA, "base_camera": LEFT,
            "source_head_layout": "stereo_left_right_packed" if stereo else "mono_left",
            "order": [record["key"] for record in records], "cameras": records,
            "image_statistics": "Source mono/wrist statistics retained; split-eye statistics unavailable and omitted."}


def _probe(path):
    result = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(path)], text=True)
    stream = json.loads(result)["streams"][0]
    rate = stream["avg_frame_rate"].split("/")
    return {"hw": [int(stream["height"]), int(stream["width"])],
            "frames": int(stream["nb_frames"]), "fps": int(rate[0]) / int(rate[1])}


SCHEMA = "unitree_g1_compact_wbc_v1"
MIMIC_BOUNDARIES = {
    "producer_intervals": "one_physical_episode_per_producer_contiguous_source_range",
    "exported_episode": "one_physical_episode_per_exported_episode_reviewed_seams",
}


def source_context(source):
    """Check the preserved compact ABI and its already-applied startup boundary."""
    source = Path(source)
    info = read_json(source / "meta/info.json")
    declared = read_json(source / "meta/unitree_g1_compact.json")["contract"]
    report = read_json(source / "meta/conversion_report.json")
    startup = read_json(source / "meta/unitree_g1_startup_alignment.json")
    if (declared["schema"] != compact.profile(report) or declared["action_layout"] != compact.LAYOUT
            or info["fps"] != 30 or report["schema"] not in compact.REPORT_SCHEMAS):
        raise ValueError("Compact reference provenance or native clock changed")
    for key, names in (("action", compact.ACTION_NAMES), ("observation.state", compact.STATE_NAMES)):
        feature = info["features"][key]
        if feature["shape"] != [len(names)] or feature["names"] != names or feature["dtype"] != "float32":
            raise ValueError("Compact physical feature names/order changed: " + key)

    startup = selected_startup_alignment(source, info, startup)
    if startup["frames"] != info["total_frames"] or len(startup["episodes"]) != info["total_episodes"]:
        raise ValueError("Compact startup frame inventory changed")
    if any(row["required_invalid_frames_after_trim"] for row in startup["episodes"]):
        raise ValueError("Prepared compact source contains declared missing/invalid required values")
    return info, report, startup


def physical_rows(table):
    """Return hardware-order targets and current body34 feedback, never future feedback."""
    actions = np.asarray(table["action"].to_pylist(), np.float32)
    states = np.asarray(table["observation.state"].to_pylist(), np.float32)
    if actions.shape != (len(table), 48) or states.shape != (len(table), 92):
        raise ValueError("Compact references require action48/state92")
    if not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError("Compact physical references must be finite")
    for quaternion in (actions[:, 32:36], states[:, 58:62]):
        if not np.allclose(np.linalg.norm(quaternion, axis=1), 1, rtol=0, atol=1e-3):
            raise ValueError("Compact physical root quaternions must be unit length")
    poses = np.concatenate((actions[:, 29:36], actions[:, :29]), axis=1)
    current = motion_state(states, "body64_revo2_12")[:, :34]
    return actions, states, poses, current


def episode_intervals(startup, *, split_contiguous):
    """Map producer source intervals to the published clock without dropping rows."""
    result = []
    for row in startup["episodes"]:
        ranges = row["source_frame_ranges"]
        if sum(last-first for first, last in ranges) != row["frames"]:
            raise ValueError("Compact producer intervals do not cover the published episode")
        groups = [last-first for first, last in ranges] if split_contiguous else [row["frames"]]
        cursor = 0
        for length in groups:
            result.append({"episode_index": len(result), "source_episode_index": row["episode_index"],
                "source_start_frame": cursor, "source_end_frame_exclusive": cursor+length,
                "recording_group": row["raw_episode"]})
            cursor += length
    return result


def require_compact_groups(labels, selected_source_ids):
    """Keep all producer exports from one original recording in one split."""
    selected = set(selected_source_ids)
    groups = {}
    available = set()
    for row in labels["segments"]:
        source = row["source_episode_index"]
        groups.setdefault(row["recording_group"], set()).add(source)
        available.add(source)
    if not selected or not selected <= available or any(selected & values and not values <= selected for values in groups.values()):
        raise ValueError("Compact selection splits or omits a recording identity")


def selected_camera_plan(info, video_keys=None):
    """Select recorded cameras without changing source rows or inventing views."""
    cameras = camera_plan(info)
    if video_keys is None:
        return cameras
    available = {row["key"] for row in cameras["cameras"]}
    if (not isinstance(video_keys, (list, tuple)) or not video_keys
            or any(not isinstance(key, str) for key in video_keys)
            or len(set(video_keys)) != len(video_keys)
            or not set(video_keys) <= available
            or cameras["base_camera"] not in video_keys):
        raise ValueError("Selected cameras require unique recorded keys including the base head camera")
    cameras["cameras"] = [row for row in cameras["cameras"] if row["key"] in video_keys]
    cameras["order"] = [row["key"] for row in cameras["cameras"]]
    return cameras


def audit_compact_wbc(root):
    """Check complete numeric lineage and video contracts; keep quality findings advisory."""
    root = Path(root)
    labels = read_json(root/"meta/compact_wbc_labels.json")
    if labels["schema"] != SCHEMA or labels["wbc"] != "mimiclite":
        raise ValueError("Unknown compact WBC publication schema")
    source = Path(resolve_portable_path(labels["source"]))
    if not source.exists() and source.parent.parent.name == "data":
        canonical = source.parent.parent / "unitree_g1" / source.name
        if canonical.is_dir() and not canonical.is_symlink():
            source = canonical
    ignored = {"meta/compact_wbc_labels.json", "meta/sonic_labels.json",
               "meta/mimiclite_labels.json", "meta/mimiclite_validation.json"}
    actual_inventory = [row for row in inventory(root) if row["path"] not in ignored]
    if actual_inventory != inventory_entries(labels["prepared_inventory"]):
        raise ValueError("Compact prepared data/metadata changed")
    if read_json(root/"meta/mimiclite_labels.json") != labels:
        raise ValueError("Compact WBC label declarations differ")
    if inventory(source) != inventory_entries(labels["source_inventory"]):
        raise ValueError("Compact source inventory changed")
    source_info, _, startup = source_context(source)
    expected_cameras = selected_camera_plan(source_info, labels.get("selected_video_keys"))
    info = read_json(root/"meta/info.json")
    actual_video_keys = {key for key, value in info["features"].items() if value["dtype"] == "video"}
    if (labels["camera_contract"] != expected_cameras
            or (labels.get("selected_video_keys") is not None
                and actual_video_keys != set(expected_cameras["order"]))
            or info["total_videos"] != len(labels["segments"])*len(expected_cameras["cameras"])):
        raise ValueError("Compact selected camera contract differs")
    policy = labels["mimiclite_boundary_policy"]
    if policy not in MIMIC_BOUNDARIES.values():
        raise ValueError("Unknown compact physical boundary policy")
    expected = episode_intervals(startup, split_contiguous=policy == MIMIC_BOUNDARIES["producer_intervals"])
    if len(expected) != len(labels["segments"]):
        raise ValueError("Compact segment count changed")
    info = read_json(root/"meta/info.json")
    rows = read_rows(root/"meta/episodes.jsonl")
    count = 0
    for segment, reference, episode in zip(labels["segments"], expected, rows):
        if any(segment[key] != value for key,value in reference.items()):
            raise ValueError("Compact segment boundary or source group changed")
        index, original = segment["episode_index"],segment["source_episode_index"]
        first,last = segment["source_start_frame"],segment["source_end_frame_exclusive"]
        source_path = source/source_info["data_path"].format(episode_index=original,episode_chunk=original//source_info["chunks_size"])
        old = pq.read_table(source_path).slice(first,last-first)
        table = pq.read_table(root/info["data_path"].format(episode_index=index,episode_chunk=index//info["chunks_size"]))
        actions,states,poses,current = physical_rows(old)
        for key,array in (("source.action",actions),("observation.wbc_state",states),("observation.state",current)):
            if not np.array_equal(np.asarray(table[key].to_pylist()),array):
                raise ValueError("Compact derived numeric lineage differs: "+key)
        for key in old.column_names:
            preserved = "source."+key if key in ("action","episode_index","frame_index","index","timestamp") else key
            if key == "observation.state":
                continue  # Numeric equality above covers the intentionally retyped state field.
            if not key.startswith("observation.images.") and not old[key].equals(table[preserved]):
                raise ValueError("Compact preserved source column differs: "+key)
        target = np.asarray(table["action"].to_pylist(),np.float32)
        width = labels["contract"]["action_dim"]
        if labels["contract"] != mimic_contract(HANDS_LAYOUT if width == 48 else LAYOUT):
            raise ValueError("Compact physical reference contract differs")
        if len(table) != last-first or episode["length"] != len(table) or target.shape != (len(table),width):
            raise ValueError("Compact physical episode/target width differs")
        if not np.isfinite(target).all() or not np.all(np.asarray(table["action.valid"].to_pylist()) == 1):
            raise ValueError("Compact target finiteness/validity differs")
        for key, values in (("episode_index", np.full(len(table),index)),
                            ("frame_index",np.arange(len(table))),
                            ("index",np.arange(count,count+len(table))),
                            ("timestamp",np.arange(len(table),dtype=np.float32)/30)):
            if not np.array_equal(np.asarray(table[key]),values):
                raise ValueError("Compact derived timeline differs: "+key)
        if not np.array_equal(target[:, :36],relative_poses(poses)):
            raise ValueError("Compact physical target mapping differs")
        if width == 48 and not np.array_equal(target[:, 36:], actions[:, 36:48]):
            raise ValueError("Compact physical hand targets differ")
        for camera in labels["camera_contract"]["cameras"]:
            path = root/info["video_path"].format(episode_index=index,episode_chunk=index//info["chunks_size"],video_key=camera["key"])
            if _probe(path) != {"hw":camera["output_hw"],"frames":len(table),"fps":30.0}:
                raise ValueError("Compact derived video contract differs")
        count += len(table)
    if count != labels["frames"] or count != source_info["total_frames"] or len(rows) != len(expected):
        raise ValueError("Compact full source coverage differs")
    return {"schema":"unitree_g1_mimiclite_validation_v1", "integrity_status":"passed",
        "training_qualification":"not_qualified", "frames":count,"episodes":len(rows),
        "source_episodes":source_info["total_episodes"],
        "findings":[{"kind":"producer_quality","counts":labels["quality_frame_counts"]},
                    {"kind":"recorded_reference_quality","semantics":"Preserved robot references; physical tracking and source units were not newly calibrated."}],
        "not_verified":["closed_loop_tracking","physical_robot_execution","all_video_pixels_independent_comparison"],
        "checks":["source_inventory","complete_source_columns_exact","recorded_current_state_mapping",
                  "physical_target_mapping","source_range_coverage","video_dimensions_frames_fps"]}
