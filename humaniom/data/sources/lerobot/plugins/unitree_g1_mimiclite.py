"""Mimic Lite physical-pose windows, independent from SONIC latent labels."""

import json

from humaniom.contracts.unitree_g1_joints import BODY_STATE_DIM, STATE_KEY
from humaniom.contracts.unitree_g1_pose import LAYOUT, HANDS_LAYOUT, contract
from humaniom.data.sources.lerobot.plugin import LeRobotSourcePlugin


def build_segment_boundary_report(segments, selected_episode_ids, action_chunk_size, *, split=None):
    """Describe eligible anchors and masked targets without filtering source rows."""
    horizon = int(action_chunk_size)
    if horizon <= 0:
        raise ValueError("Mimic Lite action chunk size must be positive")
    known = {int(segment["episode_index"]) for segment in segments}
    selected = known if selected_episode_ids is None else set(map(int, selected_episode_ids))
    if not selected or not selected <= known:
        raise ValueError("Boundary report requires known selected physical episodes")
    source_ends = {}
    for segment in segments:
        source = int(segment["source_episode_index"])
        source_ends[source] = max(source_ends.get(source, 0), int(segment["source_end_frame_exclusive"]))
    rows = []
    for segment in segments:
        index = int(segment["episode_index"])
        if index not in selected:
            continue
        source = int(segment["source_episode_index"])
        first, last = int(segment["source_start_frame"]), int(segment["source_end_frame_exclusive"])
        length = last - first
        if length <= 0:
            raise ValueError("Boundary report requires nonempty physical segments")
        padded = horizon * length - length * (length + 1) // 2 if length < horizon else horizon * (horizon - 1) // 2
        rows.append({"episode_index": index, "source_episode_index": source,
            "source_frame_interval": [first, last], "eligible_frame_anchors": length,
            "starts_at_control_seam": first > 0, "ends_at_control_seam": last < source_ends[source],
            "tail_anchors_with_masked_future": min(length, horizon - 1),
            "supervised_action_rows": horizon * length - padded, "masked_action_padding_rows": padded})
    return {"schema": "unitree_g1_segment_boundary_policy_v1", "action_chunk_size": horizon, "split": split,
        "physical_episode_semantics": "one_verified_continuous_control_segment",
        "selected_episode_ids": sorted(selected), "selected_source_episode_ids": sorted({row["source_episode_index"] for row in rows}),
        "selected_segments": len(rows), "min_segment_frames": min(row["eligible_frame_anchors"] for row in rows),
        "max_segment_frames": max(row["eligible_frame_anchors"] for row in rows),
        "eligible_frame_anchors": sum(row["eligible_frame_anchors"] for row in rows),
        "supervised_action_rows": sum(row["supervised_action_rows"] for row in rows),
        "masked_action_padding_rows": sum(row["masked_action_padding_rows"] for row in rows),
        "frame_anchors_excluded_by_boundary_policy": 0, "cross_segment_context": False,
        "cross_seam_action_targets_supervised": 0,
        "action_window": "current_and_forward_with_padded_rows_and_components_excluded_from_loss",
        "video_window": "same_physical_episode_only_with_padded_future_frames_excluded_from_loss",
        "history_window": "same_physical_episode_only_with_missing_history_marked_as_padding",
        "sample_error_policy": "raise_without_random_sample_replacement", "segments": rows}


def make_transform(layout=LAYOUT):
    import torch
    from humaniom.data.action.transforms import _annotate_action_transform
    from humaniom.data.action.unitree_g1_pose import relative_reference
    from humaniom.data.sources.lerobot.plugins.unitree_g1_wbc_action import build_unitree_g1_wbc_state

    def transform(item, **kwargs):
        if kwargs.get("do_flip", False) or item.get("_flip_aug", False):
            raise ValueError("Physical G1 references cannot be image-flipped")
        raw = torch.as_tensor(item["action"], dtype=torch.float32)
        pad = torch.as_tensor(item.get("action_is_pad", torch.zeros(len(raw))), device=raw.device, dtype=torch.bool)
        valid = torch.as_tensor(item["action.valid"], device=raw.device)
        width = contract(layout)["action_dim"]
        if (raw.ndim != 2 or raw.shape[1] != width or valid.shape != raw.shape
                or pad.shape != (len(raw),) or bool(pad.all()) or bool((pad[:-1] & ~pad[1:]).any())
                or not bool((valid[~pad, :36] == 1).all())
                or not bool(((valid == 0) | (valid == 1)).all())):
            raise ValueError("Mimic Lite requires complete body poses and binary component validity")
        result = torch.zeros_like(raw)
        result[~pad] = torch.from_numpy(relative_reference(raw[~pad].detach().cpu().numpy())).to(raw.device)
        component = (~pad[:, None]) & valid.bool()
        result = torch.where(component, result, 0)
        item.update(action=result, action_component_mask=component,
                    action_dim_mask=torch.ones(width, dtype=torch.bool, device=raw.device),
                    action_is_pad=pad, action_format=layout, action_delta_reference="relative",
                    action_reference_scope="anchor_xy_yaw_relative_with_absolute_root_height")
        if "observation.state" in item:
            build_unitree_g1_wbc_state(item)
        return item

    transform.state_transform = build_unitree_g1_wbc_state
    return _annotate_action_transform(transform, resamples_to_target_fps=False,
                                     required_state_keys=("observation.state",), action_frame_offset=0)


def load_dataset(ctx):
    from humaniom.data.sources.lerobot.lazy import LazyLeRobotDataset
    from humaniom.data.sources.lerobot.plugins.unitree_g1_camera import camera_view_ids, camera_image_geometry
    from humaniom.data.preprocessing.unitree_g1_control_segments import require_complete_mcap_source_groups
    from humaniom.data.preprocessing.unitree_g1_mimiclite_validation import (
        require_complete_source_groups, require_training_qualification,
    )

    cfg = ctx.data_config
    if (not ctx.lazy or cfg.flip_aug or cfg.filter_static_steps or ctx.keep_steps_path
            or ctx.action_layout not in (LAYOUT, HANDS_LAYOUT) or float(ctx.action_fps) != 30
            or float(cfg.selection.sample_fraction) != 1):
        raise ValueError("Mimic Lite requires contiguous lazy pose36 windows at native 30 Hz")
    if str(ctx.split).lower() in {"val", "validation", "eval", "test"} and cfg.selection.episodes is None:
        raise ValueError("Mimic Lite evaluation requires an explicit recording-group episode selection")
    require_training_qualification(ctx.data_path)
    report = json.loads((ctx.data_path / "meta/mimiclite_labels.json").read_text())
    info = json.loads((ctx.data_path / "meta/info.json").read_text())
    if report["contract"] != contract(ctx.action_layout) or float(info["fps"]) != 30:
        raise ValueError("Mimic Lite labels or frozen WBC identity changed")
    dimension = contract(ctx.action_layout)["action_dim"]
    for key, width in ((STATE_KEY, BODY_STATE_DIM), ("action", dimension), ("action.valid", dimension)):
        if info["features"][key]["shape"] != [width]:
            raise ValueError(f"Unexpected Mimic Lite feature: {key}")
    if (cfg.select_action_keys != ["action", "action.valid"]
            or cfg.select_state_keys != ["observation.state"]
            or cfg.state_input_keys != ["observation.state"]):
        raise ValueError("Mimic Lite requires explicit measured state and physical target validity")
    cameras = [key for key, value in info["features"].items() if value["dtype"] == "video"]
    geometry = camera_image_geometry(ctx, info, cameras)
    selected = require_complete_source_groups(report["segments"], cfg.selection.episodes)
    selected_set = set(selected)
    source_ids = sorted({segment["source_episode_index"] for segment in report["segments"]
                         if segment["episode_index"] in selected_set})
    if report.get("body_labels_format", report.get("labels_format")) == "unitree_g1_compact_mimiclite_v1":
        from humaniom.data.preprocessing.unitree_g1_compact_wbc import require_compact_groups

        require_compact_groups(report, source_ids)
    else:
        controls = json.loads((ctx.data_path / "meta/control_segments.json").read_text())
        require_complete_mcap_source_groups(controls, source_ids)
    transform = make_transform(ctx.action_layout)
    dataset = LazyLeRobotDataset(repo_id=cfg.repo_id, root=ctx.data_path,
        episodes=selected, image_transforms=ctx.image_transforms,
        chunk_size=ctx.chunk_size, select_video_keys=cfg.select_video_keys,
        select_state_keys=cfg.select_state_keys, select_action_keys=cfg.select_action_keys,
        split=ctx.split, weight=cfg.selection.weight, target_image_size=None,
        multi_text_training=bool(getattr(cfg, "multi_text_training", False)),
        video_backend=ctx.video_backend, action_transform=transform)
    dataset.state_transform = transform.state_transform
    dataset.image_geometry = geometry
    dataset._MAX_RETRIES = 0
    dataset.strict_sample_errors = True
    dataset.supports_indexed_lerobot = False
    dataset.get_view_id = camera_view_ids(ctx.data_path / "meta/camera_contract.json", cameras)
    camera_validity = (cfg.meta or {}).get("camera_window_validity")
    if camera_validity is not None:
        from humaniom.data.sources.lerobot.plugins.unitree_g1_camera_validity import CameraWindowValidity

        dataset.video_clip_transform = CameraWindowValidity(
            camera_validity, report,
            selected_view_ids={key: dataset.get_view_id(selected[0], key) for key in dataset.select_video_keys},
            recorded_camera_keys=cameras,
        )
    dataset.source_episode_groups = {int(segment["episode_index"]): int(segment["source_episode_index"])
                                     for segment in report["segments"]}
    dataset.segment_boundary_report = build_segment_boundary_report(report["segments"], selected, ctx.chunk_size, split=ctx.split)
    return dataset


PLUGIN = LeRobotSourcePlugin(name="unitree_g1_mimiclite", load_dataset=load_dataset, version=2,
                            strict_sample_errors=True, supports_indexed=False)
