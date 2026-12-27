"""Merge disjoint mean/std source pools and bind the final training artifact."""

import argparse
import json
from pathlib import Path

from tools.data.norm.moments import (
    ACTION_ANCHOR_POLICY, finalize_bilateral_action_stats, finalize_moments,
    merge_moments, write_state_norm, write_statistics,
)


def combine_shards(shards, *, expected_sources):
    """Reject incomplete, duplicated, changed, or numerically incompatible pools."""
    if not shards:
        raise ValueError("No statistics shards supplied")
    first = shards[0]
    sources = {}
    for shard in shards:
        if (shard.get("schema") != "humaniom.norm_moments.v1"
                or shard.get("kind") != first["kind"]
                or shard.get("interface") != first["interface"]):
            raise ValueError("Norm shard schema, kind, or numerical interface differs")
        for key, value in shard["sources"].items():
            if key in sources:
                raise ValueError(f"Duplicate norm source: {key}")
            if key not in expected_sources or value != expected_sources[key]:
                raise ValueError(f"Changed or unexpected norm source: {key}")
            sources[key] = value
    if sources != expected_sources:
        raise ValueError(f"Norm source coverage incomplete: {len(sources)}/{len(expected_sources)}")
    result = {"schema": first["schema"], "kind": first["kind"],
              "interface": first["interface"], "sources": sources,
              "moments": merge_moments(shard["moments"] for shard in shards)}
    for table in ("by_robot", "by_tag" if first["kind"] == "action" else "by_dataset"):
        keys = sorted({key for shard in shards for key in shard.get(table, {})})
        result[table] = {key: merge_moments(shard[table][key] for shard in shards if key in shard.get(table, {}))
                         for key in keys}
    return result


def state_sources(configs):
    """Identify the selected state inputs, not only a display name."""
    result = {cfg.repo_id: {"episodes": cfg.selection.episodes, "metadata": dict(cfg.meta or {}),
                           "root": str(cfg.root), "plugin": cfg.plugin,
                           "state_input_keys": list(cfg.state_input_keys or []),
                           "robot_name": cfg.robot_name} for cfg in configs}
    if len(result) != len(configs):
        raise ValueError("State norm requires unique source repo IDs")
    return result


def action_sources(inputs):
    """Bind each shard to actual episode/anchor membership and temporal targets."""
    from humaniom.data.resolved_plan import canonical_payload_digest

    data = inputs.data_config
    membership = {source["source_id"]: canonical_payload_digest(source)
                  for source in inputs.train_pool_identity["canonical_payload"]["sources"]}
    result = {}
    for source in data.dataset_plan.enabled_sources:
        profile = data.source_runtime_profiles.get(source.id)
        result[source.id] = {"manifest": source.manifest_path,
                             "sampling_anchor_policy": ACTION_ANCHOR_POLICY,
                             "membership_digest": membership[source.id],
                             "future_action_steps": int(profile.action.future_steps if profile else data.future_action_steps),
                             "target_action_fps": float(profile.action.target_fps if profile else data.target_action_fps)}
    return result


def _state_meta(shards, manifest):
    meta = dict(shards[0]["meta"])
    meta["manifest"] = str(manifest)
    for key in ("total_dataset_samples", "sampled_indices", "state_samples", "missing_state_samples"):
        meta[key] = sum(shard["meta"][key] for shard in shards)
    for key in ("state_input_key_counts", "repo_counts", "canonical_state_layout_counts"):
        merged = {}
        for shard in shards:
            for name, count in shard["meta"].get(key, {}).items():
                merged[name] = merged.get(name, 0) + count
        meta[key] = merged
    meta["state_input_keys"] = sorted(meta["state_input_key_counts"])
    meta["source_metadata"] = {key: value for shard in shards for key, value in shard["meta"].get("source_metadata", {}).items()}
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", nargs="+", required=True)
    owner = parser.add_mutually_exclusive_group(required=True)
    owner.add_argument("--training-config", help="Full action DatasetPlan, with the final train-pool identity")
    owner.add_argument("--state-manifest", help="Full unsplit state source pool measured by the shards")
    parser.add_argument("--out", required=True)
    parser.add_argument("--statistics-out")
    parser.add_argument("--share-bilateral", action="store_true",
                        help="Pool corresponding left/right action slots from raw moments; requires mean/std action statistics.")
    args = parser.parse_args()
    if args.share_bilateral and not args.training_config:
        parser.error("--share-bilateral requires --training-config")
    paths = [Path(path).resolve() for path in args.shards]
    outputs = [Path(args.out).resolve()] + ([Path(args.statistics_out).resolve()] if args.statistics_out else [])
    if len(set(paths)) != len(paths) or len(set(outputs)) != len(outputs) or set(paths) & set(outputs):
        raise ValueError("Input shards and output artifacts must use distinct paths")
    shards = [json.loads(path.read_text()) for path in paths]
    if args.training_config:
        from tools.data.norm.compute_norm_from_manifest import _prepare_dataset_plan_norm_inputs, _validate_norm_artifact_for_runtime
        from humaniom.data.action.normalization import bind_dataset_plan_norm_artifact, action_norm_runtime_artifact, _norm_policy_identity

        inputs = _prepare_dataset_plan_norm_inputs(args.training_config)
        data = inputs.data_config
        expected = action_sources(inputs)
        merged = combine_shards(shards, expected_sources=expected)
        if merged["kind"] != "action" or data.norm_method != "mean_std":
            raise ValueError("Action shard aggregation requires a mean_std training config")
        interface = merged["interface"]
        if interface["norm_policy"] != _norm_policy_identity(data)["canonical_payload"]:
            raise ValueError("Full action norm policy differs from the shard policy")
        for key, expected_value in (("future_action_steps", data.future_action_steps),
                                    ("target_action_fps", data.target_action_fps),
                                    ("clip_anchor_stride", data.clip_anchor_stride),
                                    ("action_layout", data.action_layout)):
            if interface[key] != expected_value:
                raise ValueError(f"Full action training interface differs: {key}")
        def action_stats(moments):
            return (finalize_bilateral_action_stats(moments, layout=data.action_layout)
                    if args.share_bilateral else finalize_moments(moments, kind="action"))

        result = {**action_stats(merged["moments"]),
                  **{key: interface[key] for key in ("action_layout", "joint_hand_representation", "joint_representation", "hand_representation")},
                  "meta": dict(shards[0]["meta"])}
        for table in ("by_robot", "by_tag"):
            result[table] = {key: action_stats(value) for key, value in merged[table].items()}
        result["meta"]["manifest"] = str(args.training_config)
        result["meta"].pop("bilateral_sharing", None)
        if args.share_bilateral:
            result["meta"]["bilateral_sharing"] = {
                "mode": "corresponding_layout_slots", "layout": data.action_layout,
                "groups": ["eef", "joint", "hand"], "variance_ddof": 1,
                "raw_moments_remain_unpooled": True,
            }
        result = bind_dataset_plan_norm_artifact(result, args=data, train_pool_identity=inputs.train_pool_identity)
        _validate_norm_artifact_for_runtime(result, args=data, train_pool_identity=inputs.train_pool_identity)
        result = action_norm_runtime_artifact(result)
    else:
        from tools.data.norm.compute_state_norm_from_manifest import _load_configs

        configs = _load_configs(args.state_manifest, [])
        merged = combine_shards(shards, expected_sources=state_sources(configs))
        if merged["kind"] != "state" or any(shard["meta"].get("split_json") for shard in shards):
            raise ValueError("State merge requires an explicitly selected unsplit state manifest")
        result = {"state": finalize_moments(merged["moments"], kind="state"),
                  "meta": _state_meta(shards, args.state_manifest)}
        for table in ("by_robot", "by_dataset"):
            result[table] = {key: finalize_moments(value, kind="state") for key, value in merged[table].items()}
    result["meta"]["statistics_shards"] = [str(path) for path in paths]
    if args.statistics_out:
        write_statistics(args.statistics_out, {**merged, "meta": result["meta"]})
    writer = write_state_norm if merged["kind"] == "state" else write_statistics
    writer(args.out, result)
    print(f"Merged {len(paths)} shards covering {len(merged['sources'])} sources into {args.out}")


if __name__ == "__main__":
    main()
