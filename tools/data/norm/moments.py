"""Lossless float64 moment interchange for offline mean/std norm shards."""

import torch
import json
from pathlib import Path

ACTION_ANCHOR_POLICY = "source_global_train_clip_anchor_stride_v1"


def write_statistics(path, payload):
    """Atomically publish an operator-only raw-moment sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def write_state_norm(path, payload):
    """Keep runtime State statistics and bindings without embedding full inventories."""
    meta = dict(payload.get("meta") or {})
    pool = meta.get("train_pool")
    if isinstance(pool, dict) and "canonical_payload" in pool:
        if not isinstance(pool.get("digest"), str) or not pool["digest"].strip():
            raise ValueError("State train-pool inventory requires its digest before compaction")
        meta["train_pool"] = {key: value for key, value in pool.items() if key != "canonical_payload"}
    write_statistics(path, {**payload, "meta": meta})


def moment_payload(total, squares, counts, rows, minimum, maximum):
    """Serialize [dim] sufficient statistics; absent dimensions have no extrema."""
    values = [torch.as_tensor(value, dtype=torch.float64).cpu()
              for value in (total, squares, counts, minimum, maximum)]
    total, squares, counts, minimum, maximum = values
    if total.ndim != 1 or any(value.shape != total.shape for value in values):
        raise ValueError("Norm moment vectors must have equal one-dimensional shapes")
    if rows < 0 or int(rows) != rows or not torch.isfinite(counts).all():
        raise ValueError("Norm moment row and component counts must be finite nonnegative integers")
    if ((counts < 0) | (counts > rows) | (counts != counts.floor())).any():
        raise ValueError("Norm component counts cannot exceed accumulated rows")
    observed = counts > 0
    if (not torch.isfinite(total).all() or not torch.isfinite(squares).all()
            or not torch.isfinite(minimum[observed]).all() or not torch.isfinite(maximum[observed]).all()
            or (squares < 0).any() or (minimum[observed] > maximum[observed]).any()):
        raise ValueError("Observed norm moments must be finite with valid extrema")
    return {"sum": total.tolist(), "sumsq": squares.tolist(), "count_per_dim": counts.long().tolist(),
            "rows": int(rows), "min": minimum.masked_fill(~observed, 0).tolist(),
            "max": maximum.masked_fill(~observed, 0).tolist()}


def merge_moments(groups):
    """Combine disjoint samples; callers must separately verify source identity."""
    merged = None
    for group in groups:
        current = moment_payload(group["sum"], group["sumsq"], group["count_per_dim"], group["rows"],
                                 group["min"], group["max"])
        if merged is None:
            merged = current
            continue
        if len(merged["sum"]) != len(current["sum"]):
            raise ValueError("Cannot merge norm moments with different dimensions")
        a, b = (torch.tensor(value["count_per_dim"]) > 0 for value in (merged, current))
        def extrema(key, operation):
            left, right = (torch.tensor(value[key], dtype=torch.float64) for value in (merged, current))
            return torch.where(a & b, operation(left, right), torch.where(a, left, right))
        merged = moment_payload(
            torch.tensor(merged["sum"], dtype=torch.float64) + torch.tensor(current["sum"], dtype=torch.float64),
            torch.tensor(merged["sumsq"], dtype=torch.float64) + torch.tensor(current["sumsq"], dtype=torch.float64),
            torch.tensor(merged["count_per_dim"]) + torch.tensor(current["count_per_dim"]),
            merged["rows"] + current["rows"], extrema("min", torch.minimum), extrema("max", torch.maximum))
    if merged is None:
        raise ValueError("No norm moment shards to merge")
    return merged


def finalize_moments(payload, *, kind):
    """Retain the existing action ddof=1 and state ddof=0 conventions."""
    value = moment_payload(payload["sum"], payload["sumsq"], payload["count_per_dim"], payload["rows"],
                           payload["min"], payload["max"])
    total, squares, counts, minimum, maximum = (torch.tensor(value[key], dtype=torch.float64)
        for key in ("sum", "sumsq", "count_per_dim", "min", "max"))
    if kind == "action":
        from tools.data.norm.compute_norm_from_manifest import WelfordState, MinMaxState, _finalize_full_stats

        return _finalize_full_stats(WelfordState(sum=total, sumsq=squares, count_per_dim=counts, count=value["rows"]),
                                   MinMaxState(min=minimum, max=maximum, count_per_dim=counts, count=value["rows"]))
    if kind == "state":
        from tools.data.norm.compute_state_norm_from_manifest import _MaskedRunningStats

        stats = _MaskedRunningStats(len(total))
        stats.sum, stats.sumsq, stats.count_per_dim = total, squares, counts.long()
        stats.min, stats.max, stats.rows = minimum, maximum, value["rows"]
        return stats.to_dict()
    raise ValueError(f"Unknown norm moment kind: {kind!r}")


def finalize_bilateral_action_stats(payload, *, layout):
    """Pool matching arm/hand coordinates without mixing axes or counting absent values.

    Returns runtime statistics only: per-coordinate counts would describe the
    pooled distribution rather than the original source rows. Raw moments are
    left unchanged so they remain suitable for source-shard aggregation.
    """
    from humaniom.contracts.action import get_action_layout

    spec = get_action_layout(layout)
    stats = finalize_moments(payload, kind="action")
    if len(stats["mean"]) != spec.dim:
        raise ValueError("Action moment dimension differs from the requested layout")
    stats.pop("count", None)
    stats.pop("count_per_dim", None)
    pairs = []
    for left, right in ((spec.left_eef, spec.right_eef),
                        (spec.left_joint, spec.right_joint),
                        (spec.left_hand, spec.right_hand)):
        if left.stop - left.start != right.stop - right.start:
            raise ValueError("Bilateral action slots must have equal widths")
        pairs.extend(zip(range(left.start, left.stop), range(right.start, right.stop)))
    if not pairs:
        raise ValueError("Action layout has no bilateral slots")

    def side_moments(side):
        return {"rows": payload["rows"], **{
            key: [payload[key][pair[side]] for pair in pairs]
            for key in ("sum", "sumsq", "count_per_dim", "min", "max")
        }}

    pooled = finalize_moments(merge_moments([side_moments(0), side_moments(1)]), kind="action")
    for index, pair in enumerate(pairs):
        for key in ("mean", "std", "min", "max"):
            for dim in pair:
                stats[key][dim] = pooled[key][index]
    return stats
