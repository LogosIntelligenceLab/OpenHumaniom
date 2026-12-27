"""Rank-aware startup logging and model/dataset summary helpers."""

from __future__ import annotations

import os


def _safe_dataset_len(dataset) -> int | None:
    if dataset is None:
        return None
    try:
        return int(len(dataset))
    except Exception:
        return None


def _is_rank0(args) -> bool:
    try:
        return int(getattr(args, "process_index", 0) or 0) == 0
    except Exception:
        pass
    try:
        return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")) or 0) == 0
    except Exception:
        return True


def _emit_repo_batch_sampler_preview(
    training_args,
    train_dataset,
    *,
    repo_sampler_cls,
    multi_source_sampler_cls,
) -> None:
    if not bool(getattr(training_args, "enable_repo_homogeneous_batch_sampler", False)):
        return
    if train_dataset is None or not _is_rank0(training_args):
        return

    sampler_cls = multi_source_sampler_cls if getattr(train_dataset, "source_stats", None) else repo_sampler_cls
    batch_size = int(
        getattr(training_args, "train_batch_size", None)
        or getattr(training_args, "per_device_train_batch_size", 1)
        or 1
    )
    sampler_kwargs = {
        "batch_size": batch_size,
        "world_size": int(getattr(training_args, "world_size", 1) or 1),
        "rank": int(getattr(training_args, "process_index", 0) or 0),
        "seed": int(getattr(training_args, "seed", 0) or 0),
        "alpha": float(getattr(training_args, "repo_batch_sampler_alpha", 0.6) or 0.6),
        "min_prob": float(getattr(training_args, "repo_batch_sampler_min_prob", 0.0) or 0.0),
        "drop_last": bool(getattr(training_args, "dataloader_drop_last", True)),
    }
    if sampler_cls is multi_source_sampler_cls:
        sampler_kwargs["grad_accum_steps"] = int(getattr(training_args, "gradient_accumulation_steps", 1) or 1)

    try:
        sampler = sampler_cls(train_dataset, **sampler_kwargs)
    except Exception as exc:
        _emit_startup_message(f"dataset repo sampler preview failed: {type(exc).__name__}: {exc}")
        return

    _emit_startup_message(
        "dataset repo sampler preview: buckets=%d batch_size=%d world_size=%d alpha=%.3f min_prob=%.4f"
        % (
            len(sampler.bucket_stats),
            batch_size,
            int(getattr(training_args, "world_size", 1) or 1),
            float(getattr(training_args, "repo_batch_sampler_alpha", 0.6) or 0.6),
            float(getattr(training_args, "repo_batch_sampler_min_prob", 0.0) or 0.0),
        )
    )
    for name, length, prob in sorted(sampler.bucket_stats, key=lambda item: item[1], reverse=True):
        _emit_startup_message(f"dataset repo sampler preview: len={int(length):8d} prob={float(prob):.6f} {name}")


def _emit_startup_message(message: str) -> None:
    rank = int(os.environ.get("RANK", "0") or 0)
    if rank == 0:
        print(message, flush=True)
