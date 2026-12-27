"""Data module assembly helpers for Wan video-action training.

This module wires dataset classes, eval subset policy, normalization setup, and
the collator together without depending on the training package.
"""

from __future__ import annotations

from typing import Callable

from humaniom.data.config.runtime import VideoActionDataConfig


def build_supervised_data_module(
    *,
    args: VideoActionDataConfig,
    dataset_cls,
    collator_cls,
    random_subset_fn: Callable,
    norm_builder: Callable,
    include_eval: bool = True,
    build_norm: bool = True,
):
    """Build train/eval datasets and collator without changing split semantics.

    Args:
        args: Wan video-action training config.
        dataset_cls: Dataset class exposing ``_collect_split_json_paths`` and
            ``_load_data_configs`` static methods.
        collator_cls: Collator class to instantiate for the returned module.
        random_subset_fn: Existing train-eval subset helper.
        norm_builder: Existing action normalization builder.
        include_eval: Whether eval dataset construction is requested.
        build_norm: Whether to build/load global action normalization.

    Returns:
        Dict with ``train_dataset``, ``eval_dataset``, and ``data_collator``.
    """

    split_json_paths = dataset_cls._collect_split_json_paths(args)
    if not split_json_paths:
        data_configs = dataset_cls._load_data_configs(args)
        split_json_paths = dataset_cls._collect_split_json_paths(args, data_configs)
    should_split = bool(split_json_paths)
    eval_from_train_subset = bool(args.eval_from_train_subset)
    train_split = "train" if should_split else None

    train_dataset = dataset_cls(args=args, split=train_split)
    eval_dataset = (
        dataset_cls(args=args, split="eval")
        if should_split and include_eval and not eval_from_train_subset
        else None
    )
    train_eval_subset_size = int(args.train_eval_subset_size or 0)
    if include_eval and eval_dataset is None and train_eval_subset_size > 0:
        eval_dataset = random_subset_fn(
            train_dataset,
            train_eval_subset_size,
            seed=int(args.seed or 0),
        )

    if build_norm:
        norm_builder(
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )
    return {
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": collator_cls(),
    }
