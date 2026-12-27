from __future__ import annotations

import bisect
import json
import math
from dataclasses import replace
from functools import partial

import torch
from accelerate.data_loader import prepare_data_loader
from torch.utils.data import DataLoader
from transformers.trainer_utils import EvalLoopOutput, seed_worker

from humaniom.data.backends.indexed_multi_source_video_action import ShapeBucketBatchSampler
from humaniom.data.sampling import (
    ConcatEpochBatchSampler,
    HierarchicalIIDBatchSampler,
    MixedBucketBatchSampler,
    WeightedCycleBatchSampler,
)
from humaniom.training.checkpointing.artifacts.exposure import (
    write_source_exposure_artifact,
)
from humaniom.training.data_execution.exposure import (
    DatasetPlanExposureCallback,
    DatasetPlanExposureTracker,
    zero_exposure_fields,
)
from humaniom.training.data_execution.recovery import (
    AsyncDevicePrefetcher,
    RankReadyDataLoaderGuard,
    _seed_and_configure_worker,
)
from humaniom.data.repo_samplers import (
    MultiSourceBatchSampler,
    RepoHomogeneousBatchSampler,
)


class LargeScaleDataExecutionMixin:
    """Task-neutral DatasetPlan sampling and exposure lifecycle."""

    def __init__(self, *args, train_data_collator=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._train_data_collator = train_data_collator if train_data_collator is not None else self.data_collator
        self._train_batch_sampler = None
        self._dataset_plan_exposure_tracker: DatasetPlanExposureTracker | None = None
        self._dataset_plan_exposure_checkpoint_snapshot: dict | None = None
        self._dataset_plan_source_exposure: dict | None = None
        self.add_callback(DatasetPlanExposureCallback(self))

    def _prepare_input(self, data):
        """Transfer already-pinned inputs without a host wait for every tensor."""

        if isinstance(data, torch.Tensor) and getattr(self.args, "autocast_bf16_inputs", False):
            # Preserve FP32 states and targets until the loss chooses an operation dtype.
            return data.to(self.args.device, non_blocking=True)
        if (
            isinstance(data, torch.Tensor)
            and data.device.type == "cpu"
            and torch.device(self.args.device).type == "cuda"
            and data.is_pinned()
        ):
            kwargs = {"device": self.args.device, "non_blocking": True}
            # Retain HF Trainer's DeepSpeed input dtype policy. In particular,
            # token IDs and masks keep their original integral/bool dtypes.
            if self.is_deepspeed_enabled and (
                torch.is_floating_point(data) or torch.is_complex(data)
            ):
                kwargs["dtype"] = (
                    self.accelerator.state.deepspeed_plugin.hf_ds_config.dtype()
                )
            return data.to(**kwargs)
        return super()._prepare_input(data)

    @staticmethod
    def _is_dataset_plan_dataset(dataset) -> bool:
        return bool(
            dataset is not None
            and getattr(dataset, "sampling_plan", None) is not None
            and getattr(dataset, "shape_buckets", None)
        )

    def _dataset_plan_train_source_ids(self) -> tuple[str, ...]:
        if not self._is_dataset_plan_dataset(self.train_dataset):
            return ()
        return tuple(
            sorted(
                {
                    str(getattr(source, "source_id", ""))
                    for source in (getattr(self.train_dataset, "source_stats", ()) or ())
                    if str(getattr(source, "source_id", ""))
                }
            )
        )

    def _reset_dataset_plan_exposure(self) -> None:
        source_ids = self._dataset_plan_train_source_ids()
        self._dataset_plan_exposure_tracker = (
            DatasetPlanExposureTracker(source_ids) if source_ids else None
        )
        self._dataset_plan_exposure_checkpoint_snapshot = None
        self._dataset_plan_source_exposure = None

    def _aggregate_dataset_plan_exposure(self) -> dict | None:
        tracker = self._dataset_plan_exposure_tracker
        if tracker is None:
            return None
        rank = int(getattr(self.args, "process_index", 0) or 0)
        local_payload = tracker.local_payload(rank=rank)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            payloads = [None] * int(torch.distributed.get_world_size())
            torch.distributed.all_gather_object(payloads, local_payload)
        else:
            payloads = [local_payload]
        return DatasetPlanExposureTracker.merge_payloads(payloads)

    def _dataset_plan_exposure_report(self, merged: dict) -> dict:
        world_size = (
            int(torch.distributed.get_world_size())
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else int(getattr(self.args, "world_size", 1) or 1)
        )
        per_rank_batch_size = int(getattr(self.args, "per_device_train_batch_size", 1) or 1)
        sampler = self._train_batch_sampler
        sampling_plan = getattr(self.train_dataset, "sampling_plan", None)
        global_step = int(getattr(self.state, "global_step", 0) or 0)
        global_step_start = merged.get("global_step_start")
        global_step_end = merged.get("global_step_end")
        return {
            "version": 1,
            "schema": "humaniom.dataset_plan_source_exposure.v1",
            "scope": "current_train_invocation",
            "dataset_plan_digest": str(
                getattr(self.train_dataset, "dataset_plan_digest", "") or ""
            ),
            "sampling": {
                "strategy": str(
                    getattr(
                        sampler,
                        "strategy",
                        getattr(
                            sampling_plan,
                            "strategy",
                            "concat_epoch",
                        ),
                    )
                ),
                "sampling_digest": (
                    str(getattr(sampler, "sampling_digest", "") or "")
                    if sampler is not None
                    else None
                ),
            },
            "runtime": {
                "smoke_test": bool(getattr(self.args, "smoke_test", False)),
                "world_size": world_size,
                "per_device_train_batch_size": per_rank_batch_size,
                "global_microbatch_size": int(per_rank_batch_size * world_size),
                "gradient_accumulation_steps": int(
                    getattr(self.args, "gradient_accumulation_steps", 1) or 1
                ),
                "global_step_start": (
                    global_step if global_step_start is None else int(global_step_start)
                ),
                "global_step_end": (
                    global_step if global_step_end is None else int(global_step_end)
                ),
                "successful_backward_microbatches": int(
                    merged.get("successful_backward_microbatches", 0) or 0
                ),
                "completed_optimizer_steps": int(
                    merged.get("completed_optimizer_steps", 0) or 0
                ),
                "skipped_optimizer_steps": int(
                    merged.get("skipped_optimizer_steps", 0) or 0
                ),
            },
            "aggregation": {
                "valid_samples": "sum_across_ranks",
                "valid_microbatches": "max_across_synchronized_ranks",
                "optimizer_steps": "max_across_synchronized_ranks",
                "padding": "sample_valid_false_excluded",
            },
            "source_ids": list(merged.get("source_ids", ())),
            "sources": dict(merged.get("sources", {}) or {}),
        }

    def _write_dataset_plan_exposure(self, output_dir: str, report: dict) -> None:
        write_source_exposure_artifact(output_dir, report)

    def _log_dataset_plan_exposure(self, report: dict) -> None:
        runtime = report["runtime"]
        print(
            "[dataset-plan-exposure] "
            f"global_step={runtime['global_step_start']}->{runtime['global_step_end']} "
            f"backward_microbatches={runtime['successful_backward_microbatches']} "
            f"optimizer_steps={runtime['completed_optimizer_steps']} "
            f"skipped_optimizer_steps={runtime['skipped_optimizer_steps']}",
            flush=True,
        )
        for source_id in report["source_ids"]:
            source = report["sources"][source_id]
            print(
                "[dataset-plan-exposure] "
                f"source={source_id} valid_samples={int(source['valid_samples'])} "
                f"valid_microbatches={int(source['valid_microbatches'])} "
                f"optimizer_steps={int(source['optimizer_steps'])}",
                flush=True,
            )

    def _finalize_dataset_plan_exposure(self) -> dict | None:
        merged = self._aggregate_dataset_plan_exposure()
        if merged is None:
            return None
        report = self._dataset_plan_exposure_report(merged)
        self._dataset_plan_source_exposure = report
        artifact_error = None
        if self.is_world_process_zero():
            try:
                self._write_dataset_plan_exposure(str(self.args.output_dir), report)
                self._log_dataset_plan_exposure(report)
            except Exception as exc:
                artifact_error = f"{type(exc).__name__}: {exc}"
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            artifact_errors = [artifact_error]
            torch.distributed.broadcast_object_list(artifact_errors, src=0)
            artifact_error = artifact_errors[0]
        if artifact_error is not None:
            if bool(getattr(self.args, "smoke_test", False)):
                raise RuntimeError(
                    "DATA_PLAN_EXPOSURE_ARTIFACT_WRITE_FAILED: "
                    f"{artifact_error}"
                )
            if self.is_world_process_zero():
                print(
                    "[dataset-plan-exposure][warn] could not write runtime artifact: "
                    f"{artifact_error}",
                    flush=True,
                )

        if bool(getattr(self.args, "smoke_test", False)):
            missing = zero_exposure_fields(merged)
            if missing:
                raise RuntimeError(
                    f"DATA_PLAN_SMOKE_SOURCE_EXPOSURE_ZERO: every enabled source must have "
                    "valid sample, successful backward microbatch, and completed optimizer-step "
                    f"exposure; missing={json.dumps(missing, sort_keys=True)}"
                )
        return report

    def train(self, *args, **kwargs):
        if not self._is_dataset_plan_dataset(self.train_dataset):
            return super().train(*args, **kwargs)
        self._reset_dataset_plan_exposure()
        result = super().train(*args, **kwargs)
        self._finalize_dataset_plan_exposure()
        return result

    def _planned_sampler(self, dataset, *, train: bool, buckets=None):
        sampling_plan = dataset.sampling_plan
        strategy = "concat_epoch" if not train else str(sampling_plan.strategy)
        batch_size = int(
            self.args.per_device_train_batch_size
            if train
            else self.args.per_device_eval_batch_size
        )
        world_size = int(getattr(self.args, "world_size", 1) or 1)
        rank = int(getattr(self.args, "process_index", 0) or 0)
        common = {
            "buckets": dataset.shape_buckets if buckets is None else buckets,
            "batch_size": batch_size,
            "world_size": world_size,
            "rank": rank,
            "seed": int(getattr(sampling_plan, "seed", getattr(self.args, "seed", 0)) or 0),
            "dataset_plan_digest": str(getattr(dataset, "dataset_plan_digest", "") or ""),
            "deferred_commit": bool(train),
        }
        if strategy == "concat_epoch":
            use_mixed_buckets = bool(
                train
                and getattr(
                    self.args,
                    "indexed_multi_source_mixed_source_batch",
                    False,
                )
                and getattr(dataset, "mixed_shape_buckets", None)
            )
            if use_mixed_buckets:
                mixed_sampler = MixedBucketBatchSampler(
                    buckets=dataset.mixed_shape_buckets,
                    batch_size=batch_size,
                    world_size=world_size,
                    rank=rank,
                    seed=common["seed"],
                    source_alpha=float(self.args.repo_batch_sampler_alpha),
                    min_source_probability=float(
                        self.args.repo_batch_sampler_min_prob
                    ),
                    dataset_plan_digest=common["dataset_plan_digest"],
                    deferred_commit=common["deferred_commit"],
                )
                if rank == 0:
                    print(
                        "[dataset_plan_sampler] mode=mixed_bucket_epoch "
                        "reference_size=random_bucket_source "
                        f"buckets={mixed_sampler.bucket_stats}",
                        flush=True,
                    )
                return mixed_sampler
            return ConcatEpochBatchSampler(**common)
        if strategy not in {"weighted_cycle", "hierarchical_iid"}:
            raise ValueError(f"DATA_PLAN_SAMPLING_STRATEGY_INVALID: {strategy!r}")
        max_steps = int(getattr(self.args, "max_steps", 0) or 0)
        if max_steps <= 0:
            raise ValueError(f"DATA_PLAN_WEIGHTED_REQUIRES_MAX_STEPS: {strategy} requires max_steps > 0")
        grad_accum = max(int(getattr(self.args, "gradient_accumulation_steps", 1) or 1), 1)
        if strategy == "hierarchical_iid":
            return HierarchicalIIDBatchSampler(**common, num_microbatches=max_steps * grad_accum)
        return WeightedCycleBatchSampler(
            **common,
            cycle_microbatches=int(getattr(sampling_plan, "cycle_microbatches", 100) or 100),
            num_microbatches=int(max_steps * grad_accum),
            gradient_accumulation_steps=grad_accum,
            planned_optimizer_steps=max_steps,
            source_weights=dict(getattr(sampling_plan, "source_weights", {}) or {}),
        )

    def _sample_source_covering_eval_positions(
        self,
        *,
        source_ranges: dict[str, list[tuple[int, int]]],
        total: int,
        subset_size: int,
    ) -> set[int]:
        if subset_size < len(source_ranges):
            raise ValueError(
                "DATA_PLAN_EVAL_SUBSET_SOURCE_COVERAGE: "
                f"subset_size={subset_size} must be at least the number of eval "
                f"sources={len(source_ranges)}"
            )

        if len(source_ranges) == 1 and not bool(getattr(self.args, 'eval_one_sample_per_source', False)):
            return set(self._sample_eval_indices(total, subset_size))

        selected_positions: set[int] = set()
        coverage_generator = torch.Generator(device="cpu")
        coverage_generator.manual_seed(self._eval_subset_seed())
        for source_id in sorted(source_ranges):
            ranges = source_ranges[source_id]
            source_sample_count = sum(length for _, length in ranges)
            source_position = int(
                torch.randint(
                    0,
                    source_sample_count,
                    (1,),
                    generator=coverage_generator,
                ).item()
            )
            for start, length in ranges:
                if source_position < length:
                    selected_positions.add(start + source_position)
                    break
                source_position -= length

        if len(selected_positions) >= subset_size:
            return selected_positions
        for position_tensor in self._eval_subset_permutation(total):
            if len(selected_positions) >= subset_size:
                break
            selected_positions.add(int(position_tensor.item()))
        return selected_positions

    def _sample_dataset_plan_eval_buckets(self, dataset):
        """Build temporary source-covering buckets for one numeric eval run."""

        buckets = tuple(
            sorted(
                (bucket for bucket in dataset.shape_buckets if bucket.sample_count > 0),
                key=lambda bucket: bucket.id,
            )
        )
        total = sum(bucket.sample_count for bucket in buckets)
        if bool(getattr(self.args, 'eval_one_sample_per_source', False)):
            source_count = len({bucket.source_id for bucket in buckets})
            subset_size = int(getattr(self.args, 'eval_subset_size', 0) or
                              getattr(self.args, 'eval_source_coverage_max_samples', 0) or source_count)
        else:
            subset_size = self._resolve_eval_subset_size(total)
        if subset_size <= 0 or subset_size >= total:
            return buckets

        bucket_ends: list[int] = []
        source_ranges: dict[str, list[tuple[int, int]]] = {}
        running_total = 0
        for bucket in buckets:
            bucket_start = running_total
            running_total += bucket.sample_count
            bucket_ends.append(running_total)
            source_ranges.setdefault(str(bucket.source_id), []).append(
                (bucket_start, bucket.sample_count)
            )

        def locate(position: int) -> tuple[int, int]:
            bucket_index = bisect.bisect_right(bucket_ends, int(position))
            bucket_start = 0 if bucket_index == 0 else bucket_ends[bucket_index - 1]
            return bucket_index, int(position) - bucket_start

        selected_positions = self._sample_source_covering_eval_positions(
            source_ranges=source_ranges,
            total=total,
            subset_size=subset_size,
        )

        selected_by_bucket: list[list[int]] = [[] for _ in buckets]
        for position in sorted(selected_positions):
            bucket_index, local_position = locate(position)
            selected_by_bucket[bucket_index].append(
                int(buckets[bucket_index].indices[local_position])
            )

        return tuple(
            replace(bucket, indices=tuple(indices))
            for bucket, indices in zip(buckets, selected_by_bucket, strict=True)
            if indices
        )

    def _record_dataset_plan_eval_batch(self, *, per_sample_loss, inputs: dict) -> None:
        """Accumulate source-homogeneous per-sample eval loss without padding."""

        stats = getattr(self, "_dataset_plan_eval_local_stats", None)
        if stats is None:
            return
        if per_sample_loss is None:
            raise RuntimeError(
                "DATA_PLAN_EVAL_PER_SAMPLE_LOSS_MISSING: DatasetPlan numeric eval "
                "requires mask-aware per-sample loss statistics"
            )
        source_ids = inputs.get("source_id")
        if not isinstance(source_ids, (list, tuple)) or not source_ids:
            raise RuntimeError(
                "DATA_PLAN_EVAL_SOURCE_ID_MISSING: DatasetPlan eval batches must carry source_id"
            )
        physical_batch_size = int(len(source_ids))
        loss_tensor = torch.as_tensor(per_sample_loss, dtype=torch.float32).reshape(-1)
        if int(loss_tensor.numel()) != physical_batch_size:
            raise RuntimeError(
                "DATA_PLAN_EVAL_LOSS_SHAPE: "
                f"source_ids={physical_batch_size} per_sample_loss={int(loss_tensor.numel())}"
            )
        sample_valid = inputs.get("sample_valid")
        if sample_valid is None:
            valid = [True] * physical_batch_size
        else:
            valid_tensor = torch.as_tensor(sample_valid, dtype=torch.bool).reshape(-1)
            if int(valid_tensor.numel()) != physical_batch_size:
                raise RuntimeError(
                    "DATA_PLAN_EVAL_VALID_MASK_SHAPE: "
                    f"source_ids={physical_batch_size} sample_valid={int(valid_tensor.numel())}"
                )
            valid = [bool(value) for value in valid_tensor.detach().cpu().tolist()]
        valid_source_ids = {
            str(source_ids[index])
            for index, is_valid in enumerate(valid)
            if is_valid
        }
        if not valid_source_ids:
            return
        if len(valid_source_ids) != 1:
            raise RuntimeError(
                "DATA_PLAN_EVAL_BATCH_NOT_SOURCE_HOMOGENEOUS: "
                f"source_ids={sorted(valid_source_ids)}"
            )
        source_id = next(iter(valid_source_ids))
        valid_count = int(sum(valid))
        source_stats = stats.setdefault(
            source_id,
            {"loss_numerator": 0.0, "valid_samples": 0},
        )
        valid_tensor = torch.as_tensor(valid, device=loss_tensor.device, dtype=torch.bool)
        valid_losses = loss_tensor[valid_tensor]
        if not bool(torch.isfinite(valid_losses).all()):
            raise RuntimeError(
                "DATA_PLAN_EVAL_LOSS_NONFINITE: valid per-sample losses must be finite"
            )
        source_stats["loss_numerator"] += float(valid_losses.sum().detach().cpu().item())
        source_stats["valid_samples"] += valid_count

    @staticmethod
    def _merge_dataset_plan_eval_stats(payloads) -> dict[str, dict[str, float | int]]:
        merged: dict[str, dict[str, float | int]] = {}
        for payload in payloads:
            for source_id, source_stats in dict(payload or {}).items():
                target = merged.setdefault(
                    str(source_id),
                    {"loss_numerator": 0.0, "valid_samples": 0},
                )
                target["loss_numerator"] = float(target["loss_numerator"]) + float(
                    source_stats.get("loss_numerator", 0.0)
                )
                target["valid_samples"] = int(target["valid_samples"]) + int(
                    source_stats.get("valid_samples", 0)
                )
        return merged

    @staticmethod
    def _dataset_plan_eval_metrics(
        merged: dict[str, dict[str, float | int]],
        *,
        metric_key_prefix: str,
    ) -> tuple[dict[str, float], int]:
        """Return per-source losses plus the default source-macro aggregate."""

        metrics: dict[str, float] = {}
        source_losses: list[float] = []
        total_numerator = 0.0
        total_valid = 0
        for source_id in sorted(merged):
            source_stats = merged[source_id]
            valid_samples = int(source_stats.get("valid_samples", 0))
            if valid_samples <= 0:
                continue
            numerator = float(source_stats.get("loss_numerator", 0.0))
            source_loss = numerator / valid_samples
            source_losses.append(source_loss)
            total_numerator += numerator
            total_valid += valid_samples
            source_prefix = f"{metric_key_prefix}/source/{source_id}"
            metrics[f"{source_prefix}/loss"] = float(source_loss)
            metrics[f"{source_prefix}/num_samples"] = float(valid_samples)
        if not source_losses:
            return metrics, 0
        macro_loss = sum(source_losses) / len(source_losses)
        metrics[f"{metric_key_prefix}_loss"] = float(macro_loss)
        metrics[f"{metric_key_prefix}/loss_macro_source"] = float(macro_loss)
        metrics[f"{metric_key_prefix}/loss_micro"] = float(total_numerator / total_valid)
        metrics[f"{metric_key_prefix}/num_samples"] = float(total_valid)
        return metrics, total_valid

    def prediction_step(self, model, inputs, prediction_loss_only: bool, ignore_keys=None):
        if getattr(self, "_dataset_plan_eval_local_stats", None) is None:
            return super().prediction_step(
                model,
                inputs,
                prediction_loss_only,
                ignore_keys=ignore_keys,
            )
        del prediction_loss_only, ignore_keys
        loss, outputs = self._prediction_loss_and_outputs(model, inputs)
        self._record_dataset_plan_eval_batch(
            per_sample_loss=outputs.get("_eval_per_sample_loss"),
            inputs=inputs,
        )
        return loss, None, None

    def evaluation_loop(
        self,
        dataloader,
        description: str,
        prediction_loss_only: bool | None = None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ):
        dataset = getattr(dataloader, "dataset", None)
        if not self._is_dataset_plan_dataset(dataset):
            return super().evaluation_loop(
                dataloader,
                description,
                prediction_loss_only=prediction_loss_only,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )

        self._dataset_plan_eval_local_stats = {}
        try:
            output = super().evaluation_loop(
                dataloader,
                description,
                prediction_loss_only=prediction_loss_only,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
            local_stats = self._dataset_plan_eval_local_stats
        finally:
            self._dataset_plan_eval_local_stats = None

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            payloads = [None] * world_size
            torch.distributed.all_gather_object(payloads, local_stats)
        else:
            payloads = [local_stats]
        merged = self._merge_dataset_plan_eval_stats(payloads)
        expected_sources = {
            str(getattr(source, "source_id", ""))
            for source in (getattr(dataset, "source_stats", ()) or ())
            if str(getattr(source, "source_id", ""))
        }
        missing_sources = sorted(expected_sources - set(merged))
        if missing_sources:
            raise RuntimeError(
                "DATA_PLAN_EVAL_SOURCE_UNSEEN: numeric eval produced no valid sample for "
                f"source_ids={missing_sources}"
            )
        source_metrics, valid_samples = self._dataset_plan_eval_metrics(
            merged,
            metric_key_prefix=metric_key_prefix,
        )
        metrics = dict(output.metrics)
        metrics.update(source_metrics)
        return EvalLoopOutput(
            predictions=output.predictions,
            label_ids=output.label_ids,
            metrics=metrics,
            num_samples=int(valid_samples),
        )

    def _save_checkpoint_exposure(self, output_dir: str) -> None:
        exposure_snapshot = self._dataset_plan_exposure_checkpoint_snapshot
        if exposure_snapshot is not None:
            try:
                self._write_dataset_plan_exposure(output_dir, exposure_snapshot)
            except Exception as exc:
                print(
                    "[dataset-plan-exposure][warn] could not write checkpoint artifact: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )

    def _save_checkpoint(self, model, trial):
        merged = self._aggregate_dataset_plan_exposure()
        self._dataset_plan_exposure_checkpoint_snapshot = (
            None if merged is None else self._dataset_plan_exposure_report(merged)
        )
        try:
            return super()._save_checkpoint(model, trial)
        finally:
            self._dataset_plan_exposure_checkpoint_snapshot = None

    def training_step(self, model, inputs, num_items_in_batch=None):
        result = super().training_step(
            model,
            inputs,
            num_items_in_batch=num_items_in_batch,
        )
        tracker = self._dataset_plan_exposure_tracker
        if tracker is not None:
            tracker.record_successful_backward(inputs)
        sampler = self._train_batch_sampler
        if sampler is not None and getattr(sampler, "pending_batch_count", 0) > 0:
            sampler.acknowledge_batch()
        return result

    def set_initial_training_values(self, args, dataloader):
        """Use the full logical epoch for the Transformers 5 optimizer schedule."""
        values = super().set_initial_training_values(args, dataloader)
        total_train_batch_size = int(values[4])
        sampler = self._train_batch_sampler
        if not isinstance(
            sampler,
            (ConcatEpochBatchSampler, MixedBucketBatchSampler),
        ):
            return values

        full_epoch_microbatches = int(sampler.full_epoch_microbatches)
        grad_accum = max(int(args.gradient_accumulation_steps), 1)
        full_epoch_optimizer_steps = max(
            math.ceil(full_epoch_microbatches / grad_accum),
            1,
        )
        epoch_based = int(args.max_steps) < 0
        if epoch_based:
            max_steps = math.ceil(
                float(args.num_train_epochs) * full_epoch_optimizer_steps
            )
            num_train_epochs = math.ceil(float(args.num_train_epochs))
            num_train_samples = (
                self.num_examples(dataloader) * float(args.num_train_epochs)
            )
        else:
            max_steps = int(args.max_steps)
            num_train_epochs = (
                max_steps // full_epoch_optimizer_steps
                + int(max_steps % full_epoch_optimizer_steps > 0)
            )
            num_train_samples = max_steps * total_train_batch_size

        return (
            num_train_epochs,
            full_epoch_optimizer_steps,
            values[2],
            num_train_samples,
            values[4],
            values[5],
            max_steps,
        )

    def _run_epoch(self, *args, **kwargs):
        """Use the sampler's current remainder for Transformers 5 epoch loops.

        Transformers 5 calculates ``steps_in_epoch`` once before its outer
        epoch loop. A restored DatasetPlan cursor has a shorter first epoch,
        while every later epoch returns to the full logical length. Refresh
        both values at each epoch boundary so gradient-accumulation tails stay
        aligned without replaying acknowledged batches.
        """

        sampler = self._train_batch_sampler
        if (
            isinstance(sampler, (ConcatEpochBatchSampler, MixedBucketBatchSampler))
            and "steps_in_epoch" in kwargs
            and "num_update_steps_per_epoch" in kwargs
        ):
            steps_in_epoch = max(int(sampler.remaining_epoch_microbatches), 1)
            grad_accum = max(int(self.args.gradient_accumulation_steps), 1)
            kwargs["steps_in_epoch"] = steps_in_epoch
            kwargs["num_update_steps_per_epoch"] = max(
                math.ceil(steps_in_epoch / grad_accum),
                1,
            )
        return super()._run_epoch(*args, **kwargs)

    def _wrap_rank_ready_guard(self, dataloader, *, batch_sampler):
        if not bool(getattr(self.args, "dataloader_rank_ready_guard", False)):
            return dataloader
        return RankReadyDataLoaderGuard(
            dataloader,
            device=self.args.device,
            enabled=True,
            max_fetch_retries=int(
                getattr(
                    self.args,
                    "dataloader_rank_ready_guard_max_fetch_retries",
                    1,
                )
            ),
            max_global_skips=int(
                getattr(
                    self.args,
                    "dataloader_rank_ready_guard_max_global_skips",
                    100,
                )
            ),
            log_every=int(
                getattr(self.args, "dataloader_rank_ready_guard_log_every", 1)
            ),
            batch_sampler=batch_sampler,
            memory_guard_enabled=bool(
                getattr(self.args, "dataloader_worker_memory_guard", False)
            ),
            memory_threshold_pct=float(
                getattr(
                    self.args,
                    "dataloader_worker_memory_threshold_pct",
                    95.0,
                )
                or 95.0
            ),
            memory_effective_guard=bool(
                getattr(
                    self.args,
                    "dataloader_worker_memory_effective_guard",
                    False,
                )
            ),
            rebuild_warmup_timeout_s=float(
                getattr(self.args, "dataloader_rebuild_warmup_timeout", 0.0)
                or 0.0
            ),
            hard_worker_shutdown=bool(
                getattr(self.args, "dataloader_hard_worker_shutdown", False)
            ),
            worker_shutdown_grace_s=float(
                getattr(
                    self.args,
                    "dataloader_worker_shutdown_grace_timeout",
                    5.0,
                )
                or 5.0
            ),
            worker_stack_dump=bool(
                getattr(self.args, "dataloader_worker_stack_dump", False)
            ),
            max_consecutive_rebuild_failures=int(
                getattr(
                    self.args,
                    "dataloader_max_consecutive_rebuild_failures",
                    0,
                )
                or 0
            ),
            retain_workers_on_collate_shape_error=bool(
                getattr(
                    self.args,
                    "dataloader_retain_workers_on_collate_shape_error",
                    False,
                )
            ),
        )

    def get_train_dataloader(self) -> DataLoader:
        if getattr(self, "rank_dataloader", None) is not None:
            return self.rank_dataloader
        if self._is_dataset_plan_dataset(self.train_dataset):
            train_dataset = self.train_dataset
            batch_sampler = self._planned_sampler(train_dataset, train=True)
            self._train_batch_sampler = batch_sampler
            dataloader_params = {
                "batch_sampler": batch_sampler,
                "collate_fn": self._train_data_collator,
                "num_workers": int(getattr(self.args, "dataloader_num_workers", 0) or 0),
                "pin_memory": bool(getattr(self.args, "dataloader_pin_memory", True)),
                "worker_init_fn": partial(
                    _seed_and_configure_worker,
                    num_workers=int(getattr(self.args, "dataloader_num_workers", 0) or 0),
                    rank=int(getattr(self.args, "process_index", 0) or 0),
                    enable_stack_dump=bool(
                        getattr(self.args, "dataloader_worker_stack_dump", False)
                    ),
                ),
            }
            if dataloader_params["num_workers"] > 0:
                dataloader_params["persistent_workers"] = bool(
                    getattr(self.args, "dataloader_persistent_workers", False)
                )
                prefetch = getattr(self.args, "dataloader_prefetch_factor", None)
                if prefetch is not None:
                    dataloader_params["prefetch_factor"] = int(prefetch)
                fetch_timeout = float(
                    getattr(self.args, "dataloader_fetch_timeout", 0.0) or 0.0
                )
                if fetch_timeout > 0:
                    dataloader_params["timeout"] = fetch_timeout
            dataloader = DataLoader(train_dataset, **dataloader_params)
            prepared = prepare_data_loader(
                dataloader,
                device=self.args.device,
                num_processes=1,
                process_index=0,
                split_batches=False,
                put_on_device=False,
                dispatch_batches=False,
                even_batches=False,
                non_blocking=bool(getattr(self.args, "dataloader_pin_memory", True)),
            )
            prepared = self._wrap_rank_ready_guard(
                prepared,
                batch_sampler=batch_sampler,
            )
            if not bool(getattr(self.args, "dataloader_async_device_prefetch", False)):
                return prepared
            return AsyncDevicePrefetcher(
                prepared,
                device=self.args.device,
                enabled=True,
                non_blocking=bool(getattr(self.args, "dataloader_pin_memory", True)),
                prefetch_depth=int(
                    getattr(self.args, "dataloader_device_prefetch_depth", 1) or 1
                ),
            )

        if not bool(getattr(self.args, "enable_repo_homogeneous_batch_sampler", False)):
            return super().get_train_dataloader()

        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        world_size = int(getattr(self.args, "world_size", 1) or 1)
        rank = int(getattr(self.args, "process_index", 0) or 0)
        if bool(getattr(train_dataset, "is_indexed_multi_source_dataset", False)):
            sampler_cls = ShapeBucketBatchSampler
        else:
            sampler_cls = (
                MultiSourceBatchSampler
                if getattr(train_dataset, "source_stats", None)
                else RepoHomogeneousBatchSampler
            )
        sampler_kwargs = {
            "batch_size": int(self.args.train_batch_size),
            "world_size": world_size,
            "rank": rank,
            "seed": int(getattr(self.args, "seed", 0) or 0),
            "alpha": float(getattr(self.args, "repo_batch_sampler_alpha", 0.6) or 0.6),
            "min_prob": float(getattr(self.args, "repo_batch_sampler_min_prob", 0.0) or 0.0),
            "drop_last": bool(getattr(self.args, "dataloader_drop_last", True)),
        }
        if sampler_cls is MultiSourceBatchSampler:
            sampler_kwargs["grad_accum_steps"] = int(getattr(self.args, "gradient_accumulation_steps", 1) or 1)
        batch_sampler = sampler_cls(train_dataset, **sampler_kwargs)

        if rank == 0:
            if sampler_cls is ShapeBucketBatchSampler:
                print(
                    "[repo_batch_sampler] "
                    "mode=indexed_multi_source_shape_bucket "
                    "source_probability=source_len_alpha_va_cover "
                    f"alpha={sampler_kwargs.get('alpha', 1.0):.4f} "
                    f"min_prob={sampler_kwargs.get('min_prob', 0.0):.6f} "
                    f"mixed_source_batch={bool(getattr(batch_sampler, 'mixed_source_batch', False))} "
                    "reference_size=reference_source",
                    flush=True,
                )
            elif sampler_cls is MultiSourceBatchSampler:
                print("[repo_batch_sampler] mode=native_single_source", flush=True)
            print(
                f"[repo_batch_sampler] buckets={len(batch_sampler.bucket_stats)} "
                f"batch_size={int(self.args.train_batch_size)} world_size={world_size}",
                flush=True,
            )
            rank_batches = int(len(batch_sampler))
            grad_accum = max(
                int(getattr(self.args, "gradient_accumulation_steps", 1) or 1),
                1,
            )
            print(
                f"[repo_batch_sampler] rank_batches={rank_batches} "
                f"estimated_update_steps={(rank_batches + grad_accum - 1) // grad_accum} "
                f"grad_accum={grad_accum}",
                flush=True,
            )
            for name, length, prob in sorted(batch_sampler.bucket_stats, key=lambda item: item[1], reverse=True):
                print(f"[repo_batch_sampler] len={length:8d} prob={prob:.6f} {name}", flush=True)

        dataloader_params = {
            "batch_sampler": batch_sampler,
            "collate_fn": self._train_data_collator,
            "num_workers": int(getattr(self.args, "dataloader_num_workers", 0) or 0),
            "pin_memory": bool(getattr(self.args, "dataloader_pin_memory", True)),
            "worker_init_fn": partial(
                _seed_and_configure_worker,
                num_workers=int(getattr(self.args, "dataloader_num_workers", 0) or 0),
                rank=int(getattr(self.args, "process_index", 0) or 0),
                enable_stack_dump=bool(
                    getattr(self.args, "dataloader_worker_stack_dump", False)
                ),
            ),
        }
        if dataloader_params["num_workers"] > 0:
            dataloader_params["persistent_workers"] = bool(getattr(self.args, "dataloader_persistent_workers", False))
            prefetch = getattr(self.args, "dataloader_prefetch_factor", None)
            if prefetch is not None:
                dataloader_params["prefetch_factor"] = int(prefetch)
            fetch_timeout = float(
                getattr(self.args, "dataloader_fetch_timeout", 0.0) or 0.0
            )
            if fetch_timeout > 0:
                dataloader_params["timeout"] = fetch_timeout

        dataloader = DataLoader(train_dataset, **dataloader_params)
        prepared = prepare_data_loader(
            dataloader,
            device=self.args.device,
            num_processes=1,
            process_index=0,
            split_batches=False,
            put_on_device=False,
            dispatch_batches=False,
            even_batches=False,
            non_blocking=bool(getattr(self.args, "dataloader_pin_memory", True)),
        )
        prepared = self._wrap_rank_ready_guard(
            prepared,
            batch_sampler=batch_sampler,
        )
        if not bool(getattr(self.args, "dataloader_async_device_prefetch", False)):
            return prepared
        return AsyncDevicePrefetcher(
            prepared,
            device=self.args.device,
            enabled=True,
            non_blocking=bool(getattr(self.args, "dataloader_pin_memory", True)),
            prefetch_depth=int(
                getattr(self.args, "dataloader_device_prefetch_depth", 1) or 1
            ),
        )

    def get_eval_dataloader(self, eval_dataset=None) -> DataLoader:
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if not self._is_dataset_plan_dataset(dataset):
            return super().get_eval_dataloader(eval_dataset)
        eval_buckets = self._sample_dataset_plan_eval_buckets(dataset)
        batch_sampler = self._planned_sampler(
            dataset,
            train=False,
            buckets=eval_buckets,
        )
        eval_num_workers = getattr(
            self.args,
            "dataloader_eval_num_workers",
            None,
        )
        if eval_num_workers is None:
            eval_num_workers = getattr(self.args, "dataloader_num_workers", 0)
        eval_num_workers = max(0, int(eval_num_workers or 0))
        dataloader_params = {
            "batch_sampler": batch_sampler,
            "collate_fn": self.data_collator,
            "num_workers": eval_num_workers,
            "pin_memory": bool(getattr(self.args, "dataloader_pin_memory", True)),
            "worker_init_fn": partial(
                seed_worker,
                num_workers=eval_num_workers,
                rank=int(getattr(self.args, "process_index", 0) or 0),
            ),
        }
        if dataloader_params["num_workers"] > 0:
            dataloader_params["persistent_workers"] = bool(
                getattr(self.args, "dataloader_persistent_workers", False)
            )
            prefetch = getattr(self.args, "dataloader_prefetch_factor", None)
            if prefetch is not None:
                dataloader_params["prefetch_factor"] = int(prefetch)
            fetch_timeout = float(
                getattr(self.args, "dataloader_fetch_timeout", 0.0) or 0.0
            )
            if fetch_timeout > 0:
                dataloader_params["timeout"] = fetch_timeout
        dataloader = DataLoader(dataset, **dataloader_params)
        prepared = prepare_data_loader(
            dataloader,
            device=self.args.device,
            num_processes=1,
            process_index=0,
            split_batches=False,
            put_on_device=False,
            dispatch_batches=False,
            even_batches=False,
            non_blocking=bool(getattr(self.args, "dataloader_pin_memory", True)),
        )
        return self._wrap_rank_ready_guard(
            prepared,
            batch_sampler=batch_sampler,
        )


__all__ = ["LargeScaleDataExecutionMixin"]
