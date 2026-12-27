"""Runtime exposure accounting for DatasetPlan training.

The tracker records only microbatches whose forward/loss/backward path
completed successfully.  Source participation in an optimizer step is
committed separately so gradient accumulation can associate one completed
update with every source that contributed a valid sample.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from typing import Any, Mapping, Sequence

import torch
from transformers import TrainerCallback


@dataclass
class SourceExposure:
    """Process-local counters for one enabled DatasetPlan source."""

    valid_samples: int = 0
    valid_microbatches: int = 0
    optimizer_steps: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "valid_samples": int(self.valid_samples),
            "valid_microbatches": int(self.valid_microbatches),
            "optimizer_steps": int(self.optimizer_steps),
        }


class DatasetPlanExposureTracker:
    """Track successful backward and optimizer-step exposure on one rank."""

    payload_schema = "humaniom.dataset_plan_source_exposure_local.v1"

    def __init__(self, source_ids: Sequence[str]) -> None:
        normalized = tuple(sorted({str(source_id) for source_id in source_ids if str(source_id)}))
        if not normalized:
            raise ValueError("DatasetPlan exposure tracking requires at least one enabled source")
        self.source_ids = normalized
        self.sources = {source_id: SourceExposure() for source_id in self.source_ids}
        self.pending_optimizer_sources: set[str] = set()
        self.successful_backward_microbatches = 0
        self.completed_optimizer_steps = 0
        self.skipped_optimizer_steps = 0
        self.global_step_start: int | None = None
        self.global_step_end: int | None = None

    def mark_train_begin(self, global_step: int) -> None:
        if self.global_step_start is None:
            self.global_step_start = int(global_step)
        self.global_step_end = int(global_step)

    @staticmethod
    def _source_id_list(inputs: Mapping[str, Any]) -> list[str]:
        raw_source_ids = inputs.get("source_id")
        if isinstance(raw_source_ids, str):
            return [raw_source_ids]
        if not isinstance(raw_source_ids, (list, tuple)) or not raw_source_ids:
            raise RuntimeError(
                "DATA_PLAN_TRAIN_SOURCE_ID_MISSING: DatasetPlan train batches must carry source_id"
            )
        return [str(source_id) for source_id in raw_source_ids]

    @staticmethod
    def _valid_mask(inputs: Mapping[str, Any], *, batch_size: int) -> list[bool]:
        raw_sample_valid = inputs.get("sample_valid")
        if raw_sample_valid is None:
            return [True] * int(batch_size)
        sample_valid = torch.as_tensor(raw_sample_valid, dtype=torch.bool).reshape(-1)
        if int(sample_valid.numel()) != int(batch_size):
            raise RuntimeError(
                "DATA_PLAN_TRAIN_VALID_MASK_SHAPE: "
                f"source_ids={int(batch_size)} sample_valid={int(sample_valid.numel())}"
            )
        return [bool(value) for value in sample_valid.detach().cpu().tolist()]

    def record_successful_backward(self, inputs: Mapping[str, Any]) -> None:
        """Record one microbatch after its backward call returns successfully."""

        source_ids = self._source_id_list(inputs)
        unknown = sorted(set(source_ids) - set(self.sources))
        if unknown:
            raise RuntimeError(
                "DATA_PLAN_TRAIN_SOURCE_ID_UNKNOWN: "
                f"source_ids={unknown!r} enabled_sources={list(self.source_ids)}"
            )

        valid_mask = self._valid_mask(inputs, batch_size=len(source_ids))
        self.successful_backward_microbatches += 1
        valid_counts = Counter(
            source_id
            for source_id, is_valid in zip(
                source_ids,
                valid_mask,
                strict=True,
            )
            if is_valid
        )
        for source_id, valid_count in valid_counts.items():
            source = self.sources[source_id]
            source.valid_samples += int(valid_count)
            source.valid_microbatches += 1
            self.pending_optimizer_sources.add(source_id)

    def complete_optimizer_step(self, *, global_step: int, skipped: bool) -> None:
        """Commit or discard pending source participation for one update boundary."""

        self.global_step_end = int(global_step)
        if skipped:
            self.skipped_optimizer_steps += 1
            self.pending_optimizer_sources.clear()
            return

        self.completed_optimizer_steps += 1
        for source_id in self.pending_optimizer_sources:
            self.sources[source_id].optimizer_steps += 1
        self.pending_optimizer_sources.clear()

    def local_payload(self, *, rank: int) -> dict[str, Any]:
        return {
            "schema": self.payload_schema,
            "rank": int(rank),
            "source_ids": list(self.source_ids),
            "global_step_start": self.global_step_start,
            "global_step_end": self.global_step_end,
            "successful_backward_microbatches": int(self.successful_backward_microbatches),
            "completed_optimizer_steps": int(self.completed_optimizer_steps),
            "skipped_optimizer_steps": int(self.skipped_optimizer_steps),
            "sources": {
                source_id: self.sources[source_id].to_dict()
                for source_id in self.source_ids
            },
        }

    @classmethod
    def merge_payloads(cls, payloads: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Merge synchronized-rank counters into global exposure counts.

        Valid sample counts are summed because rank slices are disjoint.  The
        DatasetPlan sampler selects one global source-homogeneous microbatch at
        a time, so microbatch and optimizer-step participation are merged with
        a max across ranks.  This counts each global schedule/update slot once
        while still handling concat tails where a rank can receive only masked
        padding.
        """

        if not payloads:
            raise ValueError("DatasetPlan exposure merge requires at least one rank payload")
        expected_source_ids = tuple(str(value) for value in payloads[0].get("source_ids", ()))
        if not expected_source_ids:
            raise ValueError("DatasetPlan exposure payload has no enabled sources")

        merged_sources = {
            source_id: {
                "valid_samples": 0,
                "valid_microbatches": 0,
                "optimizer_steps": 0,
            }
            for source_id in expected_source_ids
        }
        global_step_starts: list[int] = []
        global_step_ends: list[int] = []
        backward_microbatches: list[int] = []
        completed_optimizer_steps: list[int] = []
        skipped_optimizer_steps: list[int] = []

        for payload in payloads:
            if payload.get("schema") != cls.payload_schema:
                raise RuntimeError(
                    "DATA_PLAN_EXPOSURE_SCHEMA_MISMATCH: "
                    f"expected={cls.payload_schema!r} got={payload.get('schema')!r} "
                    f"rank={payload.get('rank')}"
                )
            source_ids = tuple(str(value) for value in payload.get("source_ids", ()))
            if source_ids != expected_source_ids:
                raise RuntimeError(
                    "DATA_PLAN_EXPOSURE_SOURCE_MISMATCH: "
                    f"expected={list(expected_source_ids)} got={list(source_ids)} "
                    f"rank={payload.get('rank')}"
                )
            source_payloads = dict(payload.get("sources", {}) or {})
            if set(source_payloads) != set(expected_source_ids):
                raise RuntimeError(
                    "DATA_PLAN_EXPOSURE_SOURCE_MISMATCH: "
                    f"expected={list(expected_source_ids)} got={sorted(source_payloads)} "
                    f"rank={payload.get('rank')}"
                )
            for source_id in expected_source_ids:
                source = dict(source_payloads.get(source_id, {}) or {})
                target = merged_sources[source_id]
                target["valid_samples"] += int(source.get("valid_samples", 0) or 0)
                target["valid_microbatches"] = max(
                    int(target["valid_microbatches"]),
                    int(source.get("valid_microbatches", 0) or 0),
                )
                target["optimizer_steps"] = max(
                    int(target["optimizer_steps"]),
                    int(source.get("optimizer_steps", 0) or 0),
                )

            if payload.get("global_step_start") is not None:
                global_step_starts.append(int(payload["global_step_start"]))
            if payload.get("global_step_end") is not None:
                global_step_ends.append(int(payload["global_step_end"]))
            backward_microbatches.append(int(payload.get("successful_backward_microbatches", 0) or 0))
            completed_optimizer_steps.append(int(payload.get("completed_optimizer_steps", 0) or 0))
            skipped_optimizer_steps.append(int(payload.get("skipped_optimizer_steps", 0) or 0))

        if global_step_starts and len(set(global_step_starts)) != 1:
            raise RuntimeError(
                "DATA_PLAN_EXPOSURE_STEP_MISMATCH: "
                f"rank global_step_start values differ: {sorted(set(global_step_starts))}"
            )
        if global_step_ends and len(set(global_step_ends)) != 1:
            raise RuntimeError(
                "DATA_PLAN_EXPOSURE_STEP_MISMATCH: "
                f"rank global_step_end values differ: {sorted(set(global_step_ends))}"
            )
        for name, values in (
            ("successful_backward_microbatches", backward_microbatches),
            ("completed_optimizer_steps", completed_optimizer_steps),
            ("skipped_optimizer_steps", skipped_optimizer_steps),
        ):
            if len(set(values)) != 1:
                raise RuntimeError(
                    "DATA_PLAN_EXPOSURE_STEP_MISMATCH: "
                    f"rank {name} values differ: {sorted(set(values))}"
                )

        return {
            "source_ids": list(expected_source_ids),
            "global_step_start": global_step_starts[0] if global_step_starts else None,
            "global_step_end": global_step_ends[0] if global_step_ends else None,
            "successful_backward_microbatches": max(backward_microbatches, default=0),
            "completed_optimizer_steps": max(completed_optimizer_steps, default=0),
            "skipped_optimizer_steps": max(skipped_optimizer_steps, default=0),
            "sources": merged_sources,
        }


class DatasetPlanExposureCallback(TrainerCallback):
    """Commit gradient-accumulated source exposure at optimizer boundaries."""

    def __init__(self, trainer: Any) -> None:
        self.trainer = trainer

    def _tracker(self) -> DatasetPlanExposureTracker | None:
        tracker = getattr(self.trainer, "_dataset_plan_exposure_tracker", None)
        return tracker if isinstance(tracker, DatasetPlanExposureTracker) else None

    def on_train_begin(self, args, state, control, **kwargs):
        del args, kwargs
        tracker = self._tracker()
        if tracker is not None:
            tracker.mark_train_begin(int(getattr(state, "global_step", 0) or 0))
        return control

    def on_step_end(self, args, state, control, **kwargs):
        del args, kwargs
        tracker = self._tracker()
        if tracker is not None:
            accelerator = getattr(self.trainer, "accelerator", None)
            skipped = bool(getattr(accelerator, "optimizer_step_was_skipped", False))
            tracker.complete_optimizer_step(
                global_step=int(getattr(state, "global_step", 0) or 0),
                skipped=skipped,
            )
        return control


def zero_exposure_fields(merged: Mapping[str, Any]) -> dict[str, list[str]]:
    """Return the required exposure counters that remain zero by source."""

    missing: dict[str, list[str]] = {}
    for source_id in merged.get("source_ids", ()):
        source = dict(merged.get("sources", {}).get(source_id, {}) or {})
        zero_fields = [
            field
            for field in ("valid_samples", "valid_microbatches", "optimizer_steps")
            if int(source.get(field, 0) or 0) <= 0
        ]
        if zero_fields:
            missing[str(source_id)] = zero_fields
    return missing


__all__ = [
    "DatasetPlanExposureCallback",
    "DatasetPlanExposureTracker",
    "SourceExposure",
    "zero_exposure_fields",
]
