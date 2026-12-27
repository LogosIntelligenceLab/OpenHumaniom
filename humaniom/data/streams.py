"""Trainer-facing typed data streams and bundles."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from humaniom.data.contracts import (
    BatchSchema,
    DataBuildContext,
)
from humaniom.data.execution import DataExecutionDescriptor


@dataclass
class DataStream:
    """One dataset/collator/schema stream with an explicit execution contract."""

    name: str
    train_dataset: Any
    eval_dataset: Any
    collator: Any
    batch_schema: BatchSchema
    execution: DataExecutionDescriptor


@dataclass
class TrainingDataBundle(Mapping[str, Any]):
    """One or more data streams plus serializable build metadata."""

    streams: Mapping[str, DataStream]
    data_build_context: DataBuildContext
    metadata: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def primary_stream(self) -> DataStream:
        if len(self.streams) != 1:
            raise ValueError(
                "primary_stream is available only for a single-stream bundle"
            )
        return next(iter(self.streams.values()))

    @property
    def execution(self) -> DataExecutionDescriptor:
        return self.primary_stream.execution

    @property
    def batch_schema(self) -> BatchSchema:
        return self.primary_stream.batch_schema

    @property
    def train_dataset(self) -> Any:
        return self.primary_stream.train_dataset

    @property
    def eval_dataset(self) -> Any:
        return self.primary_stream.eval_dataset

    @property
    def data_collator(self) -> Any:
        return self.primary_stream.collator

    @property
    def data_module_summary(self) -> dict[str, Any]:
        return dict(self.metadata.get("data_module_summary", {}))

    @property
    def data_manifest(self) -> dict[str, Any]:
        return dict(self.metadata.get("data_manifest", {}))

    @property
    def required_robot_identities(self) -> tuple[str, ...]:
        return tuple(self.metadata.get("required_robot_identities", ()))

    def __getitem__(self, key: str) -> Any:
        core = {
            "train_dataset": self.train_dataset,
            "eval_dataset": self.eval_dataset,
            "data_collator": self.data_collator,
            "data_build_context": self.data_build_context,
            "batch_schema": self.batch_schema,
            "metadata": self.metadata,
            "streams": self.streams,
            "data_execution": self.execution,
        }
        if key in core:
            return core[key]
        return self.extras[key]

    def __iter__(self) -> Iterator[str]:
        yield from (
            "train_dataset",
            "eval_dataset",
            "data_collator",
            "data_build_context",
            "batch_schema",
            "metadata",
            "streams",
            "data_execution",
        )
        yield from self.extras

    def __len__(self) -> int:
        return 8 + len(self.extras)
