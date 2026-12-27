"""Serializable descriptions of how training batches are produced."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


DATA_EXECUTION_KINDS = frozenset(
    {
        "single_stream",
        "single_stream_bucketed",
        "multi_stream",
        "packed_sequence",
        "paired_joint_batch",
    }
)


def uses_shape_buckets(kind: str, *, has_plan: bool) -> bool:
    """Prepared robot bundles own rank-local ordering outside DatasetPlan."""
    return kind == "single_stream_bucketed" or (kind == "paired_joint_batch" and has_plan)


def configured_shape_buckets(data: Mapping[str, Any]) -> bool:
    """Mirror the DatasetPlan inputs before runtime data assembly."""
    kind = str(data.get("execution", {}).get("kind", "")).strip()
    return uses_shape_buckets(
        kind, has_plan=any(data.get(key) for key in ("plan", "sources", "source_manifest")),
    )


@dataclass(frozen=True)
class DataExecutionDescriptor:
    """Data execution facts consumed by task execution selection."""

    kind: str
    stream_names: tuple[str, ...]
    sampler_kind: str
    exposes_shape_buckets: bool
    routing_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in DATA_EXECUTION_KINDS:
            raise ValueError(f"Unknown data execution kind {self.kind!r}")
        if not self.stream_names:
            raise ValueError("Data execution requires at least one stream")
