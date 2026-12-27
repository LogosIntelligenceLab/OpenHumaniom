"""Deterministic fixed-batch sampling for resolved DatasetPlan datasets.

The samplers in this module consume a dataset-provided list of ``ShapeBucket``
objects.  They do not inspect source adapters and do not depend on Trainer
classes. Ranks use either a shared bucket schedule or independent IID draws.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from bisect import bisect_left
from collections import Counter
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from typing import Any


CONCAT_EPOCH_ALGORITHM_VERSION = "concat_epoch_v3"
MIXED_BUCKET_ALGORITHM_VERSION = "mixed_bucket_epoch_v2"
WEIGHTED_CYCLE_ALGORITHM_VERSION = "weighted_cycle_v2"


def concat_microbatches_for_optimizer_steps(
    *,
    epoch_microbatches: int,
    gradient_accumulation_steps: int,
    optimizer_steps: int,
) -> int:
    """Return concat microbatches consumed by a finite optimizer-step plan.

    Gradient accumulation is finalized independently at every logical epoch
    boundary.  A short tail therefore produces one optimizer step without
    consuming a full ``gradient_accumulation_steps`` microbatches.  Full epochs
    must be accounted for before expanding any remaining optimizer steps.
    """

    epoch_microbatches = int(epoch_microbatches)
    gradient_accumulation_steps = int(gradient_accumulation_steps)
    optimizer_steps = int(optimizer_steps)
    if epoch_microbatches <= 0:
        raise ValueError(
            "epoch_microbatches must be positive, "
            f"got {epoch_microbatches}"
        )
    if gradient_accumulation_steps <= 0:
        raise ValueError(
            "gradient_accumulation_steps must be positive, "
            f"got {gradient_accumulation_steps}"
        )
    if optimizer_steps < 0:
        raise ValueError(
            f"optimizer_steps must be non-negative, got {optimizer_steps}"
        )

    optimizer_steps_per_epoch = int(
        math.ceil(epoch_microbatches / gradient_accumulation_steps)
    )
    full_epochs, remaining_optimizer_steps = divmod(
        optimizer_steps,
        optimizer_steps_per_epoch,
    )
    return int(
        full_epochs * epoch_microbatches
        + remaining_optimizer_steps * gradient_accumulation_steps
    )


@dataclass(frozen=True)
class ShapeBucket:
    """Static sample membership for one source/repo/shape-homogeneous bucket."""

    id: str
    source_id: str
    repo_id: str
    source_index: int
    indices: Sequence[int]
    height: int
    width: int
    view_signature: str = "source_fixed_v1"
    source_weight: float = 1.0
    repo_strategy: str = "size_temperature"
    repo_alpha: float = 0.6
    multiview_layout: str = "unknown"
    batch_video_shape_signature: str = "unresolved"
    latent_grid_signature: str = "unresolved"
    view_contract: Mapping[str, Any] | None = None
    batch_video_shape_contract: Mapping[str, Any] | None = None
    latent_grid_contract: Mapping[str, Any] | None = None
    action_signature: str = "unresolved"
    action_contract: Mapping[str, Any] | None = None
    episode_lengths: tuple[int, ...] = ()

    @property
    def sample_count(self) -> int:
        return int(len(self.indices))


@dataclass(frozen=True)
class BucketSource:
    """One route-local sample stream participating in a mixed shape bucket."""

    source_index: int
    source_id: str
    repo_id: str
    indices: Sequence[int]
    height: int
    width: int

    @property
    def sample_count(self) -> int:
        return int(len(self.indices))


@dataclass(frozen=True)
class MixedShapeBucket:
    """Sources that share one collatable modality/view/training contract."""

    id: str
    bucket_index: int
    modality: str
    training_mode: str
    sources: Sequence[BucketSource]

    @property
    def sample_count(self) -> int:
        return int(sum(source.sample_count for source in self.sources))


@dataclass(frozen=True)
class SampleRoute:
    """Dataset index token emitted by DatasetPlan-aware batch samplers."""

    source_index: int
    local_index: int
    source_id: str
    repo_id: str
    bucket_id: str
    sample_valid: bool = True
    target_height: int = 0
    target_width: int = 0
    bucket_index: int = -1
    reference_source_index: int = -1


def sampling_identity_digest(
    *,
    strategy: str,
    seed: int,
    buckets: Sequence[ShapeBucket],
    extra: Mapping[str, Any] | None = None,
) -> str:
    """Return a stable identity for sampler compatibility checks."""

    payload = {
        "schema": "humaniom.data_sampling_identity.v1",
        "strategy": str(strategy),
        "seed": int(seed),
        "buckets": [
            {
                "id": bucket.id,
                "source_id": bucket.source_id,
                "repo_id": bucket.repo_id,
                "source_index": int(bucket.source_index),
                "sample_count": int(bucket.sample_count),
                "sample_membership_digest": _index_membership_digest(
                    bucket.indices
                ),
                "height": int(bucket.height),
                "width": int(bucket.width),
                "multiview_layout": str(bucket.multiview_layout),
                "view_signature": bucket.view_signature,
                "batch_video_shape_signature": str(
                    bucket.batch_video_shape_signature
                ),
                "latent_grid_signature": str(bucket.latent_grid_signature),
                **(
                    {"action_signature": str(bucket.action_signature)}
                    if str(bucket.action_signature) not in {"", "unresolved"}
                    else {}
                ),
            }
            for bucket in sorted(buckets, key=lambda item: item.id)
        ],
        "extra": dict(extra or {}),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.blake2s(encoded.encode("utf-8")).hexdigest()


def _index_membership_digest(indices: Sequence[int]) -> str:
    if isinstance(indices, range):
        payload = {
            "kind": "range",
            "start": int(indices.start),
            "stop": int(indices.stop),
            "step": int(indices.step),
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.blake2s(encoded.encode("utf-8")).hexdigest()

    digest = hashlib.blake2s()
    digest.update(b"sequence_v1:")
    for value in indices:
        digest.update(str(int(value)).encode("ascii"))
        digest.update(b",")
    return digest.hexdigest()


def _stable_uint64(*parts: Any) -> int:
    payload = json.dumps(list(parts), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return int.from_bytes(hashlib.blake2s(payload.encode("utf-8")).digest()[:8], "big")


def _gcd(a: int, b: int) -> int:
    a = abs(int(a))
    b = abs(int(b))
    while b:
        a, b = b, a % b
    return a


def _permutation_parameters(length: int, *seed_parts: Any) -> tuple[int, int]:
    length = int(length)
    if length <= 1:
        return 0, 1
    start = _stable_uint64(*seed_parts, "start") % length
    candidate = (_stable_uint64(*seed_parts, "step") % (length - 1)) + 1
    for offset in range(length):
        step = ((candidate + offset - 1) % (length - 1)) + 1
        if _gcd(step, length) == 1:
            return int(start), int(step)
    return int(start), 1


def _permuted_index(position: int, *, length: int, seed_parts: tuple[Any, ...]) -> int:
    start, step = _permutation_parameters(length, *seed_parts)
    return int((start + int(position) * step) % int(length))


def _json_fraction(value: Fraction) -> list[int]:
    return [int(value.numerator), int(value.denominator)]


def _fraction_from_json(value: Sequence[int]) -> Fraction:
    if not isinstance(value, Sequence) or len(value) != 2:
        raise ValueError(f"Invalid serialized fraction: {value!r}")
    return Fraction(int(value[0]), int(value[1]))


class _AcknowledgedBatchSampler:
    """Base class whose durable cursor advances only after Trainer consumption.

    DataLoader workers may prefetch indices ahead of the completed forward/backward
    step.  ``deferred_commit=True`` keeps yielded state in a FIFO; the Trainer
    calls :meth:`acknowledge_batch` after a successful ``training_step``.  Eval
    and standalone callers can use immediate commits.
    """

    state_schema = "humaniom.data_sampler_state.v2"

    def __init__(self, *, deferred_commit: bool) -> None:
        self.deferred_commit = bool(deferred_commit)
        self._pending_states: deque[dict[str, Any]] = deque()

    def _durable_state(self) -> dict[str, Any]:
        raise NotImplementedError

    def _replace_durable_state(self, state: Mapping[str, Any]) -> None:
        raise NotImplementedError

    def _record_yielded_state(self, state: Mapping[str, Any]) -> None:
        copied = deepcopy(dict(state))
        if self.deferred_commit:
            self._pending_states.append(copied)
        else:
            self._replace_durable_state(copied)

    def acknowledge_batch(self, count: int = 1) -> None:
        """Commit one or more already-yielded microbatches as consumed."""

        for _ in range(max(int(count), 0)):
            if not self._pending_states:
                raise RuntimeError("No yielded DatasetPlan batch is waiting for acknowledgement")
            self._replace_durable_state(self._pending_states.popleft())

    @property
    def pending_batch_count(self) -> int:
        return int(len(self._pending_states))

    def state_dict(self) -> dict[str, Any]:
        """Return only acknowledged state, never speculative prefetched state."""

        return deepcopy(self._durable_state())


class ConcatEpochBatchSampler(_AcknowledgedBatchSampler):
    """Full-pass sampler with same-bucket masked padding at distributed tails."""

    def __init__(
        self,
        buckets: Sequence[ShapeBucket],
        *,
        batch_size: int,
        world_size: int,
        rank: int,
        seed: int,
        dataset_plan_digest: str | None = None,
        deferred_commit: bool = False,
    ) -> None:
        super().__init__(deferred_commit=deferred_commit)
        self.buckets = tuple(sorted((bucket for bucket in buckets if bucket.sample_count > 0), key=lambda item: item.id))
        if not self.buckets:
            raise ValueError("DATA_PLAN_SOURCE_EMPTY_TRAIN: concat_epoch has no non-empty shape bucket")
        self.batch_size = int(batch_size)
        self.world_size = max(int(world_size), 1)
        self.rank = int(rank)
        self.seed = int(seed)
        self.dataset_plan_digest = None if dataset_plan_digest is None else str(dataset_plan_digest)
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if self.rank < 0 or self.rank >= self.world_size:
            raise ValueError(f"rank must be in [0, {self.world_size}), got {self.rank}")
        self.global_batch_size = int(self.batch_size * self.world_size)
        self.sampling_digest = sampling_identity_digest(
            strategy="concat_epoch",
            seed=self.seed,
            buckets=self.buckets,
            extra={
                "global_batch_size": self.global_batch_size,
                "dataset_plan_digest": self.dataset_plan_digest,
            },
        )
        self._state: dict[str, Any] = {
            "schema": self.state_schema,
            "algorithm_version": CONCAT_EPOCH_ALGORITHM_VERSION,
            "strategy": "concat_epoch",
            "sampling_digest": self.sampling_digest,
            "batch_size": self.batch_size,
            "world_size": self.world_size,
            "epoch": 0,
            "batch_offset": 0,
            "global_microbatch_index": 0,
            "bucket_cursors": {bucket.id: 0 for bucket in self.buckets},
        }

    def _durable_state(self) -> dict[str, Any]:
        return self._state

    def _replace_durable_state(self, state: Mapping[str, Any]) -> None:
        self._state = deepcopy(dict(state))

    def _epoch_schedule(self, epoch: int) -> list[tuple[str, int]]:
        entries: list[tuple[str, int]] = []
        for bucket in self.buckets:
            count = int(math.ceil(bucket.sample_count / self.global_batch_size))
            entries.extend((bucket.id, occurrence) for occurrence in range(count))
        return sorted(
            entries,
            key=lambda item: (
                _stable_uint64(
                    CONCAT_EPOCH_ALGORITHM_VERSION,
                    self.seed,
                    self.sampling_digest,
                    int(epoch),
                    item[0],
                    int(item[1]),
                ),
                item[0],
                item[1],
            ),
        )

    @property
    def full_epoch_microbatches(self) -> int:
        """Return the fixed number of microbatches in one logical full pass."""

        return int(
            sum(
                math.ceil(bucket.sample_count / self.global_batch_size)
                for bucket in self.buckets
            )
        )

    @property
    def remaining_epoch_microbatches(self) -> int:
        """Report unread batches so accumulation ends at the iterator boundary."""
        offset = int(self._state.get("batch_offset", 0))
        return int(self.full_epoch_microbatches - offset)

    def __len__(self) -> int:
        return self.remaining_epoch_microbatches

    def _batch_routes(self, bucket: ShapeBucket, occurrence: int, epoch: int) -> list[SampleRoute]:
        local_begin = int(self.rank * self.batch_size)
        routes: list[SampleRoute] = []
        for local_slot in range(self.batch_size):
            global_position = int(occurrence * self.global_batch_size + local_begin + local_slot)
            sample_valid = global_position < bucket.sample_count
            permutation_position = global_position if sample_valid else global_position % bucket.sample_count
            permuted = _permuted_index(
                permutation_position,
                length=bucket.sample_count,
                seed_parts=(
                    CONCAT_EPOCH_ALGORITHM_VERSION,
                    self.seed,
                    self.sampling_digest,
                    int(epoch),
                    bucket.id,
                ),
            )
            routes.append(
                SampleRoute(
                    source_index=int(bucket.source_index),
                    local_index=int(bucket.indices[permuted]),
                    source_id=bucket.source_id,
                    repo_id=bucket.repo_id,
                    bucket_id=bucket.id,
                    sample_valid=bool(sample_valid),
                )
            )
        return routes

    @staticmethod
    def _next_state(
        state: Mapping[str, Any],
        *,
        schedule_length: int,
        bucket_id: str,
        global_batch_size: int,
    ) -> dict[str, Any]:
        next_state = deepcopy(dict(state))
        next_state["batch_offset"] = int(next_state["batch_offset"]) + 1
        next_state["global_microbatch_index"] = int(next_state["global_microbatch_index"]) + 1
        cursors = dict(next_state.get("bucket_cursors", {}))
        cursors[bucket_id] = int(cursors.get(bucket_id, 0)) + int(global_batch_size)
        next_state["bucket_cursors"] = cursors
        if int(next_state["batch_offset"]) >= int(schedule_length):
            next_state["epoch"] = int(next_state["epoch"]) + 1
            next_state["batch_offset"] = 0
            next_state["bucket_cursors"] = {key: 0 for key in cursors}
        return next_state

    def __iter__(self) -> Iterator[list[SampleRoute]]:
        self._pending_states.clear()
        local_state = deepcopy(self._state)
        epoch = int(local_state["epoch"])
        schedule = self._epoch_schedule(epoch)
        offset = int(local_state["batch_offset"])
        if offset < 0 or offset > len(schedule):
            raise ValueError(f"Invalid concat_epoch batch_offset={offset} for schedule length {len(schedule)}")
        bucket_by_id = {bucket.id: bucket for bucket in self.buckets}
        for bucket_id, occurrence in schedule[offset:]:
            batch = self._batch_routes(bucket_by_id[bucket_id], occurrence, epoch)
            local_state = self._next_state(
                local_state,
                schedule_length=len(schedule),
                bucket_id=bucket_id,
                global_batch_size=self.global_batch_size,
            )
            self._record_yielded_state(local_state)
            yield batch

    def set_epoch(self, epoch: int) -> None:
        """Honor external epoch changes only at a clean logical-epoch boundary."""

        if int(self._state.get("batch_offset", 0)) == 0:
            self._state["epoch"] = int(epoch)
            self._state["bucket_cursors"] = {bucket.id: 0 for bucket in self.buckets}


class HierarchicalIIDBatchSampler(_AcknowledgedBatchSampler):
    """Draw a repository, an episode and an anchor uniformly for every slot."""

    strategy = "hierarchical_iid"
    algorithm_version = "hierarchical_iid_v2"

    def __init__(self, buckets: Sequence[ShapeBucket], *, batch_size: int, world_size: int,
                 rank: int, seed: int, num_microbatches: int, dataset_plan_digest: str,
                 deferred_commit: bool = False) -> None:
        super().__init__(deferred_commit=deferred_commit)
        self.buckets = tuple(buckets)
        self.batch_size, self.world_size, self.rank = batch_size, world_size, rank
        self.num_microbatches, self.seed = num_microbatches, seed
        self.dataset_plan_digest = dataset_plan_digest
        if not self.buckets or min(batch_size, num_microbatches) < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid hierarchical_iid pool, batch, rank or step budget")
        shapes = {(b.height, b.width, b.view_signature, b.multiview_layout,
                   b.batch_video_shape_signature, b.latent_grid_signature, b.action_signature)
                  for b in self.buckets}
        if len(shapes) != 1 or len({b.repo_id for b in self.buckets}) != len(self.buckets):
            raise ValueError("hierarchical_iid requires one compatible bucket per distinct repository")
        self._bounds = []
        for b in self.buckets:
            if (not b.episode_lengths or min(b.episode_lengths) <= 0
                    or sum(b.episode_lengths) != b.sample_count):
                raise ValueError(f"Invalid episode membership for hierarchical_iid bucket {b.id}")
            self._bounds.append(tuple(accumulate(b.episode_lengths, initial=0)))
        self.sampling_digest = sampling_identity_digest(
            strategy=self.strategy, seed=seed, buckets=self.buckets,
            extra=dict(dataset_plan_digest=dataset_plan_digest, episode_bounds=self._bounds,
                       world_size=world_size, batch_size=batch_size, algorithm=self.algorithm_version),
        )
        self._state = dict(schema=self.state_schema, strategy=self.strategy,
                           algorithm_version=self.algorithm_version, sampling_digest=self.sampling_digest,
                           batch_size=batch_size, world_size=world_size, global_microbatch_index=0)

    def _durable_state(self):
        return self._state

    def _replace_durable_state(self, state):
        self._state = dict(state)

    def __len__(self):
        return self.num_microbatches

    def __iter__(self) -> Iterator[list[SampleRoute]]:
        self._pending_states.clear()
        for step in range(self._state["global_microbatch_index"], self.num_microbatches):
            rng = random.Random(_stable_uint64(self.algorithm_version, self.seed, step, self.rank))
            batch = []
            for _ in range(self.batch_size):
                task = rng.randrange(len(self.buckets))
                bucket, bounds = self.buckets[task], self._bounds[task]
                episode = rng.randrange(len(bounds) - 1)
                frame = rng.randrange(bounds[episode], bounds[episode + 1])
                # All repositories share the single validated collation geometry.
                batch.append(SampleRoute(bucket.source_index, bucket.indices[frame],
                                         bucket.source_id, bucket.repo_id, bucket.id, bucket_index=0))
            self._record_yielded_state(dict(self._state, global_microbatch_index=step + 1))
            yield batch


class MixedBucketBatchSampler(_AcknowledgedBatchSampler):
    """Sample one semantic bucket per batch and mix its source streams.

    Video-action data anchors the logical epoch. Each batch selects a target size,
    while individual samples may come from any source in the same collatable
    modality/view/training bucket.
    """

    strategy = "mixed_bucket_epoch"

    def __init__(
        self,
        buckets: Sequence[MixedShapeBucket],
        *,
        batch_size: int,
        world_size: int,
        rank: int,
        seed: int,
        source_alpha: float = 0.6,
        min_source_probability: float = 0.0,
        dataset_plan_digest: str | None = None,
        deferred_commit: bool = False,
    ) -> None:
        super().__init__(deferred_commit=deferred_commit)
        self.buckets = tuple(
            sorted(
                (
                    bucket
                    for bucket in buckets
                    if bucket.sample_count > 0 and bucket.sources
                ),
                key=lambda item: item.id,
            )
        )
        if not self.buckets:
            raise ValueError(
                "DATA_PLAN_SOURCE_EMPTY_TRAIN: mixed bucket sampler has no "
                "non-empty bucket"
            )
        for bucket in self.buckets:
            if bucket.modality != "video_action" or bucket.training_mode not in {"video_action", "manipulation"}:
                raise ValueError(f"Unsupported training mode: {bucket.training_mode!r}")
        self.batch_size = int(batch_size)
        self.world_size = max(int(world_size), 1)
        self.rank = int(rank)
        self.seed = int(seed)
        self.global_batch_size = int(self.batch_size * self.world_size)
        self.source_alpha = float(source_alpha)
        self.min_source_probability = float(min_source_probability)
        self.dataset_plan_digest = (
            None if dataset_plan_digest is None else str(dataset_plan_digest)
        )
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if self.rank < 0 or self.rank >= self.world_size:
            raise ValueError(
                f"rank must be in [0, {self.world_size}), got {self.rank}"
            )
        if self.source_alpha < 0.0:
            raise ValueError(
                f"source_alpha must be non-negative, got {self.source_alpha}"
            )
        if self.min_source_probability < 0.0:
            raise ValueError(
                "min_source_probability must be non-negative, "
                f"got {self.min_source_probability}"
            )

        self._source_probabilities = {
            bucket.id: self._resolve_source_probabilities(bucket)
            for bucket in self.buckets
        }
        self._bucket_batch_counts = self._resolve_bucket_batch_counts()
        if sum(self._bucket_batch_counts.values()) <= 0:
            raise ValueError(
                "DATA_PLAN_SOURCE_EMPTY_TRAIN: mixed bucket schedule is empty"
            )
        self.sampling_digest = self._sampling_digest()
        self._state: dict[str, Any] = {
            "schema": self.state_schema,
            "algorithm_version": MIXED_BUCKET_ALGORITHM_VERSION,
            "strategy": self.strategy,
            "sampling_digest": self.sampling_digest,
            "batch_size": self.batch_size,
            "world_size": self.world_size,
            "epoch": 0,
            "batch_offset": 0,
            "global_microbatch_index": 0,
            "source_offsets": {
                str(source.source_index): 0
                for bucket in self.buckets
                for source in bucket.sources
            },
        }

    def _durable_state(self) -> dict[str, Any]:
        return self._state

    def _replace_durable_state(self, state: Mapping[str, Any]) -> None:
        self._state = deepcopy(dict(state))

    def _resolve_source_probabilities(
        self,
        bucket: MixedShapeBucket,
    ) -> tuple[float, ...]:
        weights = [
            float(max(source.sample_count, 1)) ** self.source_alpha
            for source in bucket.sources
        ]
        total = sum(weights)
        probabilities = [weight / total for weight in weights]
        floor = self.min_source_probability
        if floor > 0.0 and floor * len(probabilities) < 1.0:
            probabilities = [
                probability * (1.0 - floor * len(probabilities)) + floor
                for probability in probabilities
            ]
            normalized = sum(probabilities)
            probabilities = [
                probability / normalized for probability in probabilities
            ]
        return tuple(float(value) for value in probabilities)

    def _expected_cover_batch_count(self, bucket: MixedShapeBucket) -> int:
        """Size an epoch so every source receives one pass in expectation."""

        covers = [
            int(math.ceil(source.sample_count / self.global_batch_size))
            for source in bucket.sources
        ]
        probabilities = self._resolve_source_probabilities(bucket)
        budget = float(sum(covers))
        for _ in range(256):
            required = sum(
                max(float(cover), probability * budget)
                for cover, probability in zip(
                    covers,
                    probabilities,
                    strict=True,
                )
            )
            if required <= budget + 1e-6:
                break
            budget = required
        return max(int(sum(covers)), int(math.ceil(budget)))

    def _resolve_bucket_batch_counts(self, buckets: Sequence[MixedShapeBucket] | None = None) -> dict[str, int]:
        buckets = self.buckets if buckets is None else buckets
        return {bucket.id: self._expected_cover_batch_count(bucket) for bucket in buckets}

    def _sampling_digest(self) -> str:
        payload = {
            "schema": "humaniom.mixed_bucket_sampling_identity.v1",
            "algorithm_version": MIXED_BUCKET_ALGORITHM_VERSION,
            "seed": self.seed,
            "global_batch_size": self.global_batch_size,
            "video_only_ratio": 0.0,
            "navigation_ratio": None,
            "source_alpha": self.source_alpha,
            "min_source_probability": self.min_source_probability,
            "dataset_plan_digest": self.dataset_plan_digest,
            "bucket_batch_counts": self._bucket_batch_counts,
            "buckets": [
                {
                    "id": bucket.id,
                    "bucket_index": bucket.bucket_index,
                    "modality": bucket.modality,
                    "training_mode": bucket.training_mode,
                    "sources": [
                        {
                            "source_index": source.source_index,
                            "source_id": source.source_id,
                            "repo_id": source.repo_id,
                            "sample_count": source.sample_count,
                            "sample_membership_digest": _index_membership_digest(
                                source.indices
                            ),
                            "height": source.height,
                            "width": source.width,
                        }
                        for source in bucket.sources
                    ],
                }
                for bucket in self.buckets
            ],
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.blake2s(encoded.encode("utf-8")).hexdigest()

    @property
    def full_epoch_microbatches(self) -> int:
        return int(sum(self._bucket_batch_counts.values()))

    @property
    def remaining_epoch_microbatches(self) -> int:
        return int(
            self.full_epoch_microbatches
            - int(self._state.get("batch_offset", 0))
        )

    @property
    def bucket_stats(self) -> list[tuple[str, int, float]]:
        total = max(self.full_epoch_microbatches, 1)
        return [
            (
                bucket.id,
                bucket.sample_count,
                float(self._bucket_batch_counts[bucket.id]) / float(total),
            )
            for bucket in self.buckets
            if self._bucket_batch_counts[bucket.id] > 0
        ]

    @property
    def bucket_batch_counts(self) -> dict[str, int]:
        """Return the exact number of microbatches assigned to each bucket."""

        return dict(self._bucket_batch_counts)

    @property
    def source_probabilities(self) -> dict[str, dict[str, float]]:
        """Return configured within-bucket source selection probabilities."""

        probabilities_by_bucket: dict[str, dict[str, float]] = {}
        for bucket in self.buckets:
            source_probabilities: Counter[str] = Counter()
            for source, probability in zip(
                bucket.sources,
                self._source_probabilities[bucket.id],
                strict=True,
            ):
                source_probabilities[source.source_id] += float(probability)
            probabilities_by_bucket[bucket.id] = dict(
                sorted(source_probabilities.items())
            )
        return probabilities_by_bucket

    def __len__(self) -> int:
        return self.remaining_epoch_microbatches

    def _epoch_schedule(self, epoch: int) -> list[str]:
        counts = self._bucket_batch_counts
        entries = [
            (bucket_id, occurrence)
            for bucket_id, count in counts.items()
            for occurrence in range(int(count))
        ]
        return [
            bucket_id
            for bucket_id, _occurrence in sorted(
                entries,
                key=lambda item: (
                    _stable_uint64(
                        MIXED_BUCKET_ALGORITHM_VERSION,
                        self.seed,
                        self.sampling_digest,
                        int(epoch),
                        item[0],
                        int(item[1]),
                    ),
                    item[0],
                    item[1],
                ),
            )
        ]

    @staticmethod
    def _weighted_position(
        probabilities: Sequence[float],
        *seed_parts: Any,
        cumulative_probabilities: Sequence[float] | None = None,
    ) -> int:
        threshold = (
            float(_stable_uint64(*seed_parts))
            / float((1 << 64) - 1)
        )
        if cumulative_probabilities is not None:
            return min(bisect_left(cumulative_probabilities, threshold), len(probabilities) - 1)
        cumulative = 0.0
        for index, probability in enumerate(probabilities):
            cumulative += float(probability)
            if threshold <= cumulative:
                return int(index)
        return int(len(probabilities) - 1)

    def _batch_routes(
        self,
        bucket: MixedShapeBucket,
        *,
        epoch: int,
        batch_position: int,
        state: Mapping[str, Any],
    ) -> tuple[list[SampleRoute], dict[str, Any]]:
        probabilities = self._source_probabilities[bucket.id]
        # Preserve the original left-to-right floating-point additions and
        # inclusive boundary rule; only replace repeated linear searches.
        cumulative_probabilities = []
        cumulative = 0.0
        for probability in probabilities:
            cumulative += float(probability)
            cumulative_probabilities.append(cumulative)
        reference_position = self._weighted_position(
            probabilities,
            MIXED_BUCKET_ALGORITHM_VERSION,
            self.seed,
            self.sampling_digest,
            epoch,
            batch_position,
            bucket.id,
            "reference",
            cumulative_probabilities=cumulative_probabilities,
        )
        reference = bucket.sources[reference_position]
        selected_positions = [
            self._weighted_position(
                probabilities,
                MIXED_BUCKET_ALGORITHM_VERSION,
                self.seed,
                self.sampling_digest,
                epoch,
                batch_position,
                bucket.id,
                "sample",
                global_slot,
                cumulative_probabilities=cumulative_probabilities,
            )
            for global_slot in range(self.global_batch_size)
        ]
        source_offsets = {
            str(key): int(value)
            for key, value in dict(state.get("source_offsets", {})).items()
        }
        prefixes = Counter(
            bucket.sources[position].source_index
            for position in selected_positions[: self.rank * self.batch_size]
        )
        routes: list[SampleRoute] = []
        local_begin = self.rank * self.batch_size
        for global_slot in range(local_begin, local_begin + self.batch_size):
            source = bucket.sources[selected_positions[global_slot]]
            source_key = str(source.source_index)
            stream_position = int(
                source_offsets.get(source_key, 0)
                + prefixes[source.source_index]
            )
            generation, generation_position = divmod(
                stream_position,
                source.sample_count,
            )
            permuted = _permuted_index(
                generation_position,
                length=source.sample_count,
                seed_parts=(
                    MIXED_BUCKET_ALGORITHM_VERSION,
                    self.seed,
                    self.sampling_digest,
                    epoch,
                    source.source_index,
                    generation,
                ),
            )
            prefixes[source.source_index] += 1
            routes.append(
                SampleRoute(
                    source_index=int(source.source_index),
                    local_index=int(source.indices[permuted]),
                    source_id=source.source_id,
                    repo_id=source.repo_id,
                    bucket_id=bucket.id,
                    sample_valid=True,
                    target_height=int(reference.height),
                    target_width=int(reference.width),
                    bucket_index=int(bucket.bucket_index),
                    reference_source_index=int(reference.source_index),
                )
            )

        selected_counts = Counter(
            bucket.sources[position].source_index
            for position in selected_positions
        )
        return routes, self._next_batch_state(state, source_offsets, selected_counts)

    def _next_batch_state(self, state, source_offsets, selected_counts):
        next_state = deepcopy(dict(state))
        next_offsets = dict(source_offsets)
        for source_index, count in selected_counts.items():
            source_key = str(source_index)
            next_offsets[source_key] = int(
                next_offsets.get(source_key, 0) + int(count)
            )
        next_state["source_offsets"] = next_offsets
        next_state["batch_offset"] = int(next_state["batch_offset"]) + 1
        next_state["global_microbatch_index"] = int(
            next_state["global_microbatch_index"]
        ) + 1
        if int(next_state["batch_offset"]) >= self.full_epoch_microbatches:
            next_state["epoch"] = int(next_state["epoch"]) + 1
            next_state["batch_offset"] = 0
            next_state["source_offsets"] = {
                key: 0 for key in next_offsets
            }
        return next_state

    def __iter__(self) -> Iterator[list[SampleRoute]]:
        self._pending_states.clear()
        local_state = deepcopy(self._state)
        epoch = int(local_state["epoch"])
        schedule = self._epoch_schedule(epoch)
        offset = int(local_state["batch_offset"])
        if offset < 0 or offset > len(schedule):
            raise ValueError(
                "DATA_PLAN_SAMPLER_STATE_INVALID: "
                f"batch_offset={offset} schedule_length={len(schedule)}"
            )
        bucket_by_id = {bucket.id: bucket for bucket in self.buckets}
        for batch_position in range(offset, len(schedule)):
            bucket = bucket_by_id[schedule[batch_position]]
            batch, local_state = self._batch_routes(
                bucket,
                epoch=epoch,
                batch_position=batch_position,
                state=local_state,
            )
            self._record_yielded_state(local_state)
            yield batch

    def set_epoch(self, epoch: int) -> None:
        if int(self._state.get("batch_offset", 0)) == 0:
            self._state["epoch"] = int(epoch)
            self._state["source_offsets"] = {
                key: 0
                for key in dict(self._state.get("source_offsets", {}))
            }


class WeightedCycleBatchSampler(_AcknowledgedBatchSampler):
    """Explicit source-weight sampler with deterministic cross-cycle credit."""

    def __init__(
        self,
        buckets: Sequence[ShapeBucket],
        *,
        batch_size: int,
        world_size: int,
        rank: int,
        seed: int,
        cycle_microbatches: int,
        num_microbatches: int,
        gradient_accumulation_steps: int | None = None,
        planned_optimizer_steps: int | None = None,
        source_weights: Mapping[str, float] | None = None,
        dataset_plan_digest: str | None = None,
        deferred_commit: bool = False,
    ) -> None:
        super().__init__(deferred_commit=deferred_commit)
        self.buckets = tuple(sorted((bucket for bucket in buckets if bucket.sample_count > 0), key=lambda item: item.id))
        if not self.buckets:
            raise ValueError("DATA_PLAN_SOURCE_EMPTY_TRAIN: weighted_cycle has no non-empty shape bucket")
        self.batch_size = int(batch_size)
        self.world_size = max(int(world_size), 1)
        self.rank = int(rank)
        self.seed = int(seed)
        self.cycle_microbatches = int(cycle_microbatches)
        self.num_microbatches = int(num_microbatches)
        self.gradient_accumulation_steps = (
            None
            if gradient_accumulation_steps is None
            else int(gradient_accumulation_steps)
        )
        self.planned_optimizer_steps = (
            None
            if planned_optimizer_steps is None
            else int(planned_optimizer_steps)
        )
        self.dataset_plan_digest = None if dataset_plan_digest is None else str(dataset_plan_digest)
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if self.cycle_microbatches <= 0:
            raise ValueError(f"cycle_microbatches must be positive, got {cycle_microbatches}")
        if self.num_microbatches <= 0:
            raise ValueError(f"num_microbatches must be positive, got {num_microbatches}")
        if self.gradient_accumulation_steps is not None and self.gradient_accumulation_steps <= 0:
            raise ValueError(
                "gradient_accumulation_steps must be positive, "
                f"got {gradient_accumulation_steps}"
            )
        if self.planned_optimizer_steps is not None and self.planned_optimizer_steps <= 0:
            raise ValueError(
                f"planned_optimizer_steps must be positive, got {planned_optimizer_steps}"
            )
        if (
            self.gradient_accumulation_steps is not None
            and self.planned_optimizer_steps is not None
            and self.num_microbatches
            != self.gradient_accumulation_steps * self.planned_optimizer_steps
        ):
            raise ValueError(
                "DATA_PLAN_TRAIN_PLAN_INVALID: "
                f"num_microbatches={self.num_microbatches} does not equal "
                f"planned_optimizer_steps={self.planned_optimizer_steps} * "
                f"gradient_accumulation_steps={self.gradient_accumulation_steps}"
            )
        if self.rank < 0 or self.rank >= self.world_size:
            raise ValueError(f"rank must be in [0, {self.world_size}), got {self.rank}")
        self.global_batch_size = int(self.batch_size * self.world_size)
        self._source_weights = self._resolve_source_weights(source_weights)
        self._bucket_probabilities = self._resolve_bucket_probabilities()
        self.sampling_digest = sampling_identity_digest(
            strategy="weighted_cycle",
            seed=self.seed,
            buckets=self.buckets,
            extra={
                "global_batch_size": self.global_batch_size,
                "cycle_microbatches": self.cycle_microbatches,
                "num_microbatches": self.num_microbatches,
                "gradient_accumulation_steps": self.gradient_accumulation_steps,
                "planned_optimizer_steps": self.planned_optimizer_steps,
                "dataset_plan_digest": self.dataset_plan_digest,
                "source_weights": {key: str(value) for key, value in sorted(self._source_weights.items())},
                "bucket_probabilities": {
                    key: str(value) for key, value in sorted(self._bucket_probabilities.items())
                },
            },
        )
        self._state: dict[str, Any] = {
            "schema": self.state_schema,
            "algorithm_version": WEIGHTED_CYCLE_ALGORITHM_VERSION,
            "strategy": "weighted_cycle",
            "sampling_digest": self.sampling_digest,
            "batch_size": self.batch_size,
            "world_size": self.world_size,
            "num_microbatches": self.num_microbatches,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "planned_optimizer_steps": self.planned_optimizer_steps,
            "global_microbatch_index": 0,
            "cycle_index": 0,
            "cycle_offset": 0,
            "cycle_schedule": [],
            "credits": {bucket.id: _json_fraction(Fraction(0)) for bucket in self.buckets},
            "bucket_occurrences": {bucket.id: 0 for bucket in self.buckets},
        }

    def _durable_state(self) -> dict[str, Any]:
        return self._state

    def _replace_durable_state(self, state: Mapping[str, Any]) -> None:
        self._state = deepcopy(dict(state))

    def _resolve_source_weights(self, overrides: Mapping[str, float] | None) -> dict[str, Fraction]:
        configured = dict(overrides or {})
        source_ids = sorted({bucket.source_id for bucket in self.buckets})
        out: dict[str, Fraction] = {}
        for source_id in source_ids:
            bucket_default = next(bucket.source_weight for bucket in self.buckets if bucket.source_id == source_id)
            raw = configured.get(source_id, bucket_default)
            weight = Fraction(str(float(raw)))
            if weight <= 0:
                raise ValueError(f"DATA_PLAN_WEIGHT_INVALID: source_id={source_id!r} weight={raw!r}")
            out[source_id] = weight
        unknown = sorted(set(configured) - set(source_ids))
        if unknown:
            raise ValueError(f"DATA_PLAN_SOURCE_WEIGHT_UNKNOWN: source_ids={unknown}")
        return out

    def _resolve_bucket_probabilities(self) -> dict[str, Fraction]:
        source_total = sum(self._source_weights.values(), Fraction(0))
        probabilities: dict[str, Fraction] = {}
        for source_id in sorted(self._source_weights):
            source_buckets = [bucket for bucket in self.buckets if bucket.source_id == source_id]
            strategy = str(source_buckets[0].repo_strategy or "size_temperature").strip().lower()
            alpha = float(source_buckets[0].repo_alpha)
            by_repo: dict[str, list[ShapeBucket]] = {}
            for bucket in source_buckets:
                if str(bucket.repo_strategy or "size_temperature").strip().lower() != strategy:
                    raise ValueError(f"DATA_PLAN_REPO_STRATEGY_CONFLICT: source_id={source_id!r}")
                by_repo.setdefault(bucket.repo_id, []).append(bucket)

            repo_weights: dict[str, Fraction] = {}
            for repo_id, repo_buckets in by_repo.items():
                length = sum(bucket.sample_count for bucket in repo_buckets)
                if strategy == "uniform":
                    raw_weight = 1.0
                elif strategy == "proportional":
                    raw_weight = float(length)
                elif strategy == "size_temperature":
                    raw_weight = float(length) ** alpha
                else:
                    raise ValueError(
                        f"DATA_PLAN_REPO_STRATEGY_INVALID: source_id={source_id!r} strategy={strategy!r}"
                    )
                repo_weights[repo_id] = Fraction(str(raw_weight))
            repo_total = sum(repo_weights.values(), Fraction(0))
            source_probability = self._source_weights[source_id] / source_total
            for repo_id, repo_buckets in by_repo.items():
                repo_probability = repo_weights[repo_id] / repo_total
                repo_length = sum(bucket.sample_count for bucket in repo_buckets)
                for bucket in repo_buckets:
                    within_repo = Fraction(bucket.sample_count, repo_length)
                    probabilities[bucket.id] = source_probability * repo_probability * within_repo

        probability_total = sum(probabilities.values(), Fraction(0))
        if probability_total <= 0:
            raise ValueError("DATA_PLAN_WEIGHT_INVALID: resolved bucket probability sum is zero")
        return {key: value / probability_total for key, value in probabilities.items()}

    @property
    def bucket_probabilities(self) -> dict[str, float]:
        return {key: float(value) for key, value in self._bucket_probabilities.items()}

    @property
    def source_probabilities(self) -> dict[str, float]:
        out: dict[str, Fraction] = {}
        bucket_by_id = {bucket.id: bucket for bucket in self.buckets}
        for bucket_id, probability in self._bucket_probabilities.items():
            source_id = bucket_by_id[bucket_id].source_id
            out[source_id] = out.get(source_id, Fraction(0)) + probability
        return {key: float(value) for key, value in out.items()}

    def __len__(self) -> int:
        return int(self.num_microbatches)

    def _ensure_cycle(self, state: Mapping[str, Any]) -> dict[str, Any]:
        if state.get("cycle_schedule"):
            return deepcopy(dict(state))
        next_state = deepcopy(dict(state))
        credits = {
            bucket.id: _fraction_from_json(next_state["credits"].get(bucket.id, [0, 1]))
            for bucket in self.buckets
        }
        for bucket_id, probability in self._bucket_probabilities.items():
            credits[bucket_id] += int(self.cycle_microbatches) * probability

        schedule: list[str] = []
        for _ in range(self.cycle_microbatches):
            bucket_id = min(
                credits,
                key=lambda key: (-credits[key], key),
            )
            schedule.append(bucket_id)
            credits[bucket_id] -= 1

        quota_by_bucket = Counter(schedule)
        assigned_by_bucket = {bucket_id: 0 for bucket_id in quota_by_bucket}
        ordered_schedule: list[str] = []
        cycle_index = int(next_state["cycle_index"])
        tie_break = {
            bucket_id: _stable_uint64(
                WEIGHTED_CYCLE_ALGORITHM_VERSION,
                self.seed,
                self.sampling_digest,
                cycle_index,
                bucket_id,
                "cycle_tie_break",
            )
            for bucket_id in quota_by_bucket
        }
        for position in range(1, self.cycle_microbatches + 1):
            candidates = [
                bucket_id
                for bucket_id, quota in quota_by_bucket.items()
                if assigned_by_bucket[bucket_id] < int(quota)
            ]
            bucket_id = min(
                candidates,
                key=lambda key: (
                    -(
                        Fraction(int(position) * int(quota_by_bucket[key]), self.cycle_microbatches)
                        - int(assigned_by_bucket[key])
                    ),
                    tie_break[key],
                    key,
                ),
            )
            ordered_schedule.append(bucket_id)
            assigned_by_bucket[bucket_id] += 1
        next_state["cycle_schedule"] = ordered_schedule
        next_state["credits"] = {key: _json_fraction(value) for key, value in credits.items()}
        next_state["cycle_offset"] = 0
        return next_state

    def _batch_routes(self, bucket: ShapeBucket, occurrence: int) -> list[SampleRoute]:
        local_begin = int(self.rank * self.batch_size)
        routes: list[SampleRoute] = []
        for local_slot in range(self.batch_size):
            stream_position = int(occurrence * self.global_batch_size + local_begin + local_slot)
            generation = int(stream_position // bucket.sample_count)
            generation_position = int(stream_position % bucket.sample_count)
            permuted = _permuted_index(
                generation_position,
                length=bucket.sample_count,
                seed_parts=(
                    WEIGHTED_CYCLE_ALGORITHM_VERSION,
                    self.seed,
                    self.sampling_digest,
                    bucket.id,
                    generation,
                ),
            )
            routes.append(
                SampleRoute(
                    source_index=int(bucket.source_index),
                    local_index=int(bucket.indices[permuted]),
                    source_id=bucket.source_id,
                    repo_id=bucket.repo_id,
                    bucket_id=bucket.id,
                    sample_valid=True,
                )
            )
        return routes

    @staticmethod
    def _advance_state(state: Mapping[str, Any], bucket_id: str) -> dict[str, Any]:
        next_state = deepcopy(dict(state))
        next_state["global_microbatch_index"] = int(next_state["global_microbatch_index"]) + 1
        next_state["cycle_offset"] = int(next_state["cycle_offset"]) + 1
        occurrences = dict(next_state.get("bucket_occurrences", {}))
        occurrences[bucket_id] = int(occurrences.get(bucket_id, 0)) + 1
        next_state["bucket_occurrences"] = occurrences
        schedule = list(next_state.get("cycle_schedule", []))
        if int(next_state["cycle_offset"]) >= len(schedule):
            next_state["cycle_index"] = int(next_state["cycle_index"]) + 1
            next_state["cycle_offset"] = 0
            next_state["cycle_schedule"] = []
        return next_state

    def __iter__(self) -> Iterator[list[SampleRoute]]:
        self._pending_states.clear()
        local_state = deepcopy(self._state)
        bucket_by_id = {bucket.id: bucket for bucket in self.buckets}
        while int(local_state["global_microbatch_index"]) < self.num_microbatches:
            local_state = self._ensure_cycle(local_state)
            schedule = list(local_state["cycle_schedule"])
            offset = int(local_state["cycle_offset"])
            if offset < 0 or offset >= len(schedule):
                raise ValueError(
                    f"DATA_PLAN_SAMPLER_STATE_INVALID: cycle_offset={offset} schedule_length={len(schedule)}"
                )
            bucket_id = schedule[offset]
            occurrence = int(local_state["bucket_occurrences"].get(bucket_id, 0))
            batch = self._batch_routes(bucket_by_id[bucket_id], occurrence)
            local_state = self._advance_state(local_state, bucket_id)
            self._record_yielded_state(local_state)
            yield batch

    def set_epoch(self, epoch: int) -> None:
        """Weighted sampling has no epoch semantics; external epoch is ignored."""

        del epoch


__all__ = [
    "BucketSource",
    "ConcatEpochBatchSampler",
    "MixedBucketBatchSampler",
    "MixedShapeBucket",
    "SampleRoute",
    "ShapeBucket",
    "WeightedCycleBatchSampler",
    "concat_microbatches_for_optimizer_steps",
    "sampling_identity_digest",
]
