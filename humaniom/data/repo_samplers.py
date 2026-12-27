"""Deterministic repo-homogeneous and multi-source batch samplers."""

from __future__ import annotations

import math

import torch
from torch.utils.data import ConcatDataset, Dataset

from humaniom.data.sampling import (
    ConcatEpochBatchSampler,
    WeightedCycleBatchSampler,
)


class _Bucket:
    name: str
    indices: list[int]

def _gcd(a: int, b: int) -> int:
    a = abs(int(a))
    b = abs(int(b))
    while b:
        a, b = b, a % b
    return a

def _pick_coprime_step(length: int, *, generator: torch.Generator) -> int:
    length = max(int(length), 1)
    if length <= 2:
        return 1
    for _ in range(64):
        step = int(torch.randint(1, length, (1,), generator=generator).item())
        if _gcd(step, length) == 1:
            return step
    for step in range(1, length):
        if _gcd(step, length) == 1:
            return step
    return 1

def _without_replacement_order(length: int, *, generator: torch.Generator) -> tuple[int, int]:
    length = max(int(length), 1)
    start = int(torch.randint(0, length, (1,), generator=generator).item()) if length > 1 else 0
    step = _pick_coprime_step(length, generator=generator)
    return start, step

def _permute_pos(pos: int, *, start: int, step: int, length: int) -> int:
    return int((int(start) + int(pos) * int(step)) % int(length))

def _cover_batch_count(length: int, *, global_batch_size: int) -> int:
    length = max(int(length), 0)
    global_batch_size = max(int(global_batch_size), 1)
    if length <= 0:
        return 0
    return int((length + global_batch_size - 1) // global_batch_size)

def _iter_cover_source_plan(
    *,
    cover_batches: list[int],
    prob: torch.Tensor,
    generator: torch.Generator,
):
    remaining = [max(int(v), 0) for v in cover_batches]
    total = sum(remaining)
    if total <= 0:
        return

    weights = prob.clone().to(dtype=torch.float64)
    for _ in range(total):
        mask = torch.tensor([1.0 if value > 0 else 0.0 for value in remaining], dtype=torch.float64)
        masked = weights * mask
        weight_sum = float(masked.sum().item())
        if weight_sum <= 0.0:
            return
        masked = masked / weight_sum
        source_idx = int(torch.multinomial(masked, num_samples=1, replacement=True, generator=generator).item())
        remaining[source_idx] -= 1
        yield source_idx

def _iter_cover_source_plan_diverse(
    *,
    cover_batches: list[int],
    prob: torch.Tensor,
    generator: torch.Generator,
    window_size: int,
):
    remaining = [max(int(v), 0) for v in cover_batches]
    total = sum(remaining)
    if total <= 0:
        return

    window_size = max(int(window_size), 1)
    if window_size <= 1:
        yield from _iter_cover_source_plan(
            cover_batches=cover_batches,
            prob=prob,
            generator=generator,
        )
        return

    weights = prob.clone().to(dtype=torch.float64)
    while sum(remaining) > 0:
        used_in_window: set[int] = set()
        for _ in range(window_size):
            active = [idx for idx, value in enumerate(remaining) if value > 0]
            if not active:
                return
            preferred = [idx for idx in active if idx not in used_in_window]
            candidates = preferred if preferred else active
            mask = torch.tensor(
                [1.0 if idx in candidates else 0.0 for idx in range(len(remaining))],
                dtype=torch.float64,
            )
            masked = weights * mask
            weight_sum = float(masked.sum().item())
            if weight_sum <= 0.0:
                return
            masked = masked / weight_sum
            source_idx = int(torch.multinomial(masked, num_samples=1, replacement=True, generator=generator).item())
            remaining[source_idx] -= 1
            used_in_window.add(source_idx)
            yield source_idx

def _solve_epoch_batch_budget(
    *,
    cover_batches: list[int],
    prob: torch.Tensor,
) -> int:
    cover = [max(int(value), 0) for value in cover_batches]
    total = sum(cover)
    if total <= 0:
        return 0

    weights = prob.clone().to(dtype=torch.float64)
    if float(weights.sum().item()) <= 0.0:
        return int(total)
    weights = weights / weights.sum()

    budget = float(total)
    for _ in range(256):
        required = 0.0
        for idx, min_batches in enumerate(cover):
            required += max(float(min_batches), float(weights[idx].item()) * budget)
        if required <= budget + 1e-6:
            break
        budget = float(required)
    return max(int(total), int(math.ceil(budget)))

def _allocate_epoch_target_batches(
    *,
    cover_batches: list[int],
    prob: torch.Tensor,
    total_batches: int,
    generator: torch.Generator,
) -> list[int]:
    cover = [max(int(value), 0) for value in cover_batches]
    total_batches = max(int(total_batches), 0)
    if total_batches <= 0:
        return [0 for _ in cover]

    weights = prob.clone().to(dtype=torch.float64)
    if float(weights.sum().item()) <= 0.0:
        counts = cover[:]
        if counts:
            counts[0] += max(total_batches - sum(counts), 0)
        return counts
    weights = weights / weights.sum()

    target = weights * float(total_batches)
    counts = [max(cover[idx], int(torch.floor(target[idx]).item())) for idx in range(len(cover))]
    assigned = sum(int(value) for value in counts)

    if assigned > total_batches:
        deficit = int(assigned - total_batches)
        order = sorted(
            range(len(counts)),
            key=lambda idx: (counts[idx] - cover[idx], float(target[idx].item()) - float(counts[idx])),
            reverse=True,
        )
        for idx in order:
            if deficit <= 0:
                break
            removable = max(int(counts[idx] - cover[idx]), 0)
            if removable <= 0:
                continue
            take = min(removable, deficit)
            counts[idx] -= int(take)
            deficit -= int(take)
        assigned = sum(int(value) for value in counts)

    remaining = int(total_batches - assigned)
    if remaining > 0 and len(counts) > 0:
        refill = torch.multinomial(weights, num_samples=remaining, replacement=True, generator=generator)
        for idx in refill.tolist():
            counts[int(idx)] += 1
    return counts

def _build_epoch_source_plan(
    *,
    cover_batches: list[int],
    prob: torch.Tensor,
    total_batches: int,
    generator: torch.Generator,
) -> list[int]:
    target_batches = _allocate_epoch_target_batches(
        cover_batches=cover_batches,
        prob=prob,
        total_batches=total_batches,
        generator=generator,
    )
    return target_batches

def _make_bucket_name(dataset_obj, *, repo_id: str | None, source_yaml: str | None, tag: str | None, fallback: str) -> str:
    repo = str(repo_id or "unknown_repo")
    source = str(source_yaml or "unknown_source")
    ds_tag = str(tag or "unknown_tag")
    return f"{source}|{ds_tag}|{repo}|{fallback}"

def _append_repo_ranges_from_wan_dataset(dataset_obj, *, global_offset: int, out: dict[str, list[int]]) -> bool:
    lrd = getattr(dataset_obj, "lerobot_dataset", None)
    if lrd is None:
        return False

    stride = 1
    base = lrd
    if hasattr(base, "stride") and hasattr(base, "dataset"):
        try:
            stride = max(1, int(base.stride))
            base = base.dataset
        except Exception:
            stride = 1

    if not (hasattr(base, "cumulative_sizes") and hasattr(base, "_datasets")):
        return False

    ds_len = int(len(dataset_obj))
    prev = 0
    for ds_idx, (cum, sub_ds) in enumerate(zip(base.cumulative_sizes, base._datasets, strict=False)):
        begin = int(prev)
        end = int(cum)
        prev = int(cum)
        if end <= begin:
            continue
        if stride > 1:
            local_start = (begin + stride - 1) // stride
            local_end = (end + stride - 1) // stride
        else:
            local_start = begin
            local_end = end
        local_start = max(0, int(local_start))
        local_end = min(ds_len, int(local_end))
        if local_end <= local_start:
            continue

        name = _make_bucket_name(
            dataset_obj,
            repo_id=getattr(sub_ds, "repo_id", None),
            source_yaml=getattr(sub_ds, "_source_yaml", None),
            tag=getattr(sub_ds, "_dataset_tag", None),
            fallback=f"repo_idx_{ds_idx}",
        )
        bucket = out.setdefault(name, [])
        bucket.extend(range(global_offset + local_start, global_offset + local_end))
    return True

def _build_repo_buckets(dataset: Dataset) -> list[_Bucket]:
    buckets: dict[str, list[int]] = {}

    if isinstance(dataset, ConcatDataset):
        offset = 0
        for sub_idx, sub_ds in enumerate(dataset.datasets):
            sub_len = int(len(sub_ds))
            if sub_len <= 0:
                continue
            ok = _append_repo_ranges_from_wan_dataset(sub_ds, global_offset=offset, out=buckets)
            if not ok:
                name = _make_bucket_name(
                    sub_ds,
                    repo_id=getattr(sub_ds, "repo_id", None),
                    source_yaml=getattr(sub_ds, "_source_yaml", None),
                    tag=getattr(sub_ds, "_dataset_tag", None),
                    fallback=f"concat_subdataset_{sub_idx}",
                )
                buckets.setdefault(name, []).extend(range(offset, offset + sub_len))
            offset += sub_len
    else:
        total = int(len(dataset))
        if total > 0:
            ok = _append_repo_ranges_from_wan_dataset(dataset, global_offset=0, out=buckets)
            if not ok:
                name = _make_bucket_name(
                    dataset,
                    repo_id=getattr(dataset, "repo_id", None),
                    source_yaml=getattr(dataset, "_source_yaml", None),
                    tag=getattr(dataset, "_dataset_tag", None),
                    fallback="single_dataset",
                )
                buckets.setdefault(name, []).extend(range(total))

    out = [_Bucket(name=name, indices=indices) for name, indices in buckets.items() if indices]
    if not out:
        raise ValueError("Cannot build repo buckets: no indices found in train dataset.")
    return out

class RepoHomogeneousBatchSampler:
    """Yield fixed-size batches where each batch comes from one repo bucket.

    All ranks sample from the same bucket on the same training step, while each
    rank draws different indices from that bucket. This avoids straggler steps
    where one rank blocks on a much slower dataset source than the others.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        batch_size: int,
        world_size: int,
        rank: int,
        seed: int,
        alpha: float = 0.6,
        min_prob: float = 0.0,
        drop_last: bool = True,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.world_size = max(int(world_size), 1)
        self.rank = int(rank)
        self.seed = int(seed)
        self.alpha = float(alpha)
        self.min_prob = max(0.0, float(min_prob))
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.global_batch_size = max(int(self.batch_size * self.world_size), 1)

        self._buckets = _build_repo_buckets(dataset)
        lengths = torch.tensor([len(bucket.indices) for bucket in self._buckets], dtype=torch.float64)
        prob = lengths.pow(float(self.alpha))
        prob = prob / prob.sum()
        if self.min_prob > 0.0 and self.min_prob * len(self._buckets) < 1.0:
            prob = prob * (1.0 - self.min_prob * len(self._buckets)) + self.min_prob
            prob = prob / prob.sum()
        self._prob = prob

        self._bucket_cover_batches = [
            _cover_batch_count(len(bucket.indices), global_batch_size=self.global_batch_size)
            for bucket in self._buckets
        ]
        total_rank_batches = _solve_epoch_batch_budget(
            cover_batches=self._bucket_cover_batches,
            prob=self._prob,
        )
        self._rank_batches = max(int(total_rank_batches), 1) if total_rank_batches > 0 else 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return int(self._rank_batches)

    @property
    def bucket_stats(self) -> list[tuple[str, int, float]]:
        return [
            (bucket.name, len(bucket.indices), float(self._prob[idx].item()))
            for idx, bucket in enumerate(self._buckets)
        ]

    def __iter__(self):
        shared_generator = torch.Generator(device="cpu")
        shared_generator.manual_seed(self.seed + self.epoch)

        target_batches = _build_epoch_source_plan(
            cover_batches=self._bucket_cover_batches,
            prob=self._prob,
            total_batches=self._rank_batches,
            generator=shared_generator,
        )
        if not target_batches:
            return

        bucket_orders = [
            _without_replacement_order(len(bucket.indices), generator=shared_generator) for bucket in self._buckets
        ]
        bucket_offsets = [0 for _ in self._buckets]

        for bucket_idx in _iter_cover_source_plan(
            cover_batches=target_batches,
            prob=self._prob,
            generator=shared_generator,
        ):
            bucket = self._buckets[bucket_idx].indices
            if not bucket:
                continue
            start, step = bucket_orders[bucket_idx]
            offset = int(bucket_offsets[bucket_idx])
            global_pos_begin = int(offset * self.global_batch_size)
            bucket_offsets[bucket_idx] = offset + 1

            local_begin = int(self.rank * self.batch_size)
            local_end = int(local_begin + self.batch_size)
            batch = []
            for global_pos in range(global_pos_begin + local_begin, global_pos_begin + local_end):
                permuted = _permute_pos(global_pos, start=start, step=step, length=len(bucket))
                batch.append(int(bucket[permuted]))
            yield batch

class MultiSourceBatchSampler:
    """Yield route tokens `(source_idx, local_idx)` for one source per batch.

    All ranks sample the same source on the same training step, while each rank
    draws different local samples from that source.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        batch_size: int,
        world_size: int,
        rank: int,
        seed: int,
        alpha: float = 0.6,
        min_prob: float = 0.0,
        drop_last: bool = True,
        grad_accum_steps: int = 1,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        source_stats = getattr(dataset, "source_stats", None)
        if not source_stats:
            raise ValueError("MultiSourceBatchSampler requires dataset.source_stats")

        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.world_size = max(int(world_size), 1)
        self.rank = int(rank)
        self.seed = int(seed)
        self.alpha = float(alpha)
        self.min_prob = max(0.0, float(min_prob))
        self.drop_last = bool(drop_last)
        self.grad_accum_steps = max(int(grad_accum_steps), 1)
        self.epoch = 0
        self._sources = list(source_stats)
        self.global_batch_size = max(int(self.batch_size * self.world_size), 1)
        if any(getattr(source, "video_only", False) for source in self._sources):
            raise ValueError("Multi-source training requires action data")

        lengths = torch.tensor([max(int(source.length), 1) for source in self._sources], dtype=torch.float64)
        raw_weights = lengths.pow(float(self.alpha))
        prob = raw_weights / raw_weights.sum()
        if self.min_prob > 0.0 and self.min_prob * len(self._sources) < 1.0 and float(prob.sum().item()) > 0.0:
            prob = prob * (1.0 - self.min_prob * len(self._sources)) + self.min_prob
            prob = prob / prob.sum()
        self._prob = prob

        self._source_cover_batches = [
            _cover_batch_count(int(source.length), global_batch_size=self.global_batch_size)
            for source in self._sources
        ]
        total_rank_batches = _solve_epoch_batch_budget(
            cover_batches=self._source_cover_batches,
            prob=self._prob,
        )
        self._rank_batches = max(int(total_rank_batches), 1) if total_rank_batches > 0 else 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return int(self._rank_batches)

    @property
    def bucket_stats(self) -> list[tuple[str, int, float]]:
        return [
            (
                str(
                    getattr(
                        source,
                        "name",
                        getattr(source, "source_id", f"source_{idx}"),
                    )
                ),
                int(source.length),
                float(self._prob[idx].item()),
            )
            for idx, source in enumerate(self._sources)
        ]

    def __iter__(self):
        shared_generator = torch.Generator(device="cpu")
        shared_generator.manual_seed(self.seed + self.epoch)

        target_batches = _build_epoch_source_plan(
            cover_batches=self._source_cover_batches,
            prob=self._prob,
            total_batches=self._rank_batches,
            generator=shared_generator,
        )
        if not target_batches:
            return

        source_orders = [
            _without_replacement_order(max(int(source.length), 1), generator=shared_generator) for source in self._sources
        ]
        source_offsets = [0 for _ in self._sources]

        for source_idx in _iter_cover_source_plan_diverse(
            cover_batches=target_batches,
            prob=self._prob,
            generator=shared_generator,
            window_size=self.grad_accum_steps,
        ):
            source = self._sources[source_idx]
            length = max(int(source.length), 1)
            start, step = source_orders[source_idx]
            offset = int(source_offsets[source_idx])
            global_pos_begin = int(offset * self.global_batch_size)
            source_offsets[source_idx] = offset + 1

            local_begin = int(self.rank * self.batch_size)
            local_end = int(local_begin + self.batch_size)
            batch = []
            for global_pos in range(global_pos_begin + local_begin, global_pos_begin + local_end):
                local_index = _permute_pos(global_pos, start=start, step=step, length=length)
                batch.append((int(source.source_idx), int(local_index)))
            yield batch


__all__ = [
    "ConcatEpochBatchSampler",
    "MultiSourceBatchSampler",
    "RepoHomogeneousBatchSampler",
    "WeightedCycleBatchSampler",
]
