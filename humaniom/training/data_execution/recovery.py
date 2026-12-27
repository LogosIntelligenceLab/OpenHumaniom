"""Task-neutral DataLoader recovery, diagnostics, and device prefetch."""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from collections.abc import Mapping

import torch
import torch.distributed as dist
from transformers.trainer_utils import seed_worker

from humaniom.data.storage.errors import MissingEpisodeAssetError


def _seed_and_configure_worker(
    worker_id: int,
    *,
    num_workers: int,
    rank: int,
    enable_stack_dump: bool,
) -> None:
    seed_worker(worker_id, num_workers=num_workers, rank=rank)
    if not enable_stack_dump or not hasattr(signal, "SIGUSR1"):
        return
    try:
        import faulthandler

        faulthandler.enable(file=sys.stderr, all_threads=True)
        faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True, chain=False)
        print(
            f"[rank_ready_dataloader] rank={rank} worker={worker_id} "
            f"worker_stack_dump_ready pid={os.getpid()} signal=SIGUSR1",
            flush=True,
        )
    except Exception as exc:
        try:
            signal.signal(signal.SIGUSR1, lambda *_args: None)
        except Exception:
            pass
        print(
            f"[rank_ready_dataloader] rank={rank} worker={worker_id} "
            f"worker_stack_dump_setup_failed error={type(exc).__name__}: {exc}",
            flush=True,
        )


def _read_int_text(path: str) -> int | None:
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read().strip()
    except Exception:
        return None
    if not raw or raw == "max":
        return None
    try:
        return int(raw)
    except Exception:
        return None


def _read_cgroup_memory_stat(root: str) -> dict[str, int]:
    stats: dict[str, int] = {}
    path = os.path.join(root, "memory.stat")
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 2:
                    continue
                try:
                    stats[str(parts[0])] = int(parts[1])
                except Exception:
                    continue
    except Exception:
        pass
    return stats


def _stat_bytes(stats: Mapping[str, int], *names: str) -> int:
    for name in names:
        value = stats.get(name)
        if value is not None:
            return int(value)
    return 0


def _candidate_cgroup_dirs() -> list[str]:
    candidates = ["/sys/fs/cgroup"]
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(":")
                if len(parts) != 3:
                    continue
                controllers = set(filter(None, parts[1].split(",")))
                rel = parts[2].lstrip("/")
                if parts[0] == "0":
                    candidates.append(os.path.join("/sys/fs/cgroup", rel))
                if "memory" in controllers:
                    candidates.append(os.path.join("/sys/fs/cgroup/memory", rel))
    except Exception:
        pass
    candidates.append("/sys/fs/cgroup/memory")
    deduped: list[str] = []
    seen: set[str] = set()
    for path in candidates:
        norm = os.path.normpath(path)
        if norm not in seen:
            seen.add(norm)
            deduped.append(norm)
    return deduped


def _cgroup_memory_usage() -> dict[str, float | str | None]:
    for root in _candidate_cgroup_dirs():
        current = _read_int_text(os.path.join(root, "memory.current"))
        limit = _read_int_text(os.path.join(root, "memory.max"))
        if current is None or limit is None:
            current = _read_int_text(os.path.join(root, "memory.usage_in_bytes"))
            limit = _read_int_text(os.path.join(root, "memory.limit_in_bytes"))
        if current is None or limit is None:
            continue
        if limit <= 0 or limit >= (1 << 60):
            continue
        stats = _read_cgroup_memory_stat(root)
        inactive_file = _stat_bytes(stats, "inactive_file", "total_inactive_file")
        active_file = _stat_bytes(stats, "active_file", "total_active_file")
        file_cache = _stat_bytes(stats, "file", "cache", "total_cache")
        anon = _stat_bytes(stats, "anon", "rss", "total_rss")
        shmem = _stat_bytes(stats, "shmem", "total_shmem")
        slab = _stat_bytes(stats, "slab", "total_slab")
        reclaimable = min(max(int(inactive_file), 0), max(int(current), 0))
        effective_current = max(int(current) - reclaimable, 0)
        pct = float(current) / float(limit) * 100.0
        effective_pct = float(effective_current) / float(limit) * 100.0
        return {
            "current_mb": float(current) / 1024.0 / 1024.0,
            "effective_current_mb": float(effective_current) / 1024.0 / 1024.0,
            "reclaimable_inactive_file_mb": float(reclaimable) / 1024.0 / 1024.0,
            "anon_mb": float(anon) / 1024.0 / 1024.0,
            "file_mb": float(file_cache) / 1024.0 / 1024.0,
            "inactive_file_mb": float(inactive_file) / 1024.0 / 1024.0,
            "active_file_mb": float(active_file) / 1024.0 / 1024.0,
            "shmem_mb": float(shmem) / 1024.0 / 1024.0,
            "slab_mb": float(slab) / 1024.0 / 1024.0,
            "limit_mb": float(limit) / 1024.0 / 1024.0,
            "pct": pct,
            "effective_pct": effective_pct,
            "source": root,
        }
    return {"current_mb": None, "limit_mb": None, "pct": None, "source": None}


def _format_mb(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.1f}"


class _IteratorResourceSnapshot:
    """Keep worker resources reachable after a wrapper iterator unwinds."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._workers: list = []
        self._queues: list = []
        self._shutdown_targets: list = []
        self._worker_ids: set[int] = set()
        self._queue_ids: set[int] = set()
        self._shutdown_target_ids: set[int] = set()

    @staticmethod
    def _append_unique(values: list, seen: set[int], candidates) -> None:
        for candidate in candidates:
            candidate_id = id(candidate)
            if candidate_id in seen:
                continue
            seen.add(candidate_id)
            values.append(candidate)

    def capture(self, objects) -> None:
        workers = []
        queues = []
        shutdown_targets = []
        for obj in objects:
            try:
                workers.extend(list(getattr(obj, "_workers", None) or []))
            except Exception:
                pass
            try:
                queues.extend(list(getattr(obj, "_index_queues", None) or []))
            except Exception:
                pass
            for attr in ("_worker_result_queue", "_data_queue"):
                try:
                    queue = getattr(obj, attr, None)
                except Exception:
                    queue = None
                if queue is not None:
                    queues.append(queue)
            try:
                shutdown = getattr(obj, "_shutdown_workers", None)
            except Exception:
                shutdown = None
            try:
                close = getattr(obj, "close", None)
            except Exception:
                close = None
            if callable(shutdown) or callable(close):
                shutdown_targets.append(obj)

        with self._lock:
            self._append_unique(self._workers, self._worker_ids, workers)
            self._append_unique(self._queues, self._queue_ids, queues)
            self._append_unique(
                self._shutdown_targets,
                self._shutdown_target_ids,
                shutdown_targets,
            )

    def has_workers(self) -> bool:
        with self._lock:
            return bool(self._workers)

    def workers(self) -> list:
        with self._lock:
            return list(self._workers)

    def queues(self) -> list:
        with self._lock:
            return list(self._queues)

    def shutdown_targets(self) -> list:
        with self._lock:
            return list(self._shutdown_targets)


class AsyncDevicePrefetcher:
    """Move the next batch to CUDA on a side stream while the current batch trains."""

    def __init__(
        self,
        dataloader,
        *,
        device,
        enabled: bool,
        non_blocking: bool = True,
        prefetch_depth: int = 1,
    ) -> None:
        self.dataloader = dataloader
        self.device = torch.device(device)
        self.enabled = bool(enabled) and self.device.type == "cuda" and torch.cuda.is_available()
        self.non_blocking = bool(non_blocking)
        self.prefetch_depth = max(1, int(prefetch_depth))

    def __len__(self) -> int:
        return len(self.dataloader)

    def __getattr__(self, name: str):
        return getattr(self.dataloader, name)

    def _to_device(self, value):
        if torch.is_tensor(value):
            return value.to(device=self.device, non_blocking=self.non_blocking)
        if isinstance(value, Mapping):
            return {key: self._to_device(item) for key, item in value.items()}
        if isinstance(value, tuple) and hasattr(value, "_fields"):
            return type(value)(*(self._to_device(item) for item in value))
        if isinstance(value, tuple):
            return tuple(self._to_device(item) for item in value)
        if isinstance(value, list):
            return [self._to_device(item) for item in value]
        return value

    def _record_stream(self, value, stream: torch.cuda.Stream) -> None:
        if torch.is_tensor(value):
            if value.is_cuda:
                value.record_stream(stream)
            return
        if isinstance(value, Mapping):
            for item in value.values():
                self._record_stream(item, stream)
            return
        if isinstance(value, (tuple, list)):
            for item in value:
                self._record_stream(item, stream)

    def __iter__(self):
        if not self.enabled:
            yield from self.dataloader
            return

        iterator = iter(self.dataloader)
        prefetch_stream = torch.cuda.Stream(device=self.device)

        def _prefetch_next():
            try:
                batch = next(iterator)
            except StopIteration:
                return None, True
            with torch.cuda.stream(prefetch_stream):
                batch = self._to_device(batch)
            return batch, False

        next_batch, done = _prefetch_next()
        while not done:
            current_stream = torch.cuda.current_stream(device=self.device)
            current_stream.wait_stream(prefetch_stream)
            batch = next_batch
            self._record_stream(batch, current_stream)
            next_batch, done = _prefetch_next()
            yield batch


class CoordinatedDataFetchError(RuntimeError):
    """Every participating rank agreed to stop loading before a forward pass."""


class RankReadyDataLoaderGuard:
    """Synchronize rank readiness after data fetch and before model forward.

    A slow or stuck DataLoader worker should fail or recover while all ranks are
    still outside the model forward/backward path. This wrapper turns local
    fetch failures into a tiny cross-rank status exchange so successful ranks
    discard their current batch instead of entering an allreduce without the
    lagging rank.
    """

    _STATUS_FAIL = 0
    _STATUS_OK = 1
    _STATUS_END = 2
    _STATUS_MEMORY = 3
    _STATUS_FATAL = 4
    _STATUS_CONTRACT = 5
    _STATUS_MISSING_EPISODE_ASSET = 6

    def __init__(
        self,
        dataloader,
        *,
        device,
        enabled: bool,
        max_fetch_retries: int = 1,
        max_global_skips: int = 100,
        log_every: int = 1,
        batch_sampler=None,
        memory_guard_enabled: bool = False,
        memory_threshold_pct: float = 95.0,
        memory_effective_guard: bool = False,
        rebuild_warmup_timeout_s: float = 0.0,
        hard_worker_shutdown: bool = False,
        worker_shutdown_grace_s: float = 5.0,
        worker_stack_dump: bool = False,
        max_consecutive_rebuild_failures: int = 0,
        retain_workers_on_collate_shape_error: bool = False,
    ) -> None:
        self.dataloader = dataloader
        self.device = torch.device(device)
        self.enabled = bool(enabled)
        self.max_fetch_retries = max(int(max_fetch_retries), 0)
        self.max_global_skips = max(int(max_global_skips), 1)
        self.log_every = max(int(log_every), 1)
        self.batch_sampler = batch_sampler
        self.memory_guard_enabled = bool(memory_guard_enabled)
        self.memory_threshold_pct = min(max(float(memory_threshold_pct), 1.0), 100.0)
        self.memory_effective_guard = bool(memory_effective_guard)
        self.fetch_timeout_s = max(float(getattr(dataloader, "timeout", 0.0) or 0.0), 0.0)
        self.rebuild_warmup_timeout_s = max(float(rebuild_warmup_timeout_s or 0.0), 0.0)
        self.hard_worker_shutdown = bool(hard_worker_shutdown)
        self.worker_shutdown_grace_s = max(float(worker_shutdown_grace_s or 0.0), 0.0)
        self.worker_stack_dump = bool(worker_stack_dump)
        self.max_consecutive_rebuild_failures = max(int(max_consecutive_rebuild_failures or 0), 0)
        self.retain_workers_on_collate_shape_error = bool(retain_workers_on_collate_shape_error)
        self._warmup_fetch_pending = False
        self._consecutive_rebuild_failures = 0
        self._global_skip_count = 0
        self._fetch_error_count = 0
        self._yielded_batches = 0
        self._worker_rebuild_count = 0
        self._iterator_resources = _IteratorResourceSnapshot()
        if self.memory_guard_enabled and self._rank() == 0:
            self._log("memory_guard_probe " + self._format_memory_usage(_cgroup_memory_usage()))

    def __len__(self) -> int:
        return len(self.dataloader)

    def __getattr__(self, name: str):
        return getattr(self.dataloader, name)

    @staticmethod
    def _is_skippable_sample_error(exc: BaseException | None) -> bool:
        # The marker survives PyTorch's worker exception serialization.
        return isinstance(exc, MissingEpisodeAssetError) or (
            exc is not None and "[missing_reasoner_view]" in str(exc)
        )

    @staticmethod
    def _is_contract_error(exc: BaseException | None) -> bool:
        # Explicit markers survive DataLoader's serialized worker traceback.
        return exc is not None and "[state_norm_contract]" in str(exc)

    @staticmethod
    def _is_collate_shape_error(exc: BaseException | None) -> bool:
        if exc is None:
            return False
        text = str(exc)
        if "Caught RuntimeError in DataLoader worker process" not in text:
            return False
        if "The size of tensor a" not in text or "non-singleton dimension" not in text:
            return False
        if "collate_fn" not in text and "_stack_pop" not in text and "ShapeAwareVideoActionCollator" not in text:
            return False
        return True

    @staticmethod
    def _dist_ready() -> bool:
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

    def _status_device(self) -> torch.device:
        if self._dist_ready() and str(dist.get_backend()).lower() == "nccl":
            if self.device.type == "cuda":
                return self.device
            if torch.cuda.is_available():
                return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def _rank(self) -> int:
        if self._dist_ready():
            return int(dist.get_rank())
        return 0

    def _world_size(self) -> int:
        if self._dist_ready():
            return int(dist.get_world_size())
        return 1

    def _log(self, message: str) -> None:
        print(f"[rank_ready_dataloader] rank={self._rank()} {message}", flush=True)

    def _memory_pct_from_usage(self, usage: dict[str, float | str | None]) -> float | None:
        pct_key = "effective_pct" if self.memory_effective_guard else "pct"
        pct = usage.get(pct_key)
        if pct is None:
            pct = usage.get("pct")
        if pct is None:
            return None
        try:
            return float(pct)
        except Exception:
            return None

    def _memory_pressure_max(self) -> tuple[bool, dict[str, float | str | None], float | None]:
        usage = _cgroup_memory_usage()
        local_pct = self._memory_pct_from_usage(usage)
        if not self.memory_guard_enabled:
            return False, usage, local_pct
        if not self._dist_ready():
            if local_pct is None:
                return False, usage, None
            return local_pct >= float(self.memory_threshold_pct), usage, local_pct

        device = self._status_device()
        value = torch.tensor(
            [float(local_pct) if local_pct is not None else -1.0],
            device=device,
            dtype=torch.float32,
        )
        try:
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
        except Exception as exc:
            raise RuntimeError(
                "[rank_ready_dataloader] memory pressure exchange failed before model forward; "
                "all ranks must reach this guard together."
            ) from exc
        max_pct = float(value.item())
        if max_pct < 0.0:
            return False, usage, None
        return max_pct >= float(self.memory_threshold_pct), usage, max_pct

    def _format_memory_usage(
        self,
        usage: dict[str, float | str | None],
        *,
        rank_max_pct: float | None = None,
    ) -> str:
        current = usage.get("current_mb")
        effective = usage.get("effective_current_mb")
        limit = usage.get("limit_mb")
        pct = usage.get("pct")
        effective_pct = usage.get("effective_pct")
        source = usage.get("source")
        inactive_file = usage.get("inactive_file_mb")
        active_file = usage.get("active_file_mb")
        file_cache = usage.get("file_mb")
        anon = usage.get("anon_mb")
        shmem = usage.get("shmem_mb")
        slab = usage.get("slab_mb")
        return (
            f"memory={_format_mb(float(current) if isinstance(current, (int, float)) else None)}MB/"
            f"{_format_mb(float(limit) if isinstance(limit, (int, float)) else None)}MB "
            f"pct={'unknown' if pct is None else f'{float(pct):.2f}'} "
            f"effective={_format_mb(float(effective) if isinstance(effective, (int, float)) else None)}MB "
            f"effective_pct={'unknown' if effective_pct is None else f'{float(effective_pct):.2f}'} "
            f"rank_max_pct={'unknown' if rank_max_pct is None else f'{float(rank_max_pct):.2f}'} "
            f"threshold={self.memory_threshold_pct:.2f} "
            f"mode={'effective' if self.memory_effective_guard else 'current'} "
            f"anon_mb={_format_mb(float(anon) if isinstance(anon, (int, float)) else None)} "
            f"file_mb={_format_mb(float(file_cache) if isinstance(file_cache, (int, float)) else None)} "
            f"inactive_file_mb={_format_mb(float(inactive_file) if isinstance(inactive_file, (int, float)) else None)} "
            f"active_file_mb={_format_mb(float(active_file) if isinstance(active_file, (int, float)) else None)} "
            f"shmem_mb={_format_mb(float(shmem) if isinstance(shmem, (int, float)) else None)} "
            f"slab_mb={_format_mb(float(slab) if isinstance(slab, (int, float)) else None)} "
            f"source={source or 'unknown'}"
        )

    def _set_sampler_offset(self) -> None:
        setter = getattr(self.batch_sampler, "set_start_batch_offset", None)
        if callable(setter):
            setter(int(self._yielded_batches))

    def _advance_batch_offset(self, *, reason: str, failed_ranks: list[int] | None = None) -> None:
        old_offset = int(self._yielded_batches)
        self._yielded_batches = old_offset + 1
        self._set_sampler_offset()
        if self._global_skip_count % self.log_every == 0:
            detail = ""
            if failed_ranks is not None:
                detail = f" failed_ranks={failed_ranks}"
            self._log(
                "advance_batch_offset "
                f"reason={reason} "
                f"old={old_offset} "
                f"new={self._yielded_batches}"
                f"{detail}"
            )

    def _rebuild_iterator(self, iterator, *, reason: str):
        self._worker_rebuild_count += 1
        self._shutdown_iterator(iterator, reason=reason)
        self._set_sampler_offset()
        try:
            import gc

            gc.collect()
        except Exception:
            pass
        warmup_timeout = self.rebuild_warmup_timeout_s
        use_warmup = warmup_timeout > 0.0 and warmup_timeout != self.fetch_timeout_s
        self._set_dataloader_timeout(warmup_timeout if use_warmup else self.fetch_timeout_s)
        self._warmup_fetch_pending = use_warmup
        if self._worker_rebuild_count % self.log_every == 0:
            self._log(
                "rebuild_workers "
                f"reason={reason} "
                f"count={self._worker_rebuild_count} "
                f"resume_batch_offset={self._yielded_batches} "
                f"warmup_timeout_s={warmup_timeout if use_warmup else self.fetch_timeout_s:.1f}"
            )
        return self._new_iterator()

    @staticmethod
    def _walk_wrapped_objects(root):
        seen: set[int] = set()
        stack = [root]
        while stack:
            obj = stack.pop()
            if obj is None:
                continue
            obj_id = id(obj)
            if obj_id in seen:
                continue
            seen.add(obj_id)
            yield obj

            frame = getattr(obj, "gi_frame", None)
            if frame is not None:
                for name in ("dataloader_iter", "main_iterator", "iterator"):
                    child = frame.f_locals.get(name)
                    if child is not None and id(child) not in seen:
                        stack.append(child)
            for attr in (
                "_iterator",
                "iterator",
                "base_iterator",
                "_base_iterator",
                "_loader_iter",
                "dataloader",
                "_dataloader",
                "base_dataloader",
            ):
                try:
                    child = getattr(obj, attr, None)
                except Exception:
                    child = None
                if child is not None and id(child) not in seen:
                    stack.append(child)

    def _set_dataloader_timeout(self, timeout_s: float) -> None:
        timeout_s = max(float(timeout_s), 0.0)
        for obj in self._walk_wrapped_objects(self.dataloader):
            if not hasattr(obj, "timeout"):
                continue
            try:
                obj.timeout = timeout_s
            except Exception:
                pass

    def _new_iterator(self):
        self._iterator_resources = _IteratorResourceSnapshot()
        iterator = iter(self.dataloader)
        self._capture_iterator_resources(iterator)
        return iterator

    def _capture_iterator_resources(self, iterator) -> None:
        self._iterator_resources.capture(self._walk_wrapped_objects(iterator))

    def _expected_worker_count(self) -> int | None:
        counts = []
        for obj in self._walk_wrapped_objects(self.dataloader):
            try:
                value = getattr(obj, "num_workers", None)
            except Exception:
                value = None
            if value is None:
                continue
            try:
                counts.append(max(int(value), 0))
            except Exception:
                continue
        return max(counts) if counts else None

    def _next_with_resource_tracking(self, iterator):
        """Fetch one batch while retaining resources hidden inside generators."""
        self._capture_iterator_resources(iterator)
        expected_workers = self._expected_worker_count()
        if self._iterator_resources.has_workers() or expected_workers == 0:
            return next(iterator)

        stop_monitor = threading.Event()

        def _monitor() -> None:
            while not stop_monitor.is_set():
                self._capture_iterator_resources(iterator)
                if self._iterator_resources.has_workers():
                    return
                stop_monitor.wait(0.01)

        monitor = threading.Thread(
            target=_monitor,
            name="humaniom-dataloader-resource-monitor",
            daemon=True,
        )
        monitor.start()
        try:
            return next(iterator)
        finally:
            stop_monitor.set()
            monitor.join(timeout=1.0)
            self._capture_iterator_resources(iterator)

    def _complete_rebuild_warmup(self, iterator) -> None:
        if not self._warmup_fetch_pending:
            return
        for obj in self._walk_wrapped_objects(iterator):
            if hasattr(obj, "_timeout"):
                try:
                    obj._timeout = self.fetch_timeout_s
                except Exception:
                    pass
        self._set_dataloader_timeout(self.fetch_timeout_s)
        self._warmup_fetch_pending = False
        self._consecutive_rebuild_failures = 0
        self._log(
            "rebuild_warmup_complete "
            f"resume_batch_offset={self._yielded_batches} "
            f"fetch_timeout_s={self.fetch_timeout_s:.1f}"
        )

    def _gather_statuses(self, local_status: int) -> list[int]:
        if not self.enabled or not self._dist_ready():
            return [int(local_status)]
        device = self._status_device()
        status = torch.tensor([int(local_status)], device=device, dtype=torch.int32)
        gathered = [torch.empty_like(status) for _ in range(self._world_size())]
        try:
            dist.all_gather(gathered, status)
        except Exception as exc:
            raise RuntimeError(
                "[rank_ready_dataloader] rank-ready status exchange failed before model forward; "
                "this indicates at least one rank did not reach the data-ready guard."
            ) from exc
        return [int(item.item()) for item in gathered]

    @classmethod
    def _iterator_workers(cls, iterator) -> list:
        workers = []
        seen: set[int] = set()
        for obj in cls._walk_wrapped_objects(iterator):
            for worker in list(getattr(obj, "_workers", None) or []):
                worker_id = id(worker)
                if worker_id in seen:
                    continue
                seen.add(worker_id)
                workers.append(worker)
        return workers

    @classmethod
    def _iterator_queues(cls, iterator) -> list:
        queues = []
        seen: set[int] = set()
        for obj in cls._walk_wrapped_objects(iterator):
            candidates = []
            candidates.extend(list(getattr(obj, "_index_queues", None) or []))
            for attr in ("_worker_result_queue", "_data_queue"):
                queue = getattr(obj, attr, None)
                if queue is not None:
                    candidates.append(queue)
            for queue in candidates:
                queue_id = id(queue)
                if queue_id in seen:
                    continue
                seen.add(queue_id)
                queues.append(queue)
        return queues

    @staticmethod
    def _merge_unique_objects(*groups) -> list:
        merged = []
        seen: set[int] = set()
        for group in groups:
            for obj in group:
                obj_id = id(obj)
                if obj_id in seen:
                    continue
                seen.add(obj_id)
                merged.append(obj)
        return merged

    def _tracked_iterator_workers(self, iterator) -> list:
        return self._merge_unique_objects(
            self._iterator_workers(iterator),
            self._iterator_resources.workers(),
        )

    def _tracked_iterator_queues(self, iterator) -> list:
        return self._merge_unique_objects(
            self._iterator_queues(iterator),
            self._iterator_resources.queues(),
        )

    def _tracked_shutdown_targets(self, iterator) -> list:
        return self._merge_unique_objects(
            list(self._walk_wrapped_objects(iterator)),
            self._iterator_resources.shutdown_targets(),
        )

    @staticmethod
    def _worker_pid(worker) -> int | None:
        try:
            pid = getattr(worker, "pid", None)
            return int(pid) if pid is not None else None
        except Exception:
            return None

    @staticmethod
    def _worker_alive(worker) -> bool:
        try:
            return bool(worker.is_alive())
        except Exception:
            return False

    def _dump_worker_stacks(self, iterator, *, reason: str) -> None:
        if not self.worker_stack_dump or not hasattr(signal, "SIGUSR1"):
            return
        signaled = []
        failed = []
        for worker in self._tracked_iterator_workers(iterator):
            pid = self._worker_pid(worker)
            if pid is None or not self._worker_alive(worker):
                continue
            try:
                os.kill(pid, signal.SIGUSR1)
                signaled.append(pid)
            except Exception as exc:
                failed.append(f"{pid}:{type(exc).__name__}")
        self._log(
            "worker_stack_dump "
            f"reason={reason} signaled_pids={signaled} failed={failed}"
        )
        if signaled:
            time.sleep(0.25)

    def _shutdown_iterator(self, iterator, *, reason: str) -> None:
        """Shutdown DataLoader workers and force-reap any process that survives."""
        workers = self._tracked_iterator_workers(iterator)
        queues = self._tracked_iterator_queues(iterator)
        worker_pids = [pid for worker in workers if (pid := self._worker_pid(worker)) is not None]
        shutdown_errors = []
        shutdown_targets = self._tracked_shutdown_targets(iterator)
        retired_ids = {id(iterator), *(id(obj) for obj in shutdown_targets)}
        for obj in shutdown_targets:
            shutdown = getattr(obj, "_shutdown_workers", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception as exc:
                    shutdown_errors.append(f"shutdown:{type(exc).__name__}:{exc}")
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    shutdown_errors.append(f"close:{type(exc).__name__}:{exc}")

        forced = []
        killed = []
        if self.hard_worker_shutdown and workers:
            deadline = time.monotonic() + self.worker_shutdown_grace_s
            for worker in workers:
                remaining = max(deadline - time.monotonic(), 0.0)
                try:
                    worker.join(timeout=remaining)
                except Exception as exc:
                    shutdown_errors.append(f"join:{type(exc).__name__}:{exc}")
            for worker in workers:
                if not self._worker_alive(worker):
                    continue
                pid = self._worker_pid(worker)
                try:
                    worker.terminate()
                    forced.append(pid)
                except Exception as exc:
                    shutdown_errors.append(f"terminate:{pid}:{type(exc).__name__}:{exc}")
            for worker in workers:
                if self._worker_alive(worker):
                    try:
                        worker.join(timeout=1.0)
                    except Exception:
                        pass
            for worker in workers:
                if not self._worker_alive(worker):
                    continue
                pid = self._worker_pid(worker)
                try:
                    kill = getattr(worker, "kill", None)
                    if callable(kill):
                        kill()
                    elif pid is not None:
                        os.kill(pid, signal.SIGKILL)
                    killed.append(pid)
                except Exception as exc:
                    shutdown_errors.append(f"kill:{pid}:{type(exc).__name__}:{exc}")
            for worker in workers:
                if self._worker_alive(worker):
                    try:
                        worker.join(timeout=1.0)
                    except Exception:
                        pass

        for queue in queues:
            cancel_join = getattr(queue, "cancel_join_thread", None)
            if callable(cancel_join):
                try:
                    cancel_join()
                except Exception:
                    pass
            close = getattr(queue, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

        survivors = [
            pid
            for worker in workers
            if self._worker_alive(worker) and (pid := self._worker_pid(worker)) is not None
        ]
        # DataLoader.__iter__ reuses its cached iterator with persistent workers.
        # After shutdown its queues are closed: detach only caches pointing to
        # the retired iterator so rebuild creates workers at the saved cursor.
        cleared = 0
        for owner in self._walk_wrapped_objects(self.dataloader):
            namespace = getattr(owner, "__dict__", {})
            cached = namespace.get("_iterator")
            if cached is not None and id(cached) in retired_ids:
                owner._iterator = None
                cleared += 1
        self._log(
            "worker_shutdown "
            f"reason={reason} pids={worker_pids} forced={forced} killed={killed} "
            f"survivors={survivors} queues_closed={len(queues)} "
            f"persistent_iterator_caches_cleared={cleared} errors={shutdown_errors}"
        )

    def __iter__(self):
        self._set_sampler_offset()
        self._set_dataloader_timeout(self.fetch_timeout_s)
        iterator = self._new_iterator()
        consecutive_global_skips = 0

        while True:
            batch = None
            local_status = self._STATUS_FAIL
            last_error: Exception | None = None
            last_memory_usage: dict[str, float | str | None] | None = None
            last_memory_max_pct: float | None = None

            if self.memory_guard_enabled:
                memory_pressure, memory_usage, memory_max_pct = self._memory_pressure_max()
                if memory_pressure:
                    local_status = self._STATUS_MEMORY
                    last_memory_usage = memory_usage
                    last_memory_max_pct = memory_max_pct
                    batch = None
                    last_error = None
                else:
                    local_status = self._STATUS_FAIL
            if local_status != self._STATUS_MEMORY:
                for attempt in range(self.max_fetch_retries + 1):
                    try:
                        batch = self._next_with_resource_tracking(iterator)
                        self._complete_rebuild_warmup(iterator)
                        local_status = self._STATUS_OK
                        last_error = None
                        break
                    except StopIteration:
                        local_status = self._STATUS_END
                        last_error = None
                        break
                    except Exception as exc:  # noqa: BLE001
                        local_status = self._STATUS_FAIL
                        last_error = exc
                        self._fetch_error_count += 1
                        if self._is_contract_error(exc):
                            local_status = self._STATUS_CONTRACT
                            self._log(f"fatal_data_contract error={type(exc).__name__}: {exc}")
                            break
                        if isinstance(exc, MissingEpisodeAssetError):
                            local_status = self._STATUS_MISSING_EPISODE_ASSET
                            detail = str(exc).rsplit("[missing_episode_asset]", 1)[-1].strip()
                            self._log(f"missing_episode_asset {detail}")
                            break
                        if self._is_skippable_sample_error(exc):
                            # All ranks skip this consumed batch below; workers
                            # remain healthy and can fetch the next batch.
                            break
                        self._dump_worker_stacks(
                            iterator,
                            reason=f"fetch_error_{type(exc).__name__}",
                        )
                        if self._warmup_fetch_pending:
                            self._consecutive_rebuild_failures += 1
                            self._log(
                                "rebuild_warmup_failure "
                                f"count={self._consecutive_rebuild_failures} "
                                f"limit={self.max_consecutive_rebuild_failures} "
                                f"resume_batch_offset={self._yielded_batches} "
                                f"error={type(exc).__name__}: {exc}"
                            )
                            if (
                                self.max_consecutive_rebuild_failures > 0
                                and self._consecutive_rebuild_failures >= self.max_consecutive_rebuild_failures
                            ):
                                local_status = self._STATUS_FATAL
                        if self._fetch_error_count % self.log_every == 0:
                            self._log(
                                "fetch_error "
                                f"attempt={attempt + 1}/{self.max_fetch_retries + 1} "
                                f"error={type(exc).__name__}: {exc}"
                            )
                        if local_status != self._STATUS_FATAL and attempt < self.max_fetch_retries:
                            iterator = self._rebuild_iterator(iterator, reason="fetch_error_retry")
                            continue
                        break

            statuses = self._gather_statuses(local_status)

            contract_ranks = [rank for rank, status in enumerate(statuses) if status == self._STATUS_CONTRACT]
            if contract_ranks:
                self._shutdown_iterator(iterator, reason="fatal_data_contract")
                raise CoordinatedDataFetchError(
                    "[rank_ready_dataloader] fatal data contract failure; "
                    f"fatal_ranks={contract_ranks}; resume_batch_offset={self._yielded_batches}"
                ) from last_error

            if any(status == self._STATUS_END for status in statuses):
                if self._rank() == 0:
                    ended = [rank for rank, status in enumerate(statuses) if status == self._STATUS_END]
                    self._log(f"end_of_dataloader ranks={ended}")
                return

            fatal_ranks = [rank for rank, status in enumerate(statuses) if status == self._STATUS_FATAL]
            if fatal_ranks:
                self._shutdown_iterator(iterator, reason="rebuild_warmup_failure_limit")
                raise CoordinatedDataFetchError(
                    "[rank_ready_dataloader] consecutive DataLoader rebuild warmup failures exceeded "
                    f"limit={self.max_consecutive_rebuild_failures}; fatal_ranks={fatal_ranks}; "
                    f"resume_batch_offset={self._yielded_batches}"
                )

            memory_ranks = [rank for rank, status in enumerate(statuses) if status == self._STATUS_MEMORY]
            if memory_ranks:
                detail = ""
                if last_memory_usage is not None:
                    detail = " " + self._format_memory_usage(
                        last_memory_usage,
                        rank_max_pct=last_memory_max_pct,
                    )
                self._log(
                    "memory_pressure_before_forward "
                    f"memory_ranks={memory_ranks} "
                    f"resume_batch_offset={self._yielded_batches}"
                    f"{detail}"
                )
                iterator = self._rebuild_iterator(iterator, reason="memory_pressure")
                consecutive_global_skips = 0
                batch = None
                continue

            failed_ranks = [rank for rank, status in enumerate(statuses) if status != self._STATUS_OK]
            if not failed_ranks:
                if self.memory_guard_enabled:
                    memory_pressure, memory_usage, memory_max_pct = self._memory_pressure_max()
                    if memory_pressure:
                        self._log(
                            "memory_pressure_before_forward "
                            "memory_scope=rank_max "
                            f"resume_batch_offset={self._yielded_batches} "
                            + self._format_memory_usage(memory_usage, rank_max_pct=memory_max_pct)
                        )
                        iterator = self._rebuild_iterator(iterator, reason="memory_pressure")
                        consecutive_global_skips = 0
                        batch = None
                        continue
                consecutive_global_skips = 0
                self._yielded_batches += 1
                yield batch
                continue

            consecutive_global_skips += 1
            # A declared per-episode omission can consume the configured skip budget.
            # Other fetch errors retain the existing stop-at-threshold behavior.
            missing_episode_only = all(status in (self._STATUS_OK, self._STATUS_MISSING_EPISODE_ASSET)
                                       for status in statuses)
            failure_limit = self.max_global_skips + int(missing_episode_only)
            if consecutive_global_skips >= failure_limit:
                detail = ""
                if last_error is not None:
                    detail = f" local_error={type(last_error).__name__}: {last_error}"
                self._log(
                    "fatal_fetch_before_forward "
                    f"consecutive_failures={consecutive_global_skips} "
                    f"failed_ranks={failed_ranks} "
                    f"resume_batch_offset={self._yielded_batches} "
                    f"cursor_advanced=False{detail}"
                )
                raise CoordinatedDataFetchError(
                    "[rank_ready_dataloader] global data fetch failed before forward; "
                    "aborting without advancing cursor: "
                    f"consecutive_failures={consecutive_global_skips} limit={failure_limit}; "
                    f"failed_ranks={failed_ranks}; resume_batch_offset={self._yielded_batches}"
                )
            self._global_skip_count += 1
            if self._global_skip_count % self.log_every == 0:
                detail = ""
                if last_error is not None:
                    detail = f" local_error={type(last_error).__name__}: {last_error}"
                self._log(
                    "global_skip_before_forward "
                    f"skip_count={self._global_skip_count} "
                    f"consecutive={consecutive_global_skips} "
                    f"failed_ranks={failed_ranks}{detail}"
                )
            self._advance_batch_offset(reason="global_skip_before_forward", failed_ranks=failed_ranks)
            if local_status != self._STATUS_OK:
                if (self._is_skippable_sample_error(last_error)
                    and hasattr(iterator, "gi_frame") and iterator.gi_frame is None):
                    # Accelerate/prefetch generators close when fetch raises.
                    # Recreate at the advanced cursor, without treating the
                    # missing frame as a worker warmup failure.
                    iterator = self._rebuild_iterator(iterator, reason="closed_sample_error_iterator")
                elif (
                    self._is_skippable_sample_error(last_error)
                    or (self.retain_workers_on_collate_shape_error
                        and self._is_collate_shape_error(last_error))
                ):
                    self._log(
                        "retain_workers_after_sample_error "
                        f"resume_batch_offset={self._yielded_batches} "
                        f"failed_ranks={failed_ranks}"
                    )
                else:
                    iterator = self._rebuild_iterator(iterator, reason="global_skip_before_forward")
            elif self._global_skip_count % self.log_every == 0:
                self._log(
                    "retain_workers_after_global_skip "
                    f"resume_batch_offset={self._yielded_batches} "
                    f"failed_ranks={failed_ranks}"
                )
            batch = None
