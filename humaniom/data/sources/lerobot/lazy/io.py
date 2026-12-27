"""Path and video decode helpers for lazy LeRobot."""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from humaniom.utils.env import get_project_env
from humaniom.data.vision.errors import VideoDecodeSampleError
from humaniom.data.sources.lerobot.plugins.decode_pressure import (
    is_decode_timeout_exception,
    is_decord_pressure_exception,
    is_decord_pressure_summary,
)

from .decode_worker import read_decord_batch
from .runtime import _profile_enabled_from_env, _video_batch_to_tensor
from .decode_process import (
    LazyDecodeSubprocessClient,
    get_shared_decode_process_client,
)


class _DecodedFrameLRU:
    """Process-local bounded cache of decoded pre-augmentation uint8 frames."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self._bytes = 0
        self._max_bytes = 0

    def configure(self, max_bytes: int) -> None:
        max_bytes = max(0, int(max_bytes))
        with self._lock:
            if max_bytes == self._max_bytes:
                return
            self._max_bytes = max_bytes
            self._evict_locked()

    def _evict_locked(self) -> None:
        while self._entries and (
            self._max_bytes <= 0 or self._bytes > self._max_bytes
        ):
            _, frame = self._entries.popitem(last=False)
            self._bytes -= int(frame.numel() * frame.element_size())

    def get(self, key: tuple) -> torch.Tensor | None:
        with self._lock:
            frame = self._entries.get(key)
            if frame is None:
                return None
            self._entries.move_to_end(key)
            return frame

    def put(self, key: tuple, frame: torch.Tensor) -> None:
        if self._max_bytes <= 0:
            return
        cached = frame.detach().to(device="cpu").contiguous().clone()
        frame_bytes = int(cached.numel() * cached.element_size())
        if frame_bytes > self._max_bytes:
            return
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes -= int(previous.numel() * previous.element_size())
            self._entries[key] = cached
            self._bytes += frame_bytes
            self._evict_locked()


_DECODED_FRAME_CACHE = _DecodedFrameLRU()


class LazyLeRobotIOMixin:
    """Path and video decode helpers for ``LazyLeRobotDataset``."""

    def _video_path(self, ep_idx: int, video_key: str) -> Path:
        if self.source_store is not None:
            return self.source_store.video_request(ep_idx, video_key, [0.])[0]
        return self.root / self._video_path_tpl.format(
            episode_chunk=ep_idx // self._chunks_size,
            video_key=video_key,
            episode_index=ep_idx,
        )

    def _parquet_path(self, ep_idx: int) -> Path:
        if self.source_store is not None:
            self.source_store.check_episode(ep_idx)
            return self.source_store.data_path(ep_idx)
        return self.root / self._data_path_tpl.format(
            episode_chunk=ep_idx // self._chunks_size,
            episode_index=ep_idx,
        )

    # Timeout (seconds) for a single view decode. If exceeded, raise so that
    # the __getitem__ retry logic can fall back to a different sample.
    _DECODE_TIMEOUT: float = float(get_project_env("LAZY_DECODE_TIMEOUT", "10.0") or 10.0)

    def _decode_backend_is_process(self) -> bool:
        return str(getattr(self, "_decode_backend", "thread")) == "process"

    def _get_decode_process_client(self) -> LazyDecodeSubprocessClient:
        client = get_shared_decode_process_client(
            Path(__file__).with_name("decode_worker.py"),
            ipc_timeout_s=float(
                getattr(self, "_decode_ipc_timeout_s", 10.0) or 10.0
            ),
        )
        self._decode_process_client = client
        return client

    def _decode_view_frames_process(
        self,
        video_path: str,
        frame_indices: list[int],
    ) -> torch.Tensor:
        threads_raw = get_project_env("LAZY_DECORD_THREADS", "1")
        if self._video_backend == "video_reader":
            threads_raw = get_project_env(
                "LAZY_VIDEO_READER_THREADS",
                threads_raw,
            )
        threads_text = str(threads_raw or "1").strip().lower()
        threads = (
            1
            if threads_text in {"", "auto", "none", "null"}
            else int(threads_text)
        )
        request: dict[str, Any] = {
            "cmd": "decode",
            "backend": self._video_backend,
            "video_path": str(video_path),
            "frame_indices": [int(value) for value in frame_indices],
            "height": self._decord_height,
            "width": self._decord_width,
            "num_threads": threads,
        }
        if self._video_backend == "torchcodec":
            request["expected_fps"] = self._media_fps(video_path)
            request.update(self._media_pts_options(video_path))
        if self._video_backend == "video_reader":
            request.update(
                log_level=get_project_env("LAZY_VIDEO_READER_LOG_LEVEL", "panic"),
                resize_algo=get_project_env(
                    "LAZY_VIDEO_READER_RESIZE_ALGO",
                    "fast_bilinear",
                ),
                with_fallback=self._video_reader_with_fallback,
                oob_mode=get_project_env("LAZY_VIDEO_READER_OOB_MODE", ""),
            )
        client = self._get_decode_process_client()
        try:
            response = client.decode(request, timeout_s=float(self._DECODE_TIMEOUT))
        except Exception as exc:
            self._cooldown_after_decode_failure(video_path=video_path, exc=exc)
            raise

        if str(response.get("status", "err")) != "ok":
            exc_type = str(response.get("exc_type", "RuntimeError"))
            message = str(response.get("message", "decode subprocess failed"))
            traceback_text = str(response.get("traceback", "") or "")
            exc = RuntimeError(f"{exc_type}: {message}\n{traceback_text}".rstrip())
            if is_decord_pressure_summary(
                f"{exc_type}: {message}\n{traceback_text}"
            ):
                raise exc
            client.restart(reason=f"decode_error_{exc_type}")
            self._cooldown_after_decode_failure(video_path=video_path, exc=exc)
            raise exc

        timings = dict(response.get("timings", {}) or {})
        self._dec_tick(
            "semaphore_wait",
            float(timings.get("semaphore_wait", 0.0) or 0.0),
        )
        self._dec_tick("vr_open", float(timings.get("open", 0.0) or 0.0))
        self._dec_tick("get_batch", float(timings.get("batch", 0.0) or 0.0))
        self._dec_tick("to_tensor", float(timings.get("tensor", 0.0) or 0.0))
        self._dec_tick("thread_overhead", 0.0)
        self._dec_step()
        self._note_decode_success()
        return client.response_tensor(response)

    def _make_video_reader(self, video_path: str):
        """Create a fresh video reader (no caching, no fd accumulation)."""
        if self._video_backend == "video_reader":
            try:
                from video_reader import PyVideoReader
            except Exception as exc:
                raise RuntimeError(
                    "HUMANIOM_LAZY_VIDEO_BACKEND=video_reader requires the video-reader-rs-next "
                    "Python package (`from video_reader import PyVideoReader`)."
                ) from exc

            vr_kwargs: dict[str, Any] = {
                "log_level": get_project_env("LAZY_VIDEO_READER_LOG_LEVEL", "panic"),
            }
            resize_algo = str(
                get_project_env("LAZY_VIDEO_READER_RESIZE_ALGO", "fast_bilinear") or ""
            ).strip()
            if resize_algo:
                vr_kwargs["resize_algo"] = resize_algo
            threads_raw = str(
                get_project_env(
                    "LAZY_VIDEO_READER_THREADS",
                    get_project_env("LAZY_DECORD_THREADS", "1"),
                )
                or "1"
            ).strip()
            if threads_raw and threads_raw.lower() not in {"auto", "none", "null"}:
                vr_kwargs["threads"] = int(threads_raw)
            if self._decord_height is not None and self._decord_width is not None:
                vr_kwargs["target_width"] = self._decord_width
                vr_kwargs["target_height"] = self._decord_height
            oob_mode = str(get_project_env("LAZY_VIDEO_READER_OOB_MODE", "") or "").strip()
            if oob_mode:
                vr_kwargs["oob_mode"] = oob_mode
            return PyVideoReader(video_path, **vr_kwargs)

        import decord

        vr_kwargs = {"num_threads": int(get_project_env("LAZY_DECORD_THREADS", "1") or 1)}
        if self._decord_height is not None and self._decord_width is not None:
            vr_kwargs["height"] = self._decord_height
            vr_kwargs["width"] = self._decord_width
        device = str(get_project_env("LAZY_DECORD_DEVICE", "cpu") or "cpu").lower()
        if device == "cuda":
            vr_kwargs["ctx"] = decord.gpu(int(os.environ.get("LOCAL_RANK", "0")))
        elif device != "cpu":
            raise ValueError("LAZY_DECORD_DEVICE must be cpu or cuda")
        reader = decord.VideoReader(video_path, **vr_kwargs)
        if device == "cuda":
            reader._humaniom_cpu_reader_factory = lambda: decord.VideoReader(
                video_path, **dict(vr_kwargs, ctx=decord.cpu(0))
            )
        return reader

    def _reader_get_batch(self, reader: Any, indices: list[int]):
        if self._video_backend == "video_reader":
            return reader.get_batch(indices, with_fallback=self._video_reader_with_fallback)
        return read_decord_batch(
            reader, indices,
            cuda=str(get_project_env("LAZY_DECORD_DEVICE", "cpu") or "cpu").lower() == "cuda",
        )

    # -- fine-grained decode profiler --
    _dec_prof_interval: int = 200
    _dec_prof_count: int = 0
    _dec_prof_accum: dict[str, float] = {}

    @classmethod
    def _dec_tick(cls, key: str, dt: float) -> None:
        if not _profile_enabled_from_env():
            return
        cls._dec_prof_accum[key] = cls._dec_prof_accum.get(key, 0.0) + dt

    @classmethod
    def _dec_step(cls) -> None:
        if not _profile_enabled_from_env():
            return
        cls._dec_prof_count += 1
        if cls._dec_prof_count % cls._dec_prof_interval == 0:
            n = cls._dec_prof_interval
            worker_info = torch.utils.data.get_worker_info()
            wid = str(worker_info.id) if worker_info else "main"
            parts = []
            for k in ("vr_open", "get_batch", "to_tensor", "thread_overhead"):
                v = cls._dec_prof_accum.get(k, 0.0)
                parts.append(f"{k}={v / n * 1000:.1f}ms")
            print(f"[w{wid}][DecodeProf] n={cls._dec_prof_count} {' | '.join(parts)}", flush=True)
            cls._dec_prof_accum = {}

    def _note_decode_success(self) -> None:
        self._decode_failure_streak = 0

    def _cooldown_after_decode_failure(self, *, video_path: str, exc: Exception) -> None:
        self._decode_failure_streak += 1

        cleared_parquet_cache = False
        if self._decode_clear_parquet_cache_on_fail and self._all_arrays:
            self._all_arrays.clear()
            cleared_parquet_cache = True

        if self._decode_gc_on_fail:
            import gc

            gc.collect()

        trimmed = False
        if self._decode_malloc_trim_on_fail:
            try:
                import ctypes

                libc = ctypes.CDLL("libc.so.6")
                trimmed = bool(int(libc.malloc_trim(0)))
            except Exception:
                trimmed = False

        sleep_s = 0.0
        if self._decode_fail_sleep_s > 0:
            if self._decode_fail_backoff:
                sleep_s = self._decode_fail_sleep_s * (2 ** max(self._decode_failure_streak - 1, 0))
            else:
                sleep_s = self._decode_fail_sleep_s
            if self._decode_fail_sleep_max_s > 0:
                sleep_s = min(sleep_s, self._decode_fail_sleep_max_s)
            if sleep_s > 0:
                time.sleep(sleep_s)

        if sleep_s > 0 or cleared_parquet_cache or self._decode_gc_on_fail or self._decode_malloc_trim_on_fail:
            rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or "?"
            worker_info = torch.utils.data.get_worker_info()
            wid = str(worker_info.id) if worker_info else "main"
            print(
                "[lazy_lerobot][decode_cooldown] "
                f"rank={rank} worker={wid} repo_id={self.repo_id} "
                f"streak={self._decode_failure_streak} sleep_s={sleep_s:.3f} "
                f"gc={self._decode_gc_on_fail} malloc_trim={trimmed} "
                f"cleared_parquet_cache={cleared_parquet_cache} "
                f"video_path={video_path} error={type(exc).__name__}",
                flush=True,
            )

    def _media_fps(self, video_path: str) -> float:
        store = getattr(self, 'source_store', None)
        return self._fps if store is None else store.media_fps(video_path)

    def _media_pts_options(self, video_path: str) -> dict:
        provider = getattr(getattr(self, "source_store", None), "media_pts_origin", None)
        policy = provider(video_path) if callable(provider) else "zero"
        options = {} if policy == "zero" else {"pts_origin": policy}
        config = getattr(self, "config", None)
        if getattr(config, "plugin", None) or getattr(config, "tag", None):
            from humaniom.data.sources.lerobot.loaders.registry import select_loader_rule

            if select_loader_rule(config).allow_media_pts_rounding:
                options["allow_pts_rounding"] = True
        return options

    def _decode_view_frames(self, video_path: str, frame_indices: list[int]) -> torch.Tensor:
        """Decode multiple frames from one video. Returns (T, C, H, W) uint8.

        Runs in a daemon background thread with timeout to prevent IO stalls
        from blocking the entire DataLoader worker (and thus stalling DDP
        allreduce).
        """
        if get_project_env("VIDEO_READER_FRAME_CACHE"):
            from humaniom.data.vision.video_reader_frame_cache import cached_video_reader_frames
            cached = cached_video_reader_frames(self, video_path, frame_indices)
            if cached is not None:
                return cached
        if self._decode_backend_is_process():
            return self._decode_view_frames_process(video_path, frame_indices)

        import queue
        import threading

        _outer_start = time.monotonic()

        def _do_decode() -> tuple[torch.Tensor, float, float, float]:
            _t0 = time.monotonic()
            if self._video_backend == "torchcodec":
                from humaniom.data.vision.video_frames import read_torchcodec_frames

                size = (self._decord_height, self._decord_width) if self._decord_height else None
                frames = read_torchcodec_frames(video_path, frame_indices, output_size=size,
                                               expected_fps=self._media_fps(video_path), **self._media_pts_options(video_path))
                return frames, 0., time.monotonic() - _t0, 0.
            vr = self._make_video_reader(video_path)
            _t_open = time.monotonic() - _t0

            _t0 = time.monotonic()
            max_fi = len(vr) - 1
            clamped = [min(fi, max_fi) for fi in frame_indices]
            batch = self._reader_get_batch(vr, clamped)
            _t_batch = time.monotonic() - _t0

            _t0 = time.monotonic()
            frames = _video_batch_to_tensor(batch)
            result = frames.permute(0, 3, 1, 2).contiguous()
            _t_tensor = time.monotonic() - _t0

            return result, _t_open, _t_batch, _t_tensor

        result_queue: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)

        def _worker() -> None:
            try:
                result_queue.put(("ok", _do_decode()), block=False)
            except BaseException as exc:  # noqa: BLE001
                try:
                    result_queue.put(("err", exc), block=False)
                except Exception:
                    pass

        thread = threading.Thread(target=_worker, name="lazy_lerobot_decode", daemon=True)
        thread.start()
        try:
            kind, payload = result_queue.get(timeout=self._DECODE_TIMEOUT)
        except queue.Empty:
            timeout_exc = TimeoutError(
                f"Video decode timed out ({self._DECODE_TIMEOUT}s): {video_path} "
                f"frames={frame_indices[:3]}..."
            )
            self._cooldown_after_decode_failure(video_path=video_path, exc=timeout_exc)
            raise timeout_exc
        if kind == "err":
            exc = payload if isinstance(payload, BaseException) else RuntimeError(str(payload))
            self._cooldown_after_decode_failure(video_path=video_path, exc=exc)
            raise exc
        result, _t_open, _t_batch, _t_tensor = payload  # type: ignore[misc]

        _thread_overhead = (time.monotonic() - _outer_start) - _t_open - _t_batch - _t_tensor
        self._dec_tick("vr_open", _t_open)
        self._dec_tick("get_batch", _t_batch)
        self._dec_tick("to_tensor", _t_tensor)
        self._dec_tick("thread_overhead", _thread_overhead)
        self._dec_step()
        self._note_decode_success()
        return result

    def _decoded_frame_cache_max_bytes(self) -> int:
        value = float(get_project_env("LAZY_VIDEO_FRAME_CACHE_MAX_MB", "0") or 0.0)
        return max(0, int(value * 1024 * 1024))

    def _decode_view_frames_cached(
        self,
        video_path: str,
        frame_indices: list[int],
    ) -> torch.Tensor:
        """Decode each unique frame once and reuse bounded raw-frame entries."""

        if not frame_indices:
            raise ValueError(f"Video decode requires at least one frame: {video_path}")
        unique_indices = list(dict.fromkeys(int(index) for index in frame_indices))
        max_cache_bytes = self._decoded_frame_cache_max_bytes()
        _DECODED_FRAME_CACHE.configure(max_cache_bytes)
        if max_cache_bytes <= 0 and len(unique_indices) == len(frame_indices):
            return self._decode_view_frames(video_path, frame_indices)

        cache_prefix = (
            str(video_path),
            int(getattr(self, "_decord_height", None) or -1),
            int(getattr(self, "_decord_width", None) or -1),
            str(getattr(self, "_video_backend", "decord")),
            self._media_fps(video_path),
        )
        frames_by_index: dict[int, torch.Tensor] = {}
        missing_indices: list[int] = []
        for frame_index in unique_indices:
            cached = (
                _DECODED_FRAME_CACHE.get((*cache_prefix, int(frame_index)))
                if max_cache_bytes > 0
                else None
            )
            if cached is None:
                missing_indices.append(int(frame_index))
            else:
                frames_by_index[int(frame_index)] = cached

        if missing_indices:
            decoded = self._decode_view_frames(video_path, missing_indices)
            if int(decoded.shape[0]) != len(missing_indices):
                raise RuntimeError(
                    "Decoded frame count mismatch: "
                    f"path={video_path} requested={len(missing_indices)} got={int(decoded.shape[0])}"
                )
            for row_idx, frame_index in enumerate(missing_indices):
                frame = decoded[row_idx]
                frames_by_index[int(frame_index)] = frame
                if max_cache_bytes > 0:
                    _DECODED_FRAME_CACHE.put(
                        (*cache_prefix, int(frame_index)),
                        frame,
                    )

        return torch.stack(
            [frames_by_index[int(frame_index)] for frame_index in frame_indices],
            dim=0,
        )

    def _report_bad_video_sample(
        self,
        *,
        ep_idx: int,
        cam_key: str,
        video_path: str,
        frame_indices: list[int],
        exc: Exception,
    ) -> None:
        task = self._ep_to_task.get(int(ep_idx), None)
        source_yaml = getattr(self, "_source_yaml", None)
        print(
            "[lazy_lerobot][bad_video] "
            f"repo_id={self.repo_id} "
            f"source_yaml={source_yaml} "
            f"episode_index={int(ep_idx)} "
            f"task={task!r} "
            f"cam_key={cam_key} "
            f"video_path={video_path} "
            f"num_indices={len(frame_indices)} "
            f"indices_head={frame_indices[:8]} "
            f"error={type(exc).__name__}: {exc}",
            flush=True,
        )

    def _decode_frame(self, ep_idx: int, cam_key: str, frame_idx: int) -> torch.Tensor:
        """Decode one frame, keeping media failures separate from data contracts."""
        if int(ep_idx) in self._bad_episode_ids:
            raise VideoDecodeSampleError(f"blacklisted bad episode: repo_id={self.repo_id} episode_index={int(ep_idx)}")
        if self.source_store is not None:
            path, frames = self.source_store.video_request(ep_idx, cam_key, [frame_idx / self._fps])
            video_path, indices = str(path), frames.tolist()
        else:
            video_path, indices = str(self._video_path(ep_idx, cam_key)), [frame_idx]
        if video_path in self._bad_video_paths:
            raise VideoDecodeSampleError(f"blacklisted bad video path: {video_path}")
        native_reader = False
        try:
            if self.source_store is not None or self._video_backend == "torchcodec":
                return self._decode_view_frames_cached(video_path, indices)[0]
            if self._decode_backend_is_process():
                return self._decode_view_frames_process(video_path, indices)[0]
            native_reader = True
            vr = self._make_video_reader(video_path)
            fi = min(frame_idx, len(vr) - 1)
            batch = self._reader_get_batch(vr, [fi])
            frame = _video_batch_to_tensor(batch)[0]
            self._note_decode_success()
            return frame.permute(2, 0, 1)
        except Exception as exc:
            if native_reader:
                self._cooldown_after_decode_failure(video_path=video_path, exc=exc)
            if not is_decord_pressure_exception(exc) and not is_decode_timeout_exception(exc):
                self._bad_video_paths.add(video_path)
                self._bad_episode_ids.add(int(ep_idx))
            self._report_bad_video_sample(ep_idx=int(ep_idx), cam_key=cam_key,
                video_path=video_path, frame_indices=indices, exc=exc)
            raise VideoDecodeSampleError(
                f"single-frame decode failed: repo_id={self.repo_id} episode_index={int(ep_idx)} "
                f"cam_key={cam_key} video_path={video_path}"
            ) from exc

    # -- per-camera decode profiler --
    _qv_prof_interval: int = 50
    _qv_prof_count: int = 0
    _qv_prof_accum: dict[str, float] = {}

    @classmethod
    def _qv_tick(cls, key: str, dt: float) -> None:
        if not _profile_enabled_from_env():
            return
        cls._qv_prof_accum[key] = cls._qv_prof_accum.get(key, 0.0) + dt

    @classmethod
    def _qv_step(cls) -> None:
        if not _profile_enabled_from_env():
            return
        cls._qv_prof_count += 1
        if cls._qv_prof_count % cls._qv_prof_interval == 0:
            n = cls._qv_prof_interval
            worker_info = torch.utils.data.get_worker_info()
            wid = str(worker_info.id) if worker_info else "main"
            parts = []
            for k in sorted(cls._qv_prof_accum):
                v = cls._qv_prof_accum[k]
                parts.append(f"{k}={v / n * 1000:.1f}ms")
            print(f"[w{wid}][QueryVideoProf] n={cls._qv_prof_count} {' | '.join(parts)}", flush=True)
            cls._qv_prof_accum = {}

    def _video_query_request(
        self, ep_idx: int, cam_key: str, timestamps: list[float],
    ) -> tuple[str, list[int]]:
        """Map observation queries to a path and native media ordinals."""
        ep_len = self._ep_to_length[ep_idx]
        if self.source_store is not None:
            path, frames = self.source_store.video_request(ep_idx, cam_key, np.clip(timestamps, 0, (ep_len - 1) / self._fps))
            return str(path), frames.tolist()
        compact = [min(max(round(ts * self._fps), 0), ep_len - 1) for ts in timestamps]
        frames = [self._compact_to_raw_frame_index(ep_idx, index) for index in compact]
        return str(self._video_path(ep_idx, cam_key)), frames

    def _query_videos(
        self,
        query_timestamps: dict[str, list[float]],
        ep_idx: int,
    ) -> dict[str, torch.Tensor]:
        """Decode video frames for given timestamps (WanVideoClipMixin interface).

        Each view decode has a timeout
        (``HUMANIOM_LAZY_DECODE_TIMEOUT``, default 10s).
        If any view times out, an exception propagates to __getitem__ retry
        logic which falls back to a different sample — preventing one slow
        video from stalling the entire DDP training step.

        Returns {cam_key: Tensor[T, C, H, W]} in decoded tensor format.
        """
        if int(ep_idx) in self._bad_episode_ids:
            raise VideoDecodeSampleError(f"blacklisted bad episode: repo_id={self.repo_id} episode_index={int(ep_idx)}")
        result: dict[str, torch.Tensor] = {}
        total_dt = 0.0
        for cam_key, ts_list in query_timestamps.items():
            video_path, frame_indices = self._video_query_request(ep_idx, cam_key, ts_list)
            if video_path in self._bad_video_paths:
                raise VideoDecodeSampleError(
                    f"blacklisted bad video path: repo_id={self.repo_id} episode_index={int(ep_idx)} "
                    f"cam_key={cam_key} video_path={video_path}"
                )
            _t0 = time.monotonic()
            try:
                result[cam_key] = self._decode_view_frames_cached(video_path, frame_indices)
            except Exception as exc:
                if getattr(exc, "fatal_data_integrity", False):
                    raise
                if is_decord_pressure_exception(exc):
                    raise VideoDecodeSampleError(
                        f"decord pressure sample swap for repo_id={self.repo_id} "
                        f"episode_index={int(ep_idx)} cam_key={cam_key} "
                        f"video_path={video_path}"
                    ) from exc
                if is_decode_timeout_exception(exc):
                    raise VideoDecodeSampleError(
                        f"transient lazy decode failure for repo_id={self.repo_id} "
                        f"episode_index={int(ep_idx)} cam_key={cam_key} "
                        f"video_path={video_path}"
                    ) from exc
                self._bad_episode_ids.add(int(ep_idx))
                self._bad_video_paths.add(video_path)
                self._report_bad_video_sample(
                    ep_idx=int(ep_idx),
                    cam_key=str(cam_key),
                    video_path=video_path,
                    frame_indices=list(frame_indices),
                    exc=exc,
                )
                raise VideoDecodeSampleError(
                    f"lazy decode failed for repo_id={self.repo_id} episode_index={int(ep_idx)} "
                    f"cam_key={cam_key} video_path={video_path}"
                ) from exc
            cam_dt = time.monotonic() - _t0
            self._qv_tick(f"cam:{cam_key[-20:]}", cam_dt)
            total_dt += cam_dt
        self._qv_tick("total", total_dt)
        self._qv_step()
        return result
