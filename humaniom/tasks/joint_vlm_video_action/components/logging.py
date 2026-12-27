"""Profiling, OOM diagnostics, TensorBoard, and video-training scalar logging."""

from __future__ import annotations

import json
import os

import torch
from torch.utils.data import Subset


class TrainerLoggingMixin:
    def _profile_enabled(self) -> bool:
        return int(getattr(self.args, "profile_steps", 0) or 0) > 0

    def _train_cfg_dropout_prob(self) -> float:
        return float(getattr(self.args, "train_cfg_text_dropout_prob", 0.0) or 0.0)

    def _profile_should_log(self, step_idx: int) -> bool:
        interval = int(getattr(self.args, "profile_steps", 0) or 0)
        if interval <= 0:
            return False
        return step_idx % interval == 0

    def _profile_sync_cuda(self, device: torch.device | None = None) -> None:
        if not bool(getattr(self.args, "profile_sync_cuda", False)):
            return
        if device is not None and device.type != "cuda":
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _profile_note(self, key: str, value: float) -> None:
        self._profile_step_stats[key] = float(value)

    def _format_profile(self, step_idx: int, step_time: float) -> str:
        data_time = self._profile_step_stats.get("dataloader_time")
        vae_time = self._profile_step_stats.get("vae_time")
        forward_time = self._profile_step_stats.get("forward_time")
        parts = [f"[profile][step {step_idx}] total={step_time * 1000:.1f}ms"]
        if data_time is not None:
            parts.append(f"data={data_time * 1000:.1f}ms")
        if vae_time is not None:
            parts.append(f"vae={vae_time * 1000:.1f}ms")
        if forward_time is not None:
            parts.append(f"forward={forward_time * 1000:.1f}ms")
        for key, label in (
            ("reasoner_bridge_time", "reasoner_bridge"),
            ("ltx_forward_time", "ltx_forward"),
        ):
            value = self._profile_step_stats.get(key)
            if value is not None:
                parts.append(f"{label}={value * 1000:.1f}ms")
        allocated_peak = self._profile_step_stats.get(
            "cuda_allocated_peak_bytes"
        )
        reserved_peak = self._profile_step_stats.get(
            "cuda_reserved_peak_bytes"
        )
        if allocated_peak is not None:
            parts.append(f"cuda_alloc_peak={allocated_peak / 2**30:.2f}GiB")
        if reserved_peak is not None:
            parts.append(f"cuda_res_peak={reserved_peak / 2**30:.2f}GiB")
        for key, label in (
            ("build_batch_time", "chunk_batch"),
            ("fetch_examples_time", "fetch"),
            ("collator_time", "collate"),
            ("prefetch_wait_time", "prefetch_wait"),
            ("prepare_inputs_time", "h2d"),
            ("retrieve_time", "memory"),
            ("append_history_time", "bank_append"),
        ):
            value = self._profile_step_stats.get(key)
            if value is not None:
                parts.append(f"{label}={value * 1000:.1f}ms")
        return " ".join(parts)

    def _stash_logs(self, **logs: float) -> None:
        for key, value in logs.items():
            key = str(key)
            self._log_sums[key] = self._log_sums.get(key, 0.0) + float(value)
            self._log_counts[key] = self._log_counts.get(key, 0) + 1

    @staticmethod
    def _is_oom_error(exc: BaseException) -> bool:
        text = str(exc).lower()
        return "out of memory" in text or "cuda error: out of memory" in text or "cuda out of memory" in text

    @staticmethod
    def _dedupe_text_list(values, *, limit: int = 8) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for value in list(values or []):
            if value is None:
                continue
            text = str(value)
            if not text or text in seen:
                continue
            seen.add(text)
            out.append(text)
            if len(out) >= int(limit):
                break
        return out

    def _summarize_batch_for_oom(self, inputs) -> dict[str, object]:
        summary: dict[str, object] = {
            "rank": int(os.environ.get("RANK", "0") or 0),
            "local_rank": int(os.environ.get("LOCAL_RANK", "-1") or -1),
        }
        if not isinstance(inputs, dict):
            summary["batch_type"] = type(inputs).__name__
            return summary

        video = inputs.get("video")
        text_emb = inputs.get("text_emb")
        view_indices = inputs.get("view_indices")
        if isinstance(video, torch.Tensor):
            summary["video_shape"] = tuple(int(v) for v in video.shape)
            summary["video_dtype"] = str(video.dtype)
            summary["video_device"] = str(video.device)
        if isinstance(text_emb, torch.Tensor):
            summary["text_emb_shape"] = tuple(int(v) for v in text_emb.shape)
            summary["text_emb_dtype"] = str(text_emb.dtype)
        if isinstance(view_indices, torch.Tensor):
            summary["view_indices_shape"] = tuple(int(v) for v in view_indices.shape)

        for key in ("source_yaml", "repo_id", "robot_name", "task"):
            values = inputs.get(key)
            if isinstance(values, (list, tuple)):
                summary[key] = self._dedupe_text_list(values)
            elif values is not None:
                summary[key] = [str(values)]
        return summary

    def _log_oom_batch_context(self, exc: BaseException, inputs) -> None:
        try:
            summary = self._summarize_batch_for_oom(inputs)
            print(
                "[oom][joint_vlm_video_action] "
                + json.dumps(summary, ensure_ascii=False, sort_keys=True, default=str),
                flush=True,
            )
        except Exception as log_exc:
            print(
                f"[oom][joint_vlm_video_action] failed to summarize batch: {type(log_exc).__name__}: {log_exc}; "
                f"original={type(exc).__name__}: {exc}",
                flush=True,
            )

    def _tensorboard_enabled(self) -> bool:
        report_to = getattr(self.args, "report_to", None)
        if report_to is None:
            return False
        if isinstance(report_to, str):
            items = [report_to]
        else:
            items = list(report_to)
        return any(str(item).strip().lower() == "tensorboard" for item in items)

    def _get_tensorboard_writer(self):
        if not self.is_world_process_zero():
            return None
        if not self._tensorboard_enabled():
            return None
        if self._tb_writer is not None:
            return self._tb_writer
        try:
            from torch.utils.tensorboard import SummaryWriter
        except Exception:
            return None
        log_dir = str(getattr(self.args, "logging_dir", None) or getattr(self.args, "output_dir", "runs"))
        self._tb_writer = SummaryWriter(log_dir=log_dir)
        return self._tb_writer

    def _log_video_tensorboard(self, tag: str, frames: torch.Tensor, fps: int, step: int) -> None:
        if not bool(getattr(self.args, "eval_log_videos_to_tensorboard", True)):
            return
        writer = self._get_tensorboard_writer()
        if writer is None:
            return
        video = frames.detach().clamp(0.0, 1.0).mul(255).to(torch.uint8).permute(0, 3, 1, 2).unsqueeze(0).cpu()
        writer.add_video(tag, video, global_step=int(step), fps=int(fps))
        writer.flush()

    def _sample_eval_subset(self, dataset):
        if dataset is None:
            return None
        total = int(len(dataset))
        if total <= 0:
            return dataset

        subset_size = self._resolve_eval_subset_size(total)
        if subset_size <= 0 or subset_size >= total:
            return dataset

        indices = self._sample_eval_indices(total, subset_size)
        return Subset(dataset, indices)

    def _resolve_eval_subset_size(self, total: int) -> int:
        subset_size = int(getattr(self.args, "eval_subset_size", 0) or 0)
        if subset_size <= 0:
            max_eval_batches = int(getattr(self.args, "max_eval_batches", 0) or 0)
            if max_eval_batches > 0:
                world_size = max(int(getattr(self.args, "world_size", 1) or 1), 1)
                subset_size = max_eval_batches * int(self.args.per_device_eval_batch_size) * world_size
        return min(max(int(subset_size), 0), max(int(total), 0))

    def _sample_eval_indices(self, total: int, subset_size: int) -> list[int]:
        indices = self._eval_subset_permutation(total)[: int(subset_size)].tolist()
        indices.sort()
        return [int(index) for index in indices]

    def _eval_subset_permutation(self, total: int) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self._eval_subset_seed())
        return torch.randperm(int(total), generator=generator)

    def _eval_subset_seed(self) -> int:
        return int(getattr(self.args, "seed", 0) or 0) + int(
            getattr(self.state, "global_step", 0) or 0
        )

    def store_flos(self):
        # Trainer.save_checkpoint() calls store_flos() after eval/save. On large
        # Wan/VLA runs the CUDA memory pool can be completely saturated by the
        # preceding eval path, and the tiny distributed FLOPs broadcast may OOM.
        # FLOPs accounting is non-critical, so fall back to local accumulation.
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        try:
            return super().store_flos()
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            self.state.total_flos += self.current_flos
            self.current_flos = 0
            if self.is_world_process_zero():
                print("[warn] store_flos OOM during checkpoint save; fallback to local FLOPs accumulation.", flush=True)

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        merged = dict(logs)
        if self._log_sums:
            for key, total in self._log_sums.items():
                merged[key] = total / max(self._log_counts.get(key, 1), 1)
            self._log_sums = {}
            self._log_counts = {}
        super().log(merged, start_time=start_time)
