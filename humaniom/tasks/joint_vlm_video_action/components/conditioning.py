"""Shared latent conditioning, frame alignment, and training-step profiling."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from humaniom.models.components.diffusion.conditioning import (
    build_condition_mask,
    split_view_blocks,
)


class VideoConditioningMixin:
    @staticmethod
    def _downsample_loss_mask(
        video_loss_mask: torch.Tensor | None,
        latent_frames: int,
        view_indices: torch.Tensor | None = None,
        latent_view_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if video_loss_mask is None:
            return None
        if video_loss_mask.ndim != 2:
            raise ValueError(f"video_loss_mask must be [B, T], got {tuple(video_loss_mask.shape)}")
        if int(video_loss_mask.shape[1]) == latent_frames:
            return video_loss_mask.float()
        if view_indices is not None and latent_view_indices is not None:
            if view_indices.ndim != 2:
                raise ValueError(f"view_indices must be [B, T], got {tuple(view_indices.shape)}")
            if latent_view_indices.ndim != 2:
                raise ValueError(f"latent_view_indices must be [B, T], got {tuple(latent_view_indices.shape)}")
            rows: list[torch.Tensor] = []
            for batch_idx in range(int(video_loss_mask.shape[0])):
                raw_blocks = split_view_blocks(view_indices[batch_idx])
                latent_blocks = split_view_blocks(latent_view_indices[batch_idx])
                if len(raw_blocks) != len(latent_blocks):
                    raise ValueError(f"Raw/latent block mismatch: {raw_blocks} vs {latent_blocks}")
                chunks: list[torch.Tensor] = []
                for raw_block, latent_block in zip(raw_blocks, latent_blocks, strict=False):
                    raw_view_id, raw_start, raw_end = raw_block
                    latent_view_id, latent_start, latent_end = latent_block
                    if int(raw_view_id) != int(latent_view_id):
                        raise ValueError(f"View id mismatch between raw and latent blocks: {raw_block} vs {latent_block}")
                    raw_chunk = video_loss_mask[batch_idx : batch_idx + 1, raw_start:raw_end].float()
                    target_len = latent_end - latent_start
                    if int(raw_chunk.shape[1]) == int(target_len):
                        chunks.append(raw_chunk.squeeze(0))
                    else:
                        chunks.append(F.adaptive_avg_pool1d(raw_chunk.unsqueeze(1), target_len).squeeze(0).squeeze(0))
                rows.append(torch.cat(chunks, dim=0))
            return torch.stack(rows, dim=0)
        return F.adaptive_avg_pool1d(video_loss_mask.float().unsqueeze(1), latent_frames).squeeze(1)

    @staticmethod
    def _build_condition_mask(
        view_indices: torch.Tensor | None,
        num_frames: int,
        *,
        num_conditional_frames: int,
        device: torch.device,
        batch_size: int | None = None,
    ) -> torch.Tensor | None:
        return build_condition_mask(
            view_indices,
            num_frames,
            num_conditional_frames=num_conditional_frames,
            device=device,
            batch_size=batch_size,
        )

    def _num_conditional_latent_frames(self, model_ref, raw_num_conditional_frames: int) -> int:
        raw_num_conditional_frames = int(raw_num_conditional_frames)
        if raw_num_conditional_frames <= 0:
            return 0
        video_model = getattr(model_ref, "video_model", None)
        if video_model is None:
            video_model = model_ref
        convert_fn = getattr(video_model, "_num_latent_frames_for_frames", None)
        if callable(convert_fn):
            return int(convert_fn(raw_num_conditional_frames))
        return raw_num_conditional_frames

    def training_step(self, model, inputs, num_items_in_batch=None):
        profile_enabled = self._profile_enabled()
        if profile_enabled:
            now = time.perf_counter()
            self._profile_step_stats = {}
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            if self._profile_last_step_end is not None:
                self._profile_note("dataloader_time", now - self._profile_last_step_end)
            self._profile_step_start = now
        try:
            loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        except RuntimeError as exc:
            if self._is_oom_error(exc):
                self._log_oom_batch_context(exc, inputs)
            raise
        if profile_enabled:
            self._profile_sync_cuda()
            step_end = time.perf_counter()
            step_time = step_end - (self._profile_step_start or step_end)
            if torch.cuda.is_available():
                self._profile_note(
                    "cuda_allocated_peak_bytes",
                    float(torch.cuda.max_memory_allocated()),
                )
                self._profile_note(
                    "cuda_reserved_peak_bytes",
                    float(torch.cuda.max_memory_reserved()),
                )
            cur_global = self.state.global_step
            if cur_global != self._profile_prev_global_step:
                self._profile_prev_global_step = cur_global
                if self._profile_should_log(cur_global) and self.is_world_process_zero():
                    print(self._format_profile(cur_global, step_time))
            self._profile_last_step_end = time.perf_counter()
        return loss
