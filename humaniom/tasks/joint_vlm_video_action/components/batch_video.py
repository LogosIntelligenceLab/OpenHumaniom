"""Batch and video assembly helpers for video-action training.

This module keeps tensor assembly logic separate from the Trainer loss methods.
It builds context and future clips, view-index layouts, and condition masks.
The loss entry points stay in `action_trainer.py`. Video tensors use [B,C,T,H,W].
View indices and video loss/pad masks use flattened per-sample time layout [B,T].
Loss masks use 1.0 for predicted/loss frames and 0.0 for context/condition
frames.
"""

from __future__ import annotations

import torch

from humaniom.models.capabilities.video_action import uses_sparse_history_context


class VideoActionBatchVideoMixin:
    """Mixin for video/context/future tensor assembly used by trainer losses."""

    def _use_backbone_history_context(self, model_ref=None) -> bool:
        """Return whether sparse history/current context should condition backbone video."""
        del model_ref
        return bool(uses_sparse_history_context(self.args))

    def _concat_context_segments(
        self,
        prefix_video: torch.Tensor | None,
        prefix_view_indices: torch.Tensor | None,
        prefix_video_is_pad: torch.Tensor | None,
        suffix_video: torch.Tensor | None,
        suffix_view_indices: torch.Tensor | None,
        suffix_video_is_pad: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Concatenate two context clips while preserving view-block ordering.

        Both clips use `[B,C,T,H,W]`; optional view indices and pad masks are
        `[B,T]`. If view indices are present, frames are concatenated within
        matching view blocks rather than blindly along the flattened time axis.
        """
        if prefix_video is None or int(prefix_video.ndim) != 5 or int(prefix_video.shape[2]) == 0:
            return suffix_video, suffix_view_indices, suffix_video_is_pad
        if suffix_video is None or int(suffix_video.ndim) != 5 or int(suffix_video.shape[2]) == 0:
            return prefix_video, prefix_view_indices, prefix_video_is_pad

        if prefix_view_indices is None or suffix_view_indices is None:
            combined_video = torch.cat([prefix_video, suffix_video], dim=2)
            combined_pad = None
            if prefix_video_is_pad is not None and suffix_video_is_pad is not None:
                combined_pad = torch.cat([prefix_video_is_pad, suffix_video_is_pad], dim=1)
            return combined_video, None, combined_pad

        combined_video_rows: list[torch.Tensor] = []
        combined_view_rows: list[torch.Tensor] = []
        combined_pad_rows: list[torch.Tensor] = []
        batch_size = int(prefix_video.shape[0])
        for batch_idx in range(batch_size):
            prefix_blocks = self._split_view_blocks(prefix_view_indices[batch_idx])
            suffix_blocks = self._split_view_blocks(suffix_view_indices[batch_idx])
            if len(prefix_blocks) != len(suffix_blocks):
                raise ValueError(f"Context view block mismatch: {prefix_blocks} vs {suffix_blocks}")

            sample_video_chunks: list[torch.Tensor] = []
            sample_view_chunks: list[torch.Tensor] = []
            sample_pad_chunks: list[torch.Tensor] = []
            for prefix_block, suffix_block in zip(prefix_blocks, suffix_blocks, strict=False):
                prefix_view_id, prefix_start, prefix_end = prefix_block
                suffix_view_id, suffix_start, suffix_end = suffix_block
                if int(prefix_view_id) != int(suffix_view_id):
                    raise ValueError(f"Context view id mismatch: {prefix_block} vs {suffix_block}")
                sample_video_chunks.append(
                    torch.cat(
                        [
                            prefix_video[batch_idx : batch_idx + 1, :, prefix_start:prefix_end, :, :],
                            suffix_video[batch_idx : batch_idx + 1, :, suffix_start:suffix_end, :, :],
                        ],
                        dim=2,
                    )
                )
                sample_view_chunks.append(
                    torch.cat(
                        [
                            prefix_view_indices[batch_idx, prefix_start:prefix_end],
                            suffix_view_indices[batch_idx, suffix_start:suffix_end],
                        ],
                        dim=0,
                    )
                )
                if prefix_video_is_pad is not None and suffix_video_is_pad is not None:
                    sample_pad_chunks.append(
                        torch.cat(
                            [
                                prefix_video_is_pad[batch_idx, prefix_start:prefix_end],
                                suffix_video_is_pad[batch_idx, suffix_start:suffix_end],
                            ],
                            dim=0,
                        )
                    )

            combined_video_rows.append(torch.cat(sample_video_chunks, dim=2))
            combined_view_rows.append(torch.cat(sample_view_chunks, dim=0))
            if sample_pad_chunks:
                combined_pad_rows.append(torch.cat(sample_pad_chunks, dim=0))

        return (
            torch.cat(combined_video_rows, dim=0),
            torch.stack(combined_view_rows, dim=0),
            torch.stack(combined_pad_rows, dim=0) if combined_pad_rows else None,
        )

    def _current_video_from_inputs(
        self,
        inputs: dict,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Return current-frame video, view indices, and pad mask from a batch."""
        return (
            inputs.get("current_video"),
            inputs.get("current_view_indices"),
            inputs.get("current_video_is_pad"),
        )

    def _conditioning_context_from_inputs(
        self,
        inputs: dict,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Build sparse-history plus current-frame conditioning context."""
        current_video, current_view_indices, current_video_is_pad = self._current_video_from_inputs(inputs)
        return self._concat_context_segments(
            inputs.get("sparse_history_video"),
            inputs.get("sparse_history_view_indices"),
            inputs.get("sparse_history_video_is_pad"),
            current_video,
            current_view_indices,
            current_video_is_pad,
        )

    def _combine_context_and_future_video(
        self,
        inputs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Combine conditioning context with future video for joint training.

        Returns `(video, view_indices, loss_mask)`. The video is `[B,C,T,H,W]`;
        `view_indices` is `[B,T]` when multiview layout is active; `loss_mask`
        is `[B,T]` with 0.0 for history/current condition frames and 1.0 or the
        original `future_video_loss_mask` for future prediction frames.
        """
        context_video, context_view_indices, _ = self._conditioning_context_from_inputs(inputs)
        future_video = inputs["future_video"]
        future_view_indices = inputs.get("future_view_indices")
        future_video_loss_mask = inputs.get("future_video_loss_mask")

        if not self._use_backbone_history_context():
            if future_video_loss_mask is None:
                combined_loss_mask = torch.ones(
                    (int(future_video.shape[0]), int(future_video.shape[2])),
                    device=future_video.device,
                    dtype=torch.float32,
                )
            else:
                combined_loss_mask = future_video_loss_mask.float()
            return future_video, future_view_indices, combined_loss_mask

        if context_video is None or int(context_video.ndim) != 5 or int(context_video.shape[2]) == 0:
            if future_video_loss_mask is None:
                combined_loss_mask = torch.ones(
                    (int(future_video.shape[0]), int(future_video.shape[2])),
                    device=future_video.device,
                    dtype=torch.float32,
                )
            else:
                combined_loss_mask = future_video_loss_mask.float()
            return future_video, future_view_indices, combined_loss_mask

        if future_view_indices is None or context_view_indices is None:
            combined_video = torch.cat([context_video, future_video], dim=2)
            context_mask = torch.zeros(
                (int(context_video.shape[0]), int(context_video.shape[2])),
                device=context_video.device,
                dtype=torch.float32,
            )
            future_mask = (
                future_video_loss_mask.float()
                if future_video_loss_mask is not None
                else torch.ones(
                    (int(future_video.shape[0]), int(future_video.shape[2])),
                    device=future_video.device,
                    dtype=torch.float32,
                )
            )
            combined_loss_mask = torch.cat([context_mask, future_mask], dim=1)
            return combined_video, None, combined_loss_mask

        combined_video_rows: list[torch.Tensor] = []
        combined_view_rows: list[torch.Tensor] = []
        combined_mask_rows: list[torch.Tensor] = []
        batch_size = int(future_video.shape[0])
        for batch_idx in range(batch_size):
            context_blocks = self._split_view_blocks(context_view_indices[batch_idx])
            future_blocks = self._split_view_blocks(future_view_indices[batch_idx])
            future_blocks_by_view: dict[int, list[tuple[int, int, int]]] = {}
            for future_block in future_blocks:
                future_blocks_by_view.setdefault(int(future_block[0]), []).append(future_block)
            used_future_blocks: set[tuple[int, int, int]] = set()

            sample_video_chunks: list[torch.Tensor] = []
            sample_view_chunks: list[torch.Tensor] = []
            sample_mask_chunks: list[torch.Tensor] = []
            future_mask = (
                future_video_loss_mask[batch_idx]
                if future_video_loss_mask is not None
                else torch.ones(
                    (int(future_video.shape[2]),),
                    device=future_video.device,
                    dtype=torch.float32,
                )
            )

            if context_blocks:
                for context_block in context_blocks:
                    context_view_id, context_start, context_end = context_block
                    context_chunk = context_video[batch_idx : batch_idx + 1, :, context_start:context_end, :, :]
                    context_views = context_view_indices[batch_idx, context_start:context_end]
                    context_mask = torch.zeros(
                        (context_end - context_start,),
                        device=future_video.device,
                        dtype=torch.float32,
                    )
                    view_future_blocks = future_blocks_by_view.get(int(context_view_id), [])
                    future_block = view_future_blocks.pop(0) if view_future_blocks else None
                    if future_block is None:
                        sample_video_chunks.append(context_chunk)
                        sample_view_chunks.append(context_views)
                        sample_mask_chunks.append(context_mask)
                        continue

                    used_future_blocks.add(tuple(int(v) for v in future_block))
                    _, future_start, future_end = future_block
                    future_chunk = future_video[batch_idx : batch_idx + 1, :, future_start:future_end, :, :]
                    sample_video_chunks.append(torch.cat([context_chunk, future_chunk], dim=2))
                    sample_view_chunks.append(
                        torch.cat([context_views, future_view_indices[batch_idx, future_start:future_end]], dim=0)
                    )
                    sample_mask_chunks.append(torch.cat([context_mask, future_mask[future_start:future_end].float()], dim=0))
                for future_block in future_blocks:
                    future_block_key = tuple(int(v) for v in future_block)
                    if future_block_key in used_future_blocks:
                        continue
                    _, future_start, future_end = future_block
                    sample_video_chunks.append(future_video[batch_idx : batch_idx + 1, :, future_start:future_end, :, :])
                    sample_view_chunks.append(future_view_indices[batch_idx, future_start:future_end])
                    sample_mask_chunks.append(future_mask[future_start:future_end].float())
            else:
                sample_video_chunks.append(future_video[batch_idx : batch_idx + 1])
                sample_view_chunks.append(future_view_indices[batch_idx])
                sample_mask_chunks.append(future_mask.float())

            combined_video_rows.append(torch.cat(sample_video_chunks, dim=2).squeeze(0))
            combined_view_rows.append(torch.cat(sample_view_chunks, dim=0))
            combined_mask_rows.append(torch.cat(sample_mask_chunks, dim=0))

        combined_video = torch.stack(combined_video_rows, dim=0)
        combined_view_indices = torch.stack(combined_view_rows, dim=0)
        combined_loss_mask = torch.stack(combined_mask_rows, dim=0)
        return combined_video, combined_view_indices, combined_loss_mask

    def _build_future_condition_latents(
        self,
        *,
        model_ref,
        future_latents: torch.Tensor,
        future_latent_view_indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return first-frame condition latents and a `[B,T]` bool condition mask."""
        if not bool(getattr(self.args, "conditioning_on_first_frame", True)):
            return None, None
        cond_strategy = str(getattr(self.args, "conditioning_strategy", "frame_replace") or "frame_replace").strip().lower()
        if cond_strategy != "frame_replace":
            raise ValueError(f"Unsupported conditioning_strategy={cond_strategy!r}")
        batch_size = int(future_latents.shape[0])
        raw_conditioning_frames = int(
            getattr(
                self.args,
                "conditioning_video_num_frames",
                1,
            )
            or 1
        )
        num_conditional_frames = self._num_conditional_latent_frames(model_ref, raw_conditioning_frames)
        cond_mask = self._build_condition_mask(
            future_latent_view_indices,
            int(future_latents.shape[2]),
            num_conditional_frames=num_conditional_frames,
            device=future_latents.device,
            batch_size=batch_size,
        )
        if cond_mask is None:
            return None, None
        cond_latents = future_latents
        return cond_latents, cond_mask

    def _extract_future_visual_segment(
        self,
        frames: torch.Tensor,
        combined_view_indices: torch.Tensor | None,
        future_view_indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Slice decoded frames back to the future-only visual segment.

        Decoded frames are `[B,T,C,H,W]` after video decode/tile helpers. When
        view indices are present, the function extracts the tail of each
        combined context+future view block that matches `future_view_indices`.
        """
        if combined_view_indices is None or future_view_indices is None:
            return frames, future_view_indices
        if frames.ndim != 5:
            return frames, future_view_indices
        if int(frames.shape[0]) != int(combined_view_indices.shape[0]) or int(frames.shape[0]) != int(future_view_indices.shape[0]):
            return frames, future_view_indices

        future_rows: list[torch.Tensor] = []
        future_view_rows: list[torch.Tensor] = []
        for batch_idx in range(int(frames.shape[0])):
            combined_blocks = self._split_view_blocks(combined_view_indices[batch_idx])
            future_blocks = self._split_view_blocks(future_view_indices[batch_idx])
            combined_blocks_by_view: dict[int, list[tuple[int, int, int]]] = {}
            for combined_block in combined_blocks:
                combined_blocks_by_view.setdefault(int(combined_block[0]), []).append(combined_block)
            sample_chunks: list[torch.Tensor] = []
            sample_views: list[torch.Tensor] = []
            for future_block in future_blocks:
                future_view_id, future_start, future_end = future_block
                view_combined_blocks = combined_blocks_by_view.get(int(future_view_id), [])
                combined_block = view_combined_blocks.pop(0) if view_combined_blocks else None
                if combined_block is None:
                    return frames, future_view_indices
                future_len = int(future_end - future_start)
                _, combined_start, combined_end = combined_block
                if int(combined_end - combined_start) < future_len:
                    return frames, future_view_indices
                future_slice_start = int(combined_end) - future_len
                sample_chunks.append(frames[batch_idx : batch_idx + 1, future_slice_start:combined_end])
                sample_views.append(future_view_indices[batch_idx, future_start:future_end])
            future_rows.append(torch.cat(sample_chunks, dim=1))
            future_view_rows.append(torch.cat(sample_views, dim=0))
        return torch.cat(future_rows, dim=0), torch.stack(future_view_rows, dim=0)

    @staticmethod
    def _apply_condition_latents(
        latents: torch.Tensor,
        cond_latents: torch.Tensor | None,
        cond_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Replace latent frames where the `[B,T]` condition mask is truthy."""
        if cond_latents is None or cond_mask is None:
            return latents
        cond_mask_tensor = cond_mask[:, None, :, None, None].to(device=latents.device, dtype=latents.dtype)
        cond_latents = cond_latents.to(device=latents.device, dtype=latents.dtype)
        return cond_latents * cond_mask_tensor + latents * (1 - cond_mask_tensor)
