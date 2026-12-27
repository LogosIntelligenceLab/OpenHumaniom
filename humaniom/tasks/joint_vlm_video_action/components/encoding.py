"""Batch-level video encoding orchestration for video-action training.

This mixin prepares trainer batches for `model_ref.encode_video` and related
model-side cache/text helpers. The primitive encode/decode implementation stays
on the model; this module only assembles `[B,C,T,H,W]` clips, view indices, and
loss/condition masks for training and eval sampling.
"""

from __future__ import annotations

import time

import torch


class VideoActionEncodingMixin:
    """Mixin for VAE/video encode orchestration and text embedding composition."""

    def _encode_video_with_capability(
        self,
        model_ref,
        video: torch.Tensor,
        view_indices: torch.Tensor | None,
    ):
        registry = getattr(model_ref, "_capability_registry", None)
        if registry is None:
            registry = getattr(
                getattr(self, "model", None),
                "_capability_registry",
                None,
            )
        if registry is None:
            return model_ref.encode_video(video, view_indices)
        return registry.port("video_diffusion_training").encode_video(
            video,
            view_indices,
        )

    def _encode_joint_inputs(
        self,
        model_ref,
        inputs: dict,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Encode combined context/future video for joint video-action training.

        The combined video is `[B,C,T,H,W]`; optional view indices and loss mask
        are [B,T]. Both attention paths use the same latent view indices.
        """
        profile_enabled = self._profile_enabled()
        if profile_enabled:
            start = time.perf_counter()

        combined_video, combined_view_indices, combined_video_loss_mask = self._combine_context_and_future_video(inputs)
        combined_latents, combined_latent_view_indices = self._encode_video_with_capability(
            model_ref,
            combined_video,
            combined_view_indices,
        )
        if combined_latents is None:
            raise ValueError("Future video latents are required for joint training.")

        if profile_enabled:
            self._profile_sync_cuda(combined_latents.device)
            self._profile_note("vae_time", time.perf_counter() - start)

        combined_loss_mask = self._downsample_loss_mask(
            combined_video_loss_mask,
            int(combined_latents.shape[2]),
            combined_view_indices,
            combined_latent_view_indices,
        )
        return (
            combined_latents,
            combined_latent_view_indices,
            combined_latent_view_indices,
            combined_loss_mask,
        )
