"""LTX-owned video-action training objective construction."""

from __future__ import annotations

from typing import Any, Mapping

import torch

from humaniom.models.capabilities.loss_terms import (
    PreparedFlowInput,
    StructuredLossTerm,
)


class LTXVideoActionTrainingPort:
    """Construct LTX-native noisy inputs, flow targets, and structured terms."""

    def __init__(self, model) -> None:
        self._model = model

    def encode_video(self, video, view_indices):
        return self._model.encode_video(video, view_indices)

    def first_frame_token_layout(self, latents, latent_view_indices, current_view_indices):
        """Locate each ordered view's first latent in the packed spatial-token grid."""
        from humaniom.models.capabilities.spatial_alignment import FirstFrameTokenLayout

        config = self._model.config
        if config.transformer_patch_size_t != 1:
            raise ValueError("First-frame alignment requires temporal patch size 1")
        patch = int(config.transformer_patch_size)
        height, width = (int(v) for v in latents.shape[-2:])
        if height % patch or width % patch:
            raise ValueError("Spatial grid is not divisible by transformer patch size")
        height, width = height // patch, width // patch
        rows = []
        if latent_view_indices is None:
            raise ValueError("Spatial alignment requires explicit video view indices")
        for latent_row, current_row in zip(latent_view_indices, current_view_indices, strict=True):
            blocks = self._model.video_model._split_view_blocks(latent_row)
            if [view for view, _, _ in blocks] != current_row.tolist():
                raise ValueError("Current RGB and latent view blocks do not correspond")
            rows.append([start for _, start, _ in blocks])
        frames = torch.tensor(rows, dtype=torch.long, device=latents.device)
        offsets = torch.arange(height * width, device=latents.device)
        indices = (frames[..., None] * (height * width) + offsets).flatten(1)
        return FirstFrameTokenLayout(indices, (height, width), frames)

    def prepare_video_flow(
        self,
        *,
        clean,
        noise,
        timestep,
        sample_weight,
        scheduler,
        target_mode="scheduler",
    ):
        if target_mode != "scheduler":
            raise ValueError(f"Unsupported LTX video target_mode={target_mode!r}")
        return PreparedFlowInput(
            noisy=scheduler.add_noise(clean, noise, timestep),
            target=scheduler.training_target(clean, noise, timestep),
            sample_weight=sample_weight,
        )

    def prepare_action_flow(
        self,
        *,
        clean,
        noise,
        timestep,
        sample_weight,
        scheduler,
    ):
        return PreparedFlowInput(
            noisy=scheduler.add_noise(clean, noise, timestep),
            target=scheduler.training_target(clean, noise, timestep),
            sample_weight=sample_weight,
        )

    def video_term(
        self,
        *,
        prediction,
        target,
        mask,
        sample_weight,
    ):
        return StructuredLossTerm(
            objective="video_flow",
            prediction=prediction,
            target=target,
            mask=mask,
            sample_weight=sample_weight,
            diagnostics={"family": "ltx"},
        )

    def action_term(
        self,
        *,
        prediction,
        target,
        mask,
        sample_weight,
        diagnostics: Mapping[str, Any] | None = None,
    ):
        return StructuredLossTerm(
            objective="action_flow",
            prediction=prediction,
            target=target,
            mask=mask,
            sample_weight=sample_weight,
            diagnostics={"family": "ltx", **dict(diagnostics or {})},
        )


__all__ = ["LTXVideoActionTrainingPort"]
