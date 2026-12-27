"""Action/video duration alignment helpers for WanVideoActionDataset."""

from __future__ import annotations

import torch

from humaniom.data.video_action.temporal_sampling import (
    sampled_video_duration_seconds,
    sampled_video_fps,
)

from humaniom.data.action.transforms import get_action_transform_metadata


class WanVideoActionDurationMixin:
    """Methods that keep action sampling aligned to future-video duration."""

    def _validate_action_configuration(self) -> None:
        if int(self.history_action_steps) > 0:
            raise ValueError(
                "WanVideoActionDataset does not support history_action_steps > 0. "
                f"Configured history_action_steps={int(self.history_action_steps)}."
            )
        if not hasattr(self, "lerobot_dataset") or self.lerobot_dataset is None:
            return
        multi_ds = self.lerobot_dataset
        leaf_datasets = getattr(multi_ds, "_datasets", [])
        for leaf_ds in leaf_datasets:
            inner = multi_ds._unwrap_leaf_dataset(leaf_ds)
            self._validate_leaf_action_alignment(inner)

    def _validate_leaf_action_alignment(self, leaf_ds) -> None:
        action_transform = getattr(leaf_ds, "action_transform", None)
        if action_transform is None:
            return
        source_fps = self._get_source_video_fps(leaf_ds)
        if self._leaf_action_resamples_to_target_fps(leaf_ds):
            return
        if abs(float(source_fps) - float(self.target_action_fps)) >= 1e-6:
            raise ValueError(
                "action_transform encodes delta/action values without FPS resampling, but source "
                "fps differs from target_action_fps and would silently misalign action timing."
                f" repo_id={getattr(leaf_ds, 'repo_id', None)!r},"
                f" source_fps={float(source_fps)},"
                f" target_action_fps={float(self.target_action_fps)},"
                f" action_transform={getattr(action_transform, '__name__', type(action_transform).__name__)}"
            )

    @staticmethod
    def _leaf_action_resamples_to_target_fps(leaf_ds) -> bool:
        action_transform = getattr(leaf_ds, "action_transform", None)
        return get_action_transform_metadata(action_transform).resamples_to_target_fps

    def _resize_leaf_chunk_sizes_for_action_duration(self) -> None:
        """Resize leaf chunk_size so raw actions cover the active supervision duration.

        Video-action uses the future-video wall-clock interval. Current-image
        VLA instead uses its configured action steps and target action FPS.
        Frame rates may be low or nonintegral multiples of the target.
        For each leaf dataset, we set the lazy query window large enough to
        produce actions covering the selected wall-clock duration at the dataset's
        native action rate, then resample those actions to ``future_action_steps``.
        Delta-action transforms need one extra queried state because T states
        produce T-1 actions.
        """
        if not hasattr(self, "lerobot_dataset") or self.lerobot_dataset is None:
            return
        multi_ds = self.lerobot_dataset
        leaf_datasets = getattr(multi_ds, "_datasets", [])
        if not leaf_datasets:
            return

        desired_query_chunk_sizes: list[int] = []
        for leaf_ds in leaf_datasets:
            inner = multi_ds._unwrap_leaf_dataset(leaf_ds)
            desired_action_steps = int(self.history_action_steps) + int(self._compute_future_action_query_steps(inner))
            desired_query_chunk_sizes.append(
                int(desired_action_steps) + int(self._action_query_extra_state_steps(inner))
            )

        if not self.args.lazy_data:
            import warnings

            warnings.warn(
                "Action duration-aligned sampling requires lazy_data=True. "
                "Non-lazy delta_timestamps are baked at construction time. "
                "Skipping chunk_size resize.",
                RuntimeWarning,
            )
            return

        for leaf_ds, desired_chunk_size in zip(leaf_datasets, desired_query_chunk_sizes, strict=False):
            inner = multi_ds._unwrap_leaf_dataset(leaf_ds)
            if hasattr(inner, "chunk_size"):
                inner.chunk_size = int(desired_chunk_size)

    def _compute_future_action_query_steps(self, leaf_ds) -> int:
        """Compute raw source intervals needed for the active action horizon."""
        source_fps = self._get_source_video_fps(leaf_ds)
        future_seconds = self._compute_action_supervision_duration_seconds(leaf_ds)
        return max(1, int(round(float(source_fps) * future_seconds)))

    def _compute_future_action_source_steps(self, leaf_ds) -> int:
        """Compute post-transform action steps for the active action horizon."""
        output_fps = (
            float(self.target_action_fps)
            if self._leaf_action_resamples_to_target_fps(leaf_ds)
            else self._get_source_video_fps(leaf_ds)
        )
        future_seconds = self._compute_action_supervision_duration_seconds(leaf_ds)
        return max(1, int(round(float(output_fps) * future_seconds)))

    def _compute_action_supervision_duration_seconds(self, leaf_ds) -> float:
        """Return the action horizon without coupling current-image VLA to video targets."""
        if getattr(getattr(self, "action_layout", None), "name", None) == "arena_refpose_40":
            if self.target_action_fps != 50 or self.future_action_steps != 20:
                raise ValueError("HumanoidArena requires 20 action steps at 50 Hz")
            return self.future_action_steps / self.target_action_fps
        if bool(getattr(self, "current_observation_only_video_decode", False)):
            target_fps = float(self.target_action_fps)
            future_steps = int(self.future_action_steps)
            if target_fps <= 0.0:
                raise ValueError(
                    "target_action_fps must be positive for current-image VLA, "
                    f"got {target_fps!r}"
                )
            if future_steps <= 0:
                raise ValueError(
                    "future_action_steps must be positive for current-image VLA, "
                    f"got {future_steps!r}"
                )
            return float(future_steps) / target_fps
        return self._compute_future_video_duration_seconds(leaf_ds)

    def _compute_effective_video_fps(self, leaf_ds) -> float:
        """Return the average FPS produced by the main video sampler."""
        source_fps = float(self._get_source_video_fps(leaf_ds))
        return sampled_video_fps(
            source_fps=source_fps,
            target_fps=float(self.target_video_fps),
            intervals=max(int(self.future_video_num_frames), 1),
            allow_upsampling=bool(getattr(leaf_ds, "allow_video_upsampling", False)),
        )

    def _compute_future_video_duration_seconds(self, leaf_ds) -> float:
        """Return the wall-clock duration covered by the future video clip."""
        return sampled_video_duration_seconds(
            source_fps=float(self._get_source_video_fps(leaf_ds)),
            target_fps=float(self.target_video_fps),
            intervals=int(self.future_video_num_frames),
            allow_upsampling=bool(getattr(leaf_ds, "allow_video_upsampling", False)),
        )

    @staticmethod
    def _action_query_extra_state_steps(leaf_ds) -> int:
        """Return extra queried states needed to produce the requested action count."""
        action_transform = getattr(leaf_ds, "action_transform", None)
        if action_transform is None:
            return 0
        return max(
            0,
            get_action_transform_metadata(action_transform).action_frame_offset,
        )

    @staticmethod
    def _uniform_sample_indices(
        source_steps: int,
        target_steps: int,
    ) -> torch.Tensor:
        if source_steps <= 0 or target_steps <= 0:
            return torch.zeros((0,), dtype=torch.long)
        keep_steps = min(int(source_steps), int(target_steps))
        if keep_steps == int(source_steps):
            return torch.arange(int(source_steps), dtype=torch.long)
        if keep_steps == 1:
            return torch.zeros((1,), dtype=torch.long)
        return torch.linspace(0, int(source_steps) - 1, steps=keep_steps).round().to(torch.long)
