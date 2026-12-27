"""Scheduler helpers for video-action training.

This module owns scheduler construction and timestep conversion for the joint
video/action training path. It does not compute losses or mutate batches; the
trainer still decides when these helpers are called.
"""

from __future__ import annotations

import copy
import math

import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from humaniom.models.components.diffusion.scheduler import FlowMatchScheduler


class VideoActionSchedulingMixin:
    """Mixin for video/action noise scheduler state and timestep helpers."""

    def _init_action_schedulers(self) -> None:
        """Initialize scheduler state from training args without changing defaults.

        Inputs and side effects:
        - Reads action/video sigma flags from `self.args`.
        - Sets `video_scheduler`, `action_scheduler`, optional
          `shared_base_scheduler`, and timestep sharing flags on `self`.
        - Preserves the original training semantics for shared sigma and
          action/video noise multipliers.
        """

        self.video_scheduler = self.flow_scheduler
        action_sampling_distribution = str(
            getattr(self.args, "action_sampling_distribution", "uniform_index") or "uniform_index"
        ).strip().lower()
        action_sigma_min = float(getattr(self.args, "action_sigma_min", 0.0) or 0.0)
        action_sigma_max = float(getattr(self.args, "action_sigma_max", 1.0) or 1.0)
        action_train_sigma_min = float(getattr(self.args, "action_train_sigma_min", action_sigma_min) or action_sigma_min)
        action_train_sigma_max = float(getattr(self.args, "action_train_sigma_max", action_sigma_max) or action_sigma_max)
        action_hybrid_uniform_ratio = float(getattr(self.args, "action_hybrid_uniform_ratio", 0.3) or 0.3)
        action_hybrid_uniform_lower = float(
            getattr(self.args, "action_hybrid_uniform_lower", action_train_sigma_min) or action_train_sigma_min
        )
        action_hybrid_uniform_upper = float(
            getattr(self.args, "action_hybrid_uniform_upper", action_train_sigma_max) or action_train_sigma_max
        )
        action_lognormal_mean = float(getattr(self.args, "action_lognormal_mean", 1.39) or 1.39)
        action_lognormal_std = float(getattr(self.args, "action_lognormal_std", 1.2) or 1.2)
        self.action_scheduler = FlowMatchScheduler(
            num_train_timesteps=1000,
            shift=float(getattr(self.args, "action_snr_shift", 5.0) or 5.0),
            sigma_min=action_sigma_min,
            sigma_max=action_sigma_max,
            sampling_distribution=action_sampling_distribution,
            train_sigma_min=action_train_sigma_min,
            train_sigma_max=action_train_sigma_max,
            hybrid_uniform_ratio=action_hybrid_uniform_ratio,
            hybrid_uniform_lower=action_hybrid_uniform_lower,
            hybrid_uniform_upper=action_hybrid_uniform_upper,
            lognormal_mean=action_lognormal_mean,
            lognormal_std=action_lognormal_std,
        )
        self.action_noise_multiplier = float(getattr(self.args, "action_noise_multiplier", 1.0) or 1.0)
        self._share_video_action_timestep = bool(getattr(self.args, "share_video_action_timestep", False))
        self._true_shared_base_sigma = bool(getattr(self.args, "true_shared_base_sigma", False))
        self.video_noise_multiplier = float(getattr(self.args, "video_noise_multiplier", 1.0) or 1.0)
        self.video_high_sigma_ratio = float(getattr(self.args, "video_high_sigma_ratio", 0.0) or 0.0)
        self.video_noise_beta_alpha = float(getattr(self.args, "video_noise_beta_alpha", 0.0))
        self.video_noise_beta_beta = float(getattr(self.args, "video_noise_beta_beta", 1.0))
        if (not math.isfinite(self.video_noise_beta_alpha) or self.video_noise_beta_alpha < 0
                or not math.isfinite(self.video_noise_beta_beta) or self.video_noise_beta_beta <= 0):
            raise ValueError("Video noise Beta parameters must be finite, with alpha >= 0 and beta > 0")
        if self.video_noise_beta_alpha and (self._share_video_action_timestep or self._true_shared_base_sigma):
            raise ValueError("Video noise Beta sampling requires independent modality schedules")
        self.shared_base_scheduler: FlowMatchScheduler | None = None
        if self._true_shared_base_sigma:
            if abs(float(self.action_noise_multiplier)) <= 1e-8:
                raise ValueError("action_noise_multiplier must be non-zero when true_shared_base_sigma is enabled.")
            base_scale = float(self.action_noise_multiplier)
            self.shared_base_scheduler = FlowMatchScheduler(
                num_train_timesteps=1000,
                shift=float(getattr(self.args, "action_snr_shift", 5.0) or 5.0),
                sigma_min=action_sigma_min / base_scale,
                sigma_max=action_sigma_max / base_scale,
                sampling_distribution=action_sampling_distribution,
                train_sigma_min=action_train_sigma_min / base_scale,
                train_sigma_max=action_train_sigma_max / base_scale,
                hybrid_uniform_ratio=action_hybrid_uniform_ratio,
                hybrid_uniform_lower=action_hybrid_uniform_lower / base_scale,
                hybrid_uniform_upper=action_hybrid_uniform_upper / base_scale,
                lognormal_mean=action_lognormal_mean,
                lognormal_std=action_lognormal_std,
            )

    def _sample_training_timesteps(
        self,
        *,
        batch_size: int,
        device: torch.device,
        video_sequence_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample video/action timesteps and weights for one training batch.

        Returns `(video_timestep, video_weight, action_timestep, action_weight,
        action_sigma)`. Tensor shapes are one value per batch item. The method
        preserves the existing shared-timestep and true-shared-base-sigma
        behavior used by joint video/action loss computation.
        """

        if video_sequence_length is not None:
            self.video_scheduler.set_image_seq_len(
                int(video_sequence_length)
            )
        min_boundary = float(getattr(self.args, "min_timestep_boundary", 0.0) or 0.0)
        max_boundary = float(getattr(self.args, "max_timestep_boundary", 1.0) or 1.0)
        if self._true_shared_base_sigma:
            if self.shared_base_scheduler is None:
                raise RuntimeError("shared_base_scheduler is not initialized.")
            shared_sigma, shared_weight = self.shared_base_scheduler.sample(
                batch_size=batch_size,
                device=device,
                min_boundary=min_boundary,
                max_boundary=max_boundary,
                return_timesteps=False,
            )
            video_sigma = shared_sigma.to(device=device, dtype=torch.float32) * float(self.video_noise_multiplier)
            if self.video_high_sigma_ratio > 0:
                log_low = math.log(200.0)
                log_high = math.log(100000.0)
                mask = torch.rand(video_sigma.shape, device=device) < float(self.video_high_sigma_ratio)
                log_new_sigma = torch.rand(video_sigma.shape, device=device, dtype=torch.float32) * (log_high - log_low) + log_low
                video_sigma = torch.where(mask, log_new_sigma.exp(), video_sigma)
            action_sigma = shared_sigma.to(device=device, dtype=torch.float32) * float(self.action_noise_multiplier)
            video_timestep = self.shared_base_scheduler.timestep_from_sigma(video_sigma).to(device=device, dtype=torch.float32)
            action_timestep = self.shared_base_scheduler.timestep_from_sigma(action_sigma).to(device=device, dtype=torch.float32)
            return video_timestep, shared_weight, action_timestep, shared_weight, action_sigma.to(device=device, dtype=torch.float32)

        video_timestep, video_weight = self.video_scheduler.sample(
            batch_size=batch_size,
            device=device,
            min_boundary=min_boundary,
            max_boundary=max_boundary,
            return_timesteps=True,
        )
        if self.video_noise_beta_alpha:
            # This scheduler uses physical sigma=1 for noise, opposite to the
            # DreamZero paper's clean-time convention. Sample Beta(7,1) directly
            # in physical noise space, then use the scheduler's exact grid.
            alpha = torch.tensor(self.video_noise_beta_alpha, device=device)
            beta = torch.tensor(self.video_noise_beta_beta, device=device)
            sigma = torch.distributions.Beta(alpha, beta).sample((batch_size,))
            indices = self.video_scheduler.indices_from_sigma(sigma)
            video_timestep = self.video_scheduler.timesteps_from_indices(indices, device=device)
            video_weight = self.video_scheduler.weights_from_indices(indices, device=device)
        if self._share_video_action_timestep:
            shared_sigma, action_weight = self.action_scheduler.sample(
                batch_size=batch_size,
                device=device,
                min_boundary=min_boundary,
                max_boundary=max_boundary,
                return_timesteps=False,
            )
            shared_indices = self.action_scheduler.indices_from_sigma(shared_sigma).to(device=device, dtype=torch.long)
            video_timestep = self.video_scheduler.timesteps_from_indices(shared_indices, device=device)
            video_weight = self.video_scheduler.weights_from_indices(shared_indices, device=device)
            action_sigma = shared_sigma.to(device=device, dtype=torch.float32) * float(self.action_noise_multiplier)
            action_timestep = self.action_scheduler.timestep_from_sigma(action_sigma).to(device=device, dtype=torch.float32)
            return video_timestep, video_weight, action_timestep, action_weight, action_sigma.to(device=device, dtype=torch.float32)

        action_timestep, action_weight = self.action_scheduler.sample(
            batch_size=batch_size,
            device=device,
            min_boundary=min_boundary,
            max_boundary=max_boundary,
            return_timesteps=True,
        )
        action_sigma = self.action_scheduler.sigma_from_timestep(action_timestep).to(device=device, dtype=torch.float32)
        return video_timestep, video_weight, action_timestep, action_weight, action_sigma

    def _action_model_timestep(self, action_timestep: torch.Tensor) -> torch.Tensor:
        """Convert sampled action timesteps to the representation expected by the model."""

        if self._true_shared_base_sigma or self._share_video_action_timestep or self.action_scheduler._use_absolute_sigmas():
            return action_timestep.to(dtype=torch.float32)
        timestep_ids = self.action_scheduler._nearest_timestep_index(action_timestep.detach().cpu())
        return timestep_ids.to(device=action_timestep.device, dtype=torch.float32)

    def _build_inference_scheduler(
        self,
        flow_scheduler: FlowMatchScheduler,
        *,
        device: torch.device,
        num_steps: int,
        sigma_scale: float = 1.0,
    ) -> FlowMatchEulerDiscreteScheduler:
        """Build an inference scheduler while preserving optional sigma scaling.

        The returned scheduler is used during generated video/action evaluation.
        Scaling mutates only a deep copy, so the trainer's training scheduler
        state is not changed.
        """

        scheduler = flow_scheduler.build_inference_scheduler(device=device, num_steps=int(num_steps))
        if abs(float(sigma_scale) - 1.0) > 1e-8:
            scheduler = copy.deepcopy(scheduler)
            scheduler.sigmas = scheduler.sigmas * float(sigma_scale)
            scheduler.timesteps = scheduler.timesteps * float(sigma_scale)
            scheduler.sigma_min = float(scheduler.sigmas[-2].item()) if int(scheduler.sigmas.numel()) > 1 else float(scheduler.sigmas[-1].item())
            scheduler.sigma_max = float(scheduler.sigmas[0].item())
            scheduler._step_index = None
            scheduler._begin_index = None
        return scheduler
