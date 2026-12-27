"""Sampling loops for video-action training.

This module contains inference-time denoising loops used by eval samples and
open-loop action evaluation. The loops call model `forward`
and trainer-provided scheduler/batch helpers, but they do not own loss
construction or checkpoint/evaluate orchestration. Input batches follow the
trainer contract: videos are `[B,C,T,H,W]`, view/loss masks are `[B,T]`, and
future actions are `[B,T,D]`.
"""

from __future__ import annotations

import torch


class VideoActionSamplingMixin:
    """Mixin for generated video/action sampling used during evaluation."""

    def _prepare_joint_sampling_model_context(self, model_ref, batch: dict):
        del model_ref, batch
        return None

    def _forward_joint_sampling_model(
        self,
        model_ref,
        batch: dict,
        generator_inputs: dict,
        sampling_context,
    ):
        del batch, sampling_context
        return model_ref(**generator_inputs)

    @torch.no_grad()
    def _sample_joint_future(
        self,
        batch: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample joint future video and actions.

        The method combines context and future video, encodes it with
        `model_ref.encode_video`, applies condition masks where `loss_mask <= 0`,
        then runs video/action denoising. It may set the model to eval mode but
        does not update parameters or write files. Returned decoded video uses
        the combined future layout, and actions keep the input `[B,T,D]` shape.
        """
        model_ref = self._unwrap_model(self.model)
        model_ref.eval()

        device = next(model_ref.parameters()).device
        batch_size = int(batch["future_actions"].shape[0])
        future_actions = batch["future_actions"]
        text_emb = batch.get("text_emb")
        combined_video, combined_view_indices, combined_video_loss_mask = self._combine_context_and_future_video(batch)

        cond_latents, latent_view_indices = self._encode_video_with_capability(
            model_ref,
            combined_video,
            combined_view_indices,
        )
        if cond_latents is None:
            raise ValueError("Future video latents are required for joint sampling.")
        if latent_view_indices is not None:
            latent_view_indices = latent_view_indices.to(device=device)
        combined_loss_mask = self._downsample_loss_mask(
            combined_video_loss_mask,
            int(cond_latents.shape[2]),
            combined_view_indices,
            latent_view_indices,
        )
        base_cond_latents, base_cond_mask_latent = self._build_future_condition_latents(
            model_ref=model_ref,
            future_latents=cond_latents.to(device=device, dtype=torch.float32),
            future_latent_view_indices=latent_view_indices,
        )
        cross_view_latent_indices = latent_view_indices

        num_latent_frames = (
            int(latent_view_indices.shape[1])
            if latent_view_indices is not None
            else int(cond_latents.shape[2])
        )
        scale = int(model_ref.video_model.vae.config.scale_factor_spatial)
        latent_shape = (
            batch_size,
            int(model_ref.video_model.latent_channels),
            num_latent_frames,
            int(combined_video.shape[-2]) // scale,
            int(combined_video.shape[-1]) // scale,
        )

        video_latents = torch.randn(latent_shape, device=device, dtype=torch.float32)
        action_latents = torch.randn_like(future_actions, device=device, dtype=torch.float32)
        cond_latents = cond_latents.to(device=device, dtype=torch.float32)
        loss_condition_mask = combined_loss_mask.to(device=device, dtype=torch.float32) <= 0.5
        cond_mask_latent = loss_condition_mask
        if base_cond_mask_latent is not None:
            base_cond_mask_latent = base_cond_mask_latent.to(device=device, dtype=torch.bool)
            cond_mask_latent = cond_mask_latent | base_cond_mask_latent
        video_latents = self._apply_condition_latents(video_latents, cond_latents, cond_mask_latent)

        num_steps = self._get_action_eval_steps()
        self.video_scheduler.set_image_seq_len(
            int(latent_shape[2])
            * int(latent_shape[3])
            * int(latent_shape[4])
        )
        if self._true_shared_base_sigma:
            if self.shared_base_scheduler is None:
                raise RuntimeError("shared_base_scheduler is not initialized.")
            video_infer_scheduler = self._build_inference_scheduler(
                self.shared_base_scheduler,
                device=device,
                num_steps=num_steps,
                sigma_scale=float(self.video_noise_multiplier),
            )
            action_infer_scheduler = self._build_inference_scheduler(
                self.shared_base_scheduler,
                device=device,
                num_steps=num_steps,
                sigma_scale=float(self.action_noise_multiplier),
            )
        else:
            video_infer_scheduler = self._build_inference_scheduler(
                self.video_scheduler,
                device=device,
                num_steps=num_steps,
            )
            action_infer_scheduler = self._build_inference_scheduler(
                self.action_scheduler,
                device=device,
                num_steps=num_steps,
                sigma_scale=float(self.action_noise_multiplier) if self._share_video_action_timestep else 1.0,
            )
        video_latents = video_latents * float(video_infer_scheduler.sigmas[0].item())
        action_latents = action_latents * float(action_infer_scheduler.sigmas[0].item())
        video_latents = self._apply_condition_latents(video_latents, cond_latents, cond_mask_latent)
        video_timesteps = video_infer_scheduler.timesteps

        action_dtype = next(model_ref.action_out_proj.parameters()).dtype
        sampling_context = self._prepare_joint_sampling_model_context(
            model_ref,
            batch,
        )
        for step_idx, video_timestep in enumerate(video_timesteps):
            # Keep scalar for scheduler.step(); expand to (B,) only for model forward
            action_timestep_scalar = action_infer_scheduler.timesteps[step_idx].to(device=device, dtype=torch.float32)
            action_timestep_batch = action_timestep_scalar.expand(batch_size)
            action_model_timestep = self._action_model_timestep(action_timestep_batch)
            action_sigma = action_infer_scheduler.sigmas[step_idx].to(device=device, dtype=torch.float32).expand(batch_size)
            model_video_timestep = video_timestep.expand(batch_size).to(device=device, dtype=torch.float32)

            outputs = self._forward_joint_sampling_model(
                model_ref,
                batch,
                {
                    "future_noisy_latents": video_latents.to(dtype=torch.float32),
                    "future_timestep": model_video_timestep,
                    "future_noisy_actions": action_latents.to(dtype=action_dtype),
                    "action_timestep": action_model_timestep.to(device=device, dtype=torch.float32),
                    "action_sigma": action_sigma.to(device=device, dtype=torch.float32),
                    "text_emb": text_emb,
                    "future_latent_view_indices": latent_view_indices,
                    "future_cross_view_latent_indices": cross_view_latent_indices,
                    "robot_names": batch.get("robot_name"),
                    "dataset_mlp_names": batch.get("dataset_mlp_name"),
                    "action_dim_mask": batch.get("action_dim_mask"),
                    **self._state_forward_kwargs(model_ref, batch),
                    "skip_action_branch": False,
                    "return_dict": True,
                },
                sampling_context,
            )

            video_latents = video_infer_scheduler.step(
                outputs.pred_video_flow.to(dtype=torch.float32),
                video_timestep,
                video_latents,
                return_dict=False,
            )[0]
            video_latents = self._apply_condition_latents(video_latents, cond_latents, cond_mask_latent)
            action_latents = action_infer_scheduler.step(
                outputs.pred_action_flow.to(dtype=torch.float32),
                action_timestep_scalar,
                action_latents,
                return_dict=False,
            )[0]

        decoded = model_ref.video_model.decode_multiview_latents(
            video_latents,
            view_indices=combined_view_indices,
            target_num_frames=int(combined_video.shape[2]),
        )
        return decoded, action_latents
