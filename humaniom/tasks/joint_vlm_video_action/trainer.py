"""Unified Trainer adapter for paired Reasoner and Generator inputs."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import time

from humaniom.models.capabilities.joint_vlm_video_action import (
    JointReasonerRequest,
    JointVideoActionGeneratorRequest,
)
from humaniom.tasks.joint_vlm_video_action.action_trainer import VideoActionTrainer
from humaniom.training.data_execution.large_scale import (
    LargeScaleDataExecutionMixin,
)


class StatelessReasonerJointTrainer(
    LargeScaleDataExecutionMixin,
    VideoActionTrainer,
):
    """Combine DatasetPlan execution with the stateless joint model request."""

    def _prepare_auxiliary_forward(self, model_ref, inputs, generator_inputs, *, condition_mask):
        """Build request-local capture indices, detached teacher targets and masks."""
        settings = getattr(self.args, "spatial_forcing", {})
        if not model_ref.training or not settings.get("enabled", False):
            return None
        from humaniom.models.components.omnivggt import OmniVGGTTeacher, TEACHER_PACKAGE_VERSION
        from humaniom.models.capabilities.spatial_alignment import VideoTokenCaptureRequest
        from humaniom.tasks.joint_vlm_video_action.spatial_forcing import SpatialForwardContext, spatial_teacher_images

        layout = self._loss_capability_port("spatial_alignment").first_frame_token_layout(
            generator_inputs["future_noisy_latents"], generator_inputs["future_latent_view_indices"],
            inputs["current_view_indices"],
        )
        if condition_mask is None or not bool(condition_mask.gather(1, layout.latent_frame_indices).all()):
            raise ValueError("Spatial alignment requires clean current-frame latent conditioning")
        valid_views = ~inputs["current_video_is_pad"].bool()
        if inputs.get("sample_valid") is not None:
            valid_views = valid_views & inputs["sample_valid"].bool().reshape(-1, 1)
        images = spatial_teacher_images(inputs["current_video"])
        if images.shape[:2] != valid_views.shape:
            raise ValueError("Spatial alignment requires one current RGB frame per view")
        if not hasattr(self, "_spatial_teacher"):
            self._spatial_teacher = OmniVGGTTeacher(settings["teacher"]["checkpoint"], images.device)
            self._spatial_contract = {"version": 1, "target": "current_first_latent_v1",
                "geometry": "aspect_resize_bottom_right_pad_grid_sample_v1",
                "input_range": "video_minus_one_one_to_rgb_zero_one_v1",
                "layers": list(self.args.spatial_alignment_layers), "weight": float(settings["weight"]),
                "teacher_package": TEACHER_PACKAGE_VERSION}
            print(f"[spatial-forcing] {json.dumps(self._spatial_contract, sort_keys=True)}", flush=True)
        target = self._spatial_teacher(images, valid_views, layout.grid_size)
        mask = valid_views.repeat_interleave(layout.grid_size[0] * layout.grid_size[1], dim=1)
        request = VideoTokenCaptureRequest(tuple(self.args.spatial_alignment_layers), layout.token_indices)
        return SpatialForwardContext(request, target, mask)

    def _compute_auxiliary_loss(self, model_output, context):
        """Keep the weighted alignment loss differentiable; detach only metrics."""
        from humaniom.tasks.joint_vlm_video_action.spatial_forcing import spatial_cosine_loss
        loss = spatial_cosine_loss(model_output.spatial_alignment_features, context.target, context.mask)
        weighted = loss * float(self.args.spatial_forcing["weight"])
        return weighted, {"spatial/loss": loss.detach(), "spatial/weighted_loss": weighted.detach(),
            "spatial/valid_token_fraction": context.mask.float().mean().detach()}

    @staticmethod
    def _is_bridge_parameter(name: str) -> bool:
        normalized = str(name).removeprefix("module.")
        return normalized.startswith("bridges.")

    def create_optimizer(self):
        bridge_lr = getattr(self.args, "bridge_learning_rate", None)
        if bridge_lr is None:
            return super().create_optimizer()
        if self.optimizer is not None:
            return self.optimizer
        bridge_lr = float(bridge_lr)
        if bridge_lr <= 0:
            raise ValueError("bridge_learning_rate must be positive")
        opt_model = (
            self.model_wrapped
            if getattr(self, "model_wrapped", None) is not None
            else self.model
        )
        decay_names = set(self.get_decay_parameter_names(opt_model))
        groups = []
        owned: set[int] = set()
        for bridge, decay, learning_rate in (
            (False, True, float(self.args.learning_rate)),
            (False, False, float(self.args.learning_rate)),
            (True, True, bridge_lr),
            (True, False, bridge_lr),
        ):
            parameters = []
            for name, parameter in opt_model.named_parameters():
                if not parameter.requires_grad:
                    continue
                if self._is_bridge_parameter(name) != bridge:
                    continue
                if (name in decay_names) != decay:
                    continue
                if id(parameter) in owned:
                    raise RuntimeError(f"Optimizer parameter is duplicated: {name}")
                owned.add(id(parameter))
                parameters.append(parameter)
            if parameters:
                groups.append(
                    {
                        "params": parameters,
                        "weight_decay": (
                            float(self.args.weight_decay) if decay else 0.0
                        ),
                        "lr": learning_rate,
                    }
                )
        expected = {
            id(parameter)
            for parameter in opt_model.parameters()
            if parameter.requires_grad
        }
        if owned != expected:
            raise RuntimeError("Trainable optimizer ownership is incomplete")
        if self.optimizer_cls_and_kwargs is not None:
            optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
        else:
            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
                self.args,
                opt_model,
            )
        optimizer_kwargs = dict(optimizer_kwargs)
        for key in ("params", "model", "optimizer_dict"):
            optimizer_kwargs.pop(key, None)
        self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
        return self.optimizer

    def _forward_joint_model(
        self,
        model,
        inputs: Mapping[str, object],
        generator_inputs: Mapping[str, object],
        *,
        auxiliary_context=None,
    ):
        generator_values = dict(generator_inputs)
        if auxiliary_context is not None:
            generator_values["video_token_capture"] = auxiliary_context.capture
        generator_values.update(video_fps=inputs.get("video_fps"), action_fps=inputs.get("action_fps"))
        generator_values.pop("text_emb", None)
        return_dict = generator_values.pop("return_dict", True)
        if return_dict is not True:
            raise ValueError("Unified requires return_dict=True")
        reasoner_request = self._reasoner_request(inputs)
        generator_request = JointVideoActionGeneratorRequest.from_mapping(
            generator_values
        )
        if not self._profile_enabled():
            return model(
                reasoner_request=reasoner_request,
                generator_request=generator_request,
            )
        self._profile_sync_cuda()
        reasoner_start = time.perf_counter()
        prefixes = model.prepare_reasoner_prefixes(reasoner_request)
        self._profile_sync_cuda()
        self._profile_note(
            "reasoner_bridge_time",
            time.perf_counter() - reasoner_start,
        )
        generator_start = time.perf_counter()
        output = model.forward_generator(
            generator_request,
            attention_prefixes=prefixes,
        )
        self._profile_sync_cuda()
        self._profile_note(
            "ltx_forward_time",
            time.perf_counter() - generator_start,
        )
        return output

    @staticmethod
    def _reasoner_request(inputs: Mapping[str, object]):
        return JointReasonerRequest(
            input_ids=inputs["reasoner_input_ids"],
            attention_mask=inputs["reasoner_attention_mask"],
            pixel_values=inputs["reasoner_pixel_values"],
            image_grid_thw=inputs["reasoner_image_grid_thw"],
            mm_token_type_ids=inputs.get("reasoner_mm_token_type_ids"),
        )

    def _prepare_joint_sampling_model_context(self, model_ref, batch: dict):
        return model_ref.prepare_reasoner_prefixes(self._reasoner_request(batch))

    def _forward_joint_sampling_model(
        self,
        model_ref,
        batch: dict,
        generator_inputs: dict,
        sampling_context,
    ):
        values = dict(generator_inputs)
        values.update(video_fps=batch.get("video_fps"), action_fps=batch.get("action_fps"))
        values.pop("text_emb", None)
        values.pop("return_dict", None)
        request = JointVideoActionGeneratorRequest.from_mapping(values)
        return model_ref.forward_generator(
            request,
            attention_prefixes=sampling_context,
        )

    def _init_training_state(self, max_steps, num_update_steps_per_epoch, num_train_epochs,
                             resume_from_checkpoint, trial):
        position = super()._init_training_state(
            max_steps, num_update_steps_per_epoch, num_train_epochs, resume_from_checkpoint, trial
        )
        self._rtc_prefix_training_batches = 0
        if resume_from_checkpoint is not None and self.args.rtc_enabled:
            from humaniom.contracts.artifacts import rtc_prefix_batches

            root = Path(resume_from_checkpoint)
            proof = json.loads((root / "config.json").read_bytes()).get("rtc_training")
            if proof != json.loads((root / "rtc_training_contract.json").read_bytes()):
                raise ValueError("RTC training records differ at resume")
            self._rtc_prefix_training_batches = rtc_prefix_batches(
                proof, probability=self.args.rtc_prefix_probability, minimum=self.args.rtc_min_prefix_steps,
                maximum=self.args.rtc_max_prefix_steps, step=self.state.global_step, require_trained=False,
            )
        return position

    def _save(self, output_dir: str | None = None, state_dict=None) -> None:
        target = str(output_dir or self.args.output_dir)
        rtc_contract = None
        if bool(getattr(self.args, "rtc_enabled", False)):
            from humaniom.models.components.diffusion.rtc import rtc_clean_action_timestep
            from humaniom.tasks.joint_vlm_video_action.components.rtc import rtc_training_contract

            uses_absolute_timesteps = (
                self._true_shared_base_sigma
                or self._share_video_action_timestep
                or self.action_scheduler._use_absolute_sigmas()
            )
            rtc_contract = rtc_training_contract(
                prefix_probability=self.args.rtc_prefix_probability,
                min_prefix_steps=self.args.rtc_min_prefix_steps,
                max_prefix_steps=self.args.rtc_max_prefix_steps,
                prefix_training_batches=getattr(self, "_rtc_prefix_training_batches", 0),
                optimizer_steps=int(self.state.global_step),
                clean_model_timestep=rtc_clean_action_timestep(
                    self.action_scheduler.num_train_timesteps,
                    uses_absolute_timesteps=uses_absolute_timesteps,
                ),
                uses_absolute_timesteps=uses_absolute_timesteps,
            )
            self._unwrap_model(self.model).config.rtc_training = rtc_contract
        super()._save(target, state_dict=state_dict)
        if getattr(self.args, "spatial_forcing", {}).get("enabled", False) and self.is_world_process_zero():
            (Path(target) / "spatial_forcing_contract.json").write_text(
                json.dumps(self._spatial_contract, indent=2) + "\n", encoding="utf-8",
            )
        if rtc_contract is not None and self.is_world_process_zero():
            (Path(target) / "rtc_training_contract.json").write_text(
                json.dumps(rtc_contract, indent=2) + "\n", encoding="utf-8"
            )
        bundle = getattr(self.model, "_unified_processor_bundle", None)
        if bundle is not None and self.is_world_process_zero():
            bundle.save_pretrained(Path(target))
        metadata = getattr(self, "checkpoint_metadata", None)
        if metadata is not None and self.is_world_process_zero():
            metadata.write(Path(target), self.state.global_step)


__all__ = ["StatelessReasonerJointTrainer"]
