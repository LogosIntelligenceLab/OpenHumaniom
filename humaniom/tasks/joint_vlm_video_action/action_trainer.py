from __future__ import annotations

import time

import torch
from transformers import Trainer

from humaniom.models.registry import get_model_provider
from humaniom.runtime.throughput import SyncStepIntervalCallback

from .batch import VideoActionBatchView
from .components.action_denorm import VideoActionDenormMixin
from .components.action_metrics import VideoActionMetricsMixin
from .components.batch_video import VideoActionBatchVideoMixin
from .components.checkpointing import VideoActionCheckpointingMixin
from .components.conditioning import VideoConditioningMixin
from .components.debug import VideoActionDebugMixin
from .components.encoding import VideoActionEncodingMixin
from .components.eval_actions import VideoActionEvalActionsMixin
from .components.eval_samples import VideoActionEvalSamplesMixin
from .components.evaluation import VideoEvaluationMixin
from .components.logging import TrainerLoggingMixin
from .components.loss_terms import VideoActionLossTermsMixin
from .components.optimization import TrainerOptimizationMixin
from .components.rtc import prepare_rtc_action_flow
from .components.runtime import VideoActionRuntimeMixin
from .components.sampling import VideoActionSamplingMixin
from .components.scheduling import VideoActionSchedulingMixin


class VideoActionTrainer(
    VideoActionCheckpointingMixin,
    VideoActionSchedulingMixin,
    VideoActionRuntimeMixin,
    VideoActionBatchVideoMixin,
    VideoActionEncodingMixin,
    VideoActionMetricsMixin,
    VideoActionLossTermsMixin,
    VideoActionSamplingMixin,
    VideoActionDenormMixin,
    VideoActionEvalActionsMixin,
    VideoActionEvalSamplesMixin,
    VideoActionDebugMixin,
    TrainerOptimizationMixin,
    TrainerLoggingMixin,
    VideoConditioningMixin,
    VideoEvaluationMixin,
    Trainer,
):
    """Shared video and action losses, sampling, and training lifecycle."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback(SyncStepIntervalCallback())
        family = get_model_provider(self.args.model_family)
        self.flow_scheduler = family.build_video_scheduler(self.args)
        self._log_sums: dict[str, float] = {}
        self._log_counts: dict[str, int] = {}
        self._profile_last_step_end: float | None = None
        self._profile_step_start: float | None = None
        self._profile_step_stats: dict[str, float] = {}
        self._profile_prev_global_step: int = -1
        self._tb_writer = None
        self._train_cfg_text_embedding_store = None
        self._train_cfg_uncond_text_embedding_cpu: torch.Tensor | None = None
        self._train_cfg_warned_zero_fallback = False
        self._maybe_cast_vae()
        self._maybe_cast_trainable_modules()
        self._init_action_schedulers()

    def autocast_smart_context_manager(self, cache_enabled=True):
        if getattr(self.args, "autocast_bf16_inputs", False) and self.args.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=cache_enabled)
        return super().autocast_smart_context_manager(cache_enabled=cache_enabled)

    def _compute_joint_loss(
        self,
        model,
        inputs: dict,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the joint video/action diffusion loss for one prepared batch.

        Required batch keys include `future_video`/encoded video inputs prepared
        by `_encode_joint_inputs` and `future_actions` shaped `[B, T_action,
        D_action]`. Optional keys such as `text_emb`, `robot_name`,
        `dataset_mlp_name` and state tensors are
        forwarded when present. The returned first tensor is the scalar loss
        used for backprop; the dict contains detached scalar tensors for logging
        plus timestep summaries.
        """
        batch_view = VideoActionBatchView.from_flat(inputs)
        model_ref = self._unwrap_model(model)
        (
            future_latents,
            future_latent_view_indices,
            future_cross_view_latent_indices,
            future_loss_mask,
        ) = self._encode_joint_inputs(model_ref, inputs)

        profile_enabled = self._profile_enabled()
        if profile_enabled:
            forward_start = time.perf_counter()

        batch_size = int(future_latents.shape[0])
        video_timestep, video_weight, action_timestep, action_weight, action_sigma = self._sample_training_timesteps(
            batch_size=batch_size,
            device=future_latents.device,
            video_sequence_length=(
                int(future_latents.shape[2])
                * int(future_latents.shape[3])
                * int(future_latents.shape[4])
            ),
        )
        action_model_timestep = self._action_model_timestep(action_timestep)
        text_emb, train_cfg_drop_ratio = self._apply_train_cfg_text_dropout(model_ref, inputs.get("text_emb"))
        video_noise = torch.randn_like(future_latents)
        cond_latents, cond_mask_latent = self._build_future_condition_latents(
            model_ref=model_ref,
            future_latents=future_latents,
            future_latent_view_indices=(
                future_cross_view_latent_indices
                if future_cross_view_latent_indices is not None
                else future_latent_view_indices
            ),
        )
        if self._true_shared_base_sigma:
            if self.shared_base_scheduler is None:
                raise RuntimeError("shared_base_scheduler is not initialized.")
            video_flow_scheduler = self.shared_base_scheduler
        else:
            video_flow_scheduler = self.video_scheduler
        prepared_video = self._loss_capability_port(
            "video_diffusion_training"
        ).prepare_video_flow(
            clean=future_latents,
            noise=video_noise,
            timestep=video_timestep,
            sample_weight=video_weight,
            scheduler=video_flow_scheduler,
            target_mode="scheduler",
        )
        future_noisy_latents = prepared_video.noisy
        video_target = prepared_video.target
        video_weight = prepared_video.sample_weight
        future_noisy_latents = self._apply_condition_latents(future_noisy_latents, cond_latents, cond_mask_latent)

        future_actions = batch_view.future_actions
        rtc_conditioning = None
        action_noise = torch.randn_like(future_actions)
        if self._true_shared_base_sigma:
            if self.shared_base_scheduler is None:
                raise RuntimeError("shared_base_scheduler is not initialized.")
            action_flow_scheduler = self.shared_base_scheduler
        else:
            action_flow_scheduler = self.action_scheduler
        prepared_action = self._loss_capability_port(
            "action_prediction"
        ).prepare_action_flow(
            clean=future_actions,
            noise=action_noise,
            timestep=action_timestep,
            sample_weight=action_weight,
            scheduler=action_flow_scheduler,
        )
        future_noisy_actions = prepared_action.noisy
        action_target = prepared_action.target
        if bool(getattr(model, "training", False)) and bool(getattr(self.args, "rtc_enabled", False)):
            from humaniom.models.components.diffusion.rtc import rtc_clean_action_timestep

            rtc_conditioning = prepare_rtc_action_flow(
                clean=future_actions,
                noisy=future_noisy_actions,
                model_timestep=action_model_timestep,
                validity_mask=self._build_action_validity_mask(future_actions, inputs),
                sample_valid=inputs.get("sample_valid"),
                prefix_probability=self.args.rtc_prefix_probability,
                min_prefix_steps=self.args.rtc_min_prefix_steps,
                max_prefix_steps=self.args.rtc_max_prefix_steps,
                clean_model_timestep=rtc_clean_action_timestep(
                    self.action_scheduler.num_train_timesteps,
                    uses_absolute_timesteps=(
                        self._true_shared_base_sigma
                        or self._share_video_action_timestep
                        or self.action_scheduler._use_absolute_sigmas()
                    ),
                ),
            )
            future_noisy_actions = rtc_conditioning.noisy
            action_model_timestep = rtc_conditioning.timestep
        generator_inputs = {
            "future_noisy_latents": future_noisy_latents,
            "future_timestep": video_timestep,
            "future_noisy_actions": future_noisy_actions,
            "action_timestep": action_model_timestep,
            "action_sigma": action_sigma,
            "text_emb": text_emb,
            "future_latent_view_indices": future_latent_view_indices,
            "future_cross_view_latent_indices": (
                future_cross_view_latent_indices
            ),
            "robot_names": inputs.get("robot_name"),
            "dataset_mlp_names": inputs.get("dataset_mlp_name"),
            "action_dim_mask": inputs.get("action_dim_mask"),
            "skip_action_branch": False,
            **self._state_forward_kwargs(model_ref, inputs),
            "return_dict": True,
        }
        auxiliary_context = self._prepare_auxiliary_forward(
            model_ref, inputs, generator_inputs, condition_mask=cond_mask_latent,
        )
        if auxiliary_context is None:
            outputs = self._forward_joint_model(model, inputs, generator_inputs)
        else:
            outputs = self._forward_joint_model(model, inputs, generator_inputs,
                auxiliary_context=auxiliary_context)

        if future_loss_mask is None:
            raw_future_loss_mask = torch.ones(
                (batch_size, int(future_latents.shape[2])),
                device=future_latents.device,
                dtype=future_latents.dtype,
            )
        else:
            raw_future_loss_mask = future_loss_mask.to(device=future_latents.device, dtype=future_latents.dtype)
        future_loss_mask = raw_future_loss_mask
        if cond_mask_latent is not None:
            future_loss_mask = future_loss_mask * (~cond_mask_latent).to(
                device=future_loss_mask.device,
                dtype=future_loss_mask.dtype,
            )
        video_mask = future_loss_mask[:, None, :, None, None]
        include_per_sample_eval = not bool(getattr(model, "training", False))
        target_video_loss = self._video_flow_loss(
            outputs.pred_video_flow,
            video_target,
            video_mask,
            video_weight,
            inputs.get("sample_valid"),
        )
        eval_per_sample_target_video_loss = (
            self._video_flow_per_sample_loss(
                outputs.pred_video_flow,
                video_target,
                video_mask,
                video_weight,
                inputs.get("sample_valid"),
            )
            if include_per_sample_eval
            else None
        )
        video_loss = target_video_loss

        action_terms = self._compute_action_loss_terms(
            pred_action_flow=outputs.pred_action_flow,
            action_target=action_target,
            action_weight=action_weight,
            inputs=inputs,
            action_sigma=action_sigma,
            include_per_sample_eval=include_per_sample_eval,
            action_loss_mask=(None if rtc_conditioning is None else rtc_conditioning.suffix_mask),
        )
        action_loss = action_terms["action_loss"]
        fm_group = {k: v for k, v in action_terms.items() if k.startswith("fm_loss_")}
        action_mode_group = {
            k: v
            for k, v in action_terms.items()
            if k.startswith(("fm_loss/", "action_loss/"))
        }
        action_bucket_group = {k: v for k, v in action_terms.items() if k.startswith("action_loss_by_timestep_bucket/")}

        weighted_video_loss = float(getattr(self.args, "video_loss_weight", 1.0)) * video_loss
        weighted_action_loss = float(getattr(self.args, "action_loss_weight", 1.0)) * action_loss
        total_loss = (
            weighted_video_loss
            + weighted_action_loss
        )
        auxiliary_metrics = {}
        if auxiliary_context is not None:
            auxiliary_loss, auxiliary_metrics = self._compute_auxiliary_loss(outputs, auxiliary_context)
            total_loss = total_loss + auxiliary_loss

        if profile_enabled:
            self._profile_sync_cuda(future_latents.device)
            self._profile_note("forward_time", time.perf_counter() - forward_start)

        loss_outputs = {
            "video_loss": video_loss.detach(),
            **auxiliary_metrics,
            "target_video_loss": target_video_loss.detach(),
            "action_loss": action_loss.detach(),
            "fm_loss": action_terms["fm_loss"].detach(),
            **fm_group,
            **action_mode_group,
            **action_bucket_group,
            "weighted_video_loss": weighted_video_loss.detach(),
            "weighted_action_loss": weighted_action_loss.detach(),
            "total_loss": total_loss.detach(),
            "video_timestep": video_timestep.detach().float().mean(),
            "action_timestep": action_timestep.detach().float().mean(),
            "action_model_timestep": action_model_timestep.detach().float().mean(),
            "train_cfg_drop_ratio": torch.tensor(train_cfg_drop_ratio, device=future_latents.device, dtype=torch.float32),
        }
        if rtc_conditioning is not None:
            lengths = rtc_conditioning.prefix_lengths
            loss_outputs["rtc_prefix_steps"] = lengths.float().mean().detach()
            loss_outputs["rtc_prefix_fraction"] = (lengths > 0).float().mean().detach()
            loss_outputs["rtc_synchronous_fraction"] = (lengths == 0).float().mean().detach()
            if bool((lengths > 0).any()):
                self._rtc_prefix_training_batches = getattr(self, "_rtc_prefix_training_batches", 0) + 1
        if eval_per_sample_target_video_loss is not None:
            eval_per_sample_action_loss = action_terms.get(
                "_eval_per_sample_action_loss",
                torch.zeros_like(eval_per_sample_target_video_loss),
            )
            loss_outputs["_eval_per_sample_loss"] = (
                float(getattr(self.args, "video_loss_weight", 1.0))
                * eval_per_sample_target_video_loss
                + float(getattr(self.args, "action_loss_weight", 1.0))
                * eval_per_sample_action_loss
            ).detach()
        return total_loss, loss_outputs

    def _prepare_auxiliary_forward(self, model_ref, inputs, generator_inputs, *, condition_mask):
        return None

    def _compute_auxiliary_loss(self, model_output, context):
        raise NotImplementedError("An auxiliary context requires its task-owned loss")

    def _forward_joint_model(self, model, inputs, generator_inputs, *, auxiliary_context=None):
        """Forward one standard video-action request.

        Composite task profiles override only this typed request boundary;
        the default path is the original direct family call.
        """

        del inputs
        if auxiliary_context is not None:
            raise ValueError("This task does not support auxiliary model requests")
        return model(**generator_inputs)

    def compute_loss(self, model, inputs, return_outputs: bool = False, num_items_in_batch=None):
        """Trainer loss entrypoint used by HuggingFace Trainer.

        Computes the joint loss, reduces per-rank log scalars, and
        stashes them for `log()`. The training batch remains dict-based with
        the `video_action_v2` schema; no dataset or checkpoint artifacts are
        written here. When `return_outputs=True`, returns the raw log tensor dict
        alongside the scalar loss for evaluation/prediction callers.
        """
        del num_items_in_batch
        loss, outputs = self._compute_joint_loss(model, inputs)
        if model.training:
            if getattr(self.args, "fail_on_nonfinite_loss", False) and not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            stash = {
                "target_video_loss": outputs.get("target_video_loss", outputs["video_loss"]),
                "total_loss": outputs["total_loss"],
                "video_timestep": outputs["video_timestep"],
                "action_timestep": outputs["action_timestep"],
                "action_model_timestep": outputs["action_model_timestep"],
                "train_cfg_drop_ratio": outputs["train_cfg_drop_ratio"],
            }
            stash["video_loss"] = outputs["video_loss"]
            stash["action_loss"] = outputs["action_loss"]
            stash["fm_loss"] = outputs["fm_loss"]
            stash["weighted_video_loss"] = outputs["weighted_video_loss"]
            stash["weighted_action_loss"] = outputs["weighted_action_loss"]
            for key, value in outputs.items():
                if key.startswith("rtc_"):
                    stash[key] = value
            for g in self._FM_LOSS_GROUPS:
                val = outputs.get(f"fm_loss_{g}")
                if val is not None:
                    stash[f"fm_loss_{g}"] = val
            for key, val in outputs.items():
                if val is not None and key.startswith(("fm_loss/", "action_loss/")):
                    stash[key] = val
            if bool(getattr(self.args, "log_action_timestep_buckets", False)):
                for bucket_name in ("high_noise", "mid_noise", "low_noise"):
                    val = outputs.get(f"action_loss_by_timestep_bucket/{bucket_name}")
                    if val is not None:
                        stash[f"action_loss_by_timestep_bucket/{bucket_name}"] = val
            for key, value in outputs.items():
                if key.startswith("spatial/"):
                    stash[key] = value
            self._stash_logs(**self._reduce_scalars_for_logging(stash))
        if return_outputs:
            return loss, outputs
        return loss

    def _prediction_loss_and_outputs(self, model, inputs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute one prepared eval batch and retain internal loss statistics."""

        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss, outputs = self._compute_joint_loss(model, inputs)
        return loss.detach(), outputs

    def prediction_step(self, model, inputs, prediction_loss_only: bool, ignore_keys=None):
        """Run an eval loss step without generated predictions.

        Inputs are prepared by Trainer, then passed through the same loss path
        as training under `torch.no_grad()`. The method returns `(loss, None,
        None)` because this trainer evaluates scalar losses and separate
        open-loop/sample artifacts instead of logits/labels.
        """
        del prediction_loss_only, ignore_keys
        loss, _ = self._prediction_loss_and_outputs(model, inputs)
        return loss, None, None

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        """Run numeric eval, sample artifact generation, and action open-loop eval.

        The base Trainer evaluation produces scalar metrics. Rank-aware helper
        methods may then write sample videos/actions under the run output
        directory and synchronize error payloads across distributed workers.
        `eval_openloop_strict` controls whether those auxiliary artifact
        failures raise or are logged as warnings.
        """
        strict_openloop = bool(getattr(self.args, "eval_openloop_strict", False))
        if bool(getattr(self.args, "eval_skip_numeric_metrics", False)):
            metrics: dict[str, float] = {}
            eval_only_payload = None
            try:
                self._prepare_model_for_eval_only()
                self._sample_and_save_eval_joint_samples()
            except Exception as exc:
                eval_only_payload = self._build_eval_error_payload("eval-only joint sample generation", exc)
            finally:
                self._sync_eval_error_payloads(
                    eval_only_payload,
                    raise_on_failure=bool(strict_openloop or getattr(self.args, "eval_only", False)),
                )
                if hasattr(self, "accelerator"):
                    self.accelerator.wait_for_everyone()
            return metrics

        metrics = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
        if hasattr(self, "accelerator"):
            self.accelerator.wait_for_everyone()

        sample_eval_payload = None
        try:
            self._sample_and_save_eval_joint_samples()
        except Exception as exc:
            sample_eval_payload = self._build_eval_error_payload("save eval joint samples", exc)
        finally:
            sample_eval_failed = self._sync_eval_error_payloads(
                sample_eval_payload,
                raise_on_failure=strict_openloop,
            )
            if hasattr(self, "accelerator"):
                self.accelerator.wait_for_everyone()

        action_eval_payload = None
        try:
            action_metrics = self._evaluate_generated_actions(metric_key_prefix)
            if action_metrics:
                metrics.update(action_metrics)
                self.log(action_metrics)
        except Exception as exc:
            action_eval_payload = self._build_eval_error_payload("evaluate generated actions", exc)
        finally:
            self._sync_eval_error_payloads(
                action_eval_payload,
                raise_on_failure=strict_openloop,
                warn_prefix="[eval][warn][after-sample-failure]" if sample_eval_failed else "[eval][warn]",
            )
            if hasattr(self, "accelerator"):
                self.accelerator.wait_for_everyone()
        return metrics
