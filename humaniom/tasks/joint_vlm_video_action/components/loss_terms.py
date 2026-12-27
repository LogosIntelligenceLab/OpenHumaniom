"""Tensor reductions for joint video-action training."""

from __future__ import annotations

from dataclasses import replace
import math
import torch

from humaniom.models.capabilities import StructuredLossTerm


class VideoActionLossTermsMixin:
    """Mixin for video/action flow losses and auxiliary action log terms."""

    def _loss_capability_port(self, capability: str):
        registry = self.model._capability_registry
        return registry.port(capability)

    @classmethod
    def _reduce_structured_term(
        cls,
        term: StructuredLossTerm,
        *,
        sample_valid=None,
    ) -> dict[str, torch.Tensor]:
        """Apply the task-owned fixed physical-batch flow reduction."""

        if term.normalization_version != "fixed_physical_batch_v1":
            raise ValueError(
                "Unsupported structured term normalization contract: "
                f"{term.normalization_version!r}"
            )
        batch_size = int(term.target.shape[0])
        physical_mask = term.mask.to(
            device=term.target.device,
            dtype=torch.float32,
        )
        try:
            expanded_mask = physical_mask.expand_as(term.target)
        except RuntimeError as exc:
            raise ValueError(
                "Structured loss mask must be broadcastable to target, got "
                f"mask={tuple(physical_mask.shape)} "
                f"target={tuple(term.target.shape)}"
            ) from exc
        valid = cls._sample_valid_mask(
            sample_valid,
            batch_size=batch_size,
            device=term.target.device,
        )
        row_shape = (batch_size,) + (1,) * (term.target.ndim - 1)
        contribution_mask = expanded_mask * valid.reshape(row_shape).to(
            dtype=expanded_mask.dtype
        )
        raw_sqerr = (
            term.prediction.float() - term.target.float()
        ).square()
        denominator = expanded_mask.sum().clamp_min(1.0)
        unweighted = (raw_sqerr * contribution_mask).sum() / denominator
        weight_mean = cls._valid_scheduler_weight_mean(
            term.sample_weight,
            sample_valid,
            batch_size=batch_size,
        )
        return {
            "loss": unweighted * weight_mean,
            "unweighted_loss": unweighted,
            "raw_sqerr": raw_sqerr,
            "contribution_mask": contribution_mask,
            "denominator": denominator,
        }

    @staticmethod
    def _scheduler_weight_per_sample(
        weight: torch.Tensor,
        *,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return one scheduler weight per sample without changing reduction policy."""

        weight_f = torch.as_tensor(weight, device=device, dtype=torch.float32)
        if weight_f.ndim == 0:
            return weight_f.expand(int(batch_size))
        if int(weight_f.shape[0]) != int(batch_size):
            return weight_f.mean().expand(int(batch_size))
        return weight_f.reshape(int(batch_size), -1).mean(dim=1)

    @classmethod
    def _per_sample_masked_flow_loss(
        cls,
        raw_sqerr: torch.Tensor,
        validity_mask: torch.Tensor,
        scheduler_weight: torch.Tensor,
        sample_valid=None,
    ) -> torch.Tensor:
        """Return independently normalized per-sample losses for eval metrics.

        This reduction is intentionally separate from the scalar training loss.
        Training keeps its fixed physical-batch denominator, while numeric eval
        needs a padding-independent value for every real sample. Each sample is
        therefore normalized by its own action/video mask before its own
        scheduler weight is applied. Concat-tail slots are zeroed here and are
        also excluded by the DatasetPlan metric accumulator.
        """

        batch_size = int(raw_sqerr.shape[0])
        mask = validity_mask.to(device=raw_sqerr.device, dtype=torch.float32)
        try:
            expanded_mask = mask.expand_as(raw_sqerr)
        except RuntimeError as exc:
            raise ValueError(
                "validity_mask must be broadcastable to raw_sqerr, got "
                f"mask={tuple(mask.shape)} raw_sqerr={tuple(raw_sqerr.shape)}"
            ) from exc
        numerator = (raw_sqerr.float() * expanded_mask).reshape(batch_size, -1).sum(dim=1)
        denominator = expanded_mask.reshape(batch_size, -1).sum(dim=1).clamp_min(1.0)
        per_sample = numerator / denominator
        per_sample = per_sample * cls._scheduler_weight_per_sample(
            scheduler_weight,
            batch_size=batch_size,
            device=raw_sqerr.device,
        )
        valid = cls._sample_valid_mask(
            sample_valid,
            batch_size=batch_size,
            device=raw_sqerr.device,
        )
        return per_sample * valid.to(dtype=per_sample.dtype)

    @staticmethod
    def _sample_valid_mask(
        sample_valid,
        *,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if sample_valid is None:
            return torch.ones((int(batch_size),), device=device, dtype=torch.bool)
        mask = torch.as_tensor(sample_valid, device=device, dtype=torch.bool).reshape(-1)
        if int(mask.numel()) != int(batch_size):
            raise ValueError(
                f"sample_valid must have shape [B], got {tuple(mask.shape)} for batch_size={batch_size}"
            )
        return mask

    @classmethod
    def _valid_scheduler_weight_mean(
        cls,
        weight: torch.Tensor,
        sample_valid,
        *,
        batch_size: int,
    ) -> torch.Tensor:
        weight_f = weight.float()
        if weight_f.ndim == 0:
            return weight_f
        if int(weight_f.shape[0]) != int(batch_size):
            return weight_f.mean()
        per_sample = weight_f.reshape(int(batch_size), -1).mean(dim=1)
        valid = cls._sample_valid_mask(
            sample_valid,
            batch_size=batch_size,
            device=per_sample.device,
        )
        masked_sum = per_sample.masked_fill(~valid, 0.0).sum()
        valid_count = valid.sum().clamp_min(1)
        return masked_sum / valid_count

    def _video_flow_loss(
        self,
        pred_video_flow: torch.Tensor,
        video_target: torch.Tensor,
        video_mask: torch.Tensor,
        video_weight: torch.Tensor,
        sample_valid=None,
    ) -> torch.Tensor:
        """Reduce video flow MSE over valid latent frames.

        Video tensors are latent `[B,C,T,H,W]`. `video_mask` is broadcastable to
        that layout and marks frames/elements that should contribute to loss.
        `video_weight` is the scheduler weight and is averaged over the batch.
        """
        term = self._loss_capability_port(
            "video_diffusion_training"
        ).video_term(
            prediction=pred_video_flow,
            target=video_target,
            mask=video_mask,
            sample_weight=video_weight,
        )
        return self._reduce_structured_term(
            term,
            sample_valid=sample_valid,
        )["loss"]

    @classmethod
    def _video_flow_per_sample_loss(
        cls,
        pred_video_flow: torch.Tensor,
        video_target: torch.Tensor,
        video_mask: torch.Tensor,
        video_weight: torch.Tensor,
        sample_valid=None,
    ) -> torch.Tensor:
        """Return video flow loss per real sample for DatasetPlan eval."""

        raw_sqerr = (pred_video_flow.float() - video_target.float()).square()
        return cls._per_sample_masked_flow_loss(
            raw_sqerr,
            video_mask,
            video_weight,
            sample_valid,
        )

    @staticmethod
    def _build_action_validity_mask(action_target: torch.Tensor, inputs: dict) -> torch.Tensor:
        """Build `[B,T,D]` action validity mask from pad and action-dim masks."""
        action_mask = torch.ones_like(action_target, dtype=action_target.dtype)
        future_action_is_pad = inputs.get("future_action_is_pad")
        if future_action_is_pad is not None:
            action_mask = action_mask * (~future_action_is_pad.bool())[:, :, None].to(dtype=action_mask.dtype)
        action_dim_mask = inputs.get("action_dim_mask")
        if action_dim_mask is not None:
            action_mask = action_mask * action_dim_mask.bool()[:, None, :].to(dtype=action_mask.dtype)
        component = inputs.get("future_action_component_mask")
        if component is not None:
            if component.shape != action_target.shape:
                raise ValueError("future_action_component_mask must match action target [B,T,D]")
            action_mask = action_mask * component.bool().to(device=action_mask.device, dtype=action_mask.dtype)
        return action_mask

    def _compute_action_loss_terms(
        self,
        *,
        pred_action_flow: torch.Tensor,
        action_target: torch.Tensor,
        action_weight: torch.Tensor,
        inputs: dict,
        action_sigma: torch.Tensor,
        include_per_sample_eval: bool = False,
        action_loss_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return action loss tensors and auxiliary log terms.

        `pred_action_flow` and `action_target` are `[B,T,D]`; pad and action
        dimension masks come from the batch. Returned keys include
        `action_loss`, `fm_loss`, `action_mask`, `action_sqerr`, `action_denom`,
        optional timestep-bucket metrics, and semantic group metrics.
        """
        action_validity_mask = self._build_action_validity_mask(action_target, inputs).float()
        if action_loss_mask is not None:
            if action_loss_mask.shape != action_target.shape[:2] + (1,):
                raise ValueError("action_loss_mask must have shape [B,T,1]")
            action_validity_mask = action_validity_mask * action_loss_mask.to(
                device=action_target.device, dtype=action_validity_mask.dtype
            )
        term = self._loss_capability_port(
            "action_prediction"
        ).action_term(
            prediction=pred_action_flow,
            target=action_target,
            mask=action_validity_mask,
            sample_weight=action_weight,
            diagnostics={"action_sigma": action_sigma},
        )
        sample_valid = self._sample_valid_mask(
            inputs.get("sample_valid"),
            batch_size=int(action_target.shape[0]),
            device=action_target.device,
        )
        from humaniom.contracts.hand_joints import ACTION_LAYOUT as HAND_JOINT_LAYOUT
        from humaniom.contracts.hand_joints import HUMANIOM_ACTION_LAYOUT
        from humaniom.contracts.action import hand_joint_groups
        declared_layout = getattr(self.args, 'action_layout', None)
        split_hand_joints = declared_layout in (HAND_JOINT_LAYOUT, HUMANIOM_ACTION_LAYOUT)
        joint_reduction = None
        if split_hand_joints:
            if action_target.shape[-1] != 289:
                raise ValueError('Native hand joint loss requires its exact 289D layout')
            joint_weight = float(self.args.hand_joint_loss_weight)
            if not math.isfinite(joint_weight) or joint_weight < 0:
                raise ValueError('hand_joint_loss_weight must be finite and nonnegative')
            geometry, joints = (torch.tensor(indices, device=action_target.device)
                                for indices in hand_joint_groups(declared_layout))
            joint_validity = action_validity_mask.index_select(-1, joints)
            joint_term = replace(term, prediction=term.prediction.index_select(-1, joints),
                                 target=term.target.index_select(-1, joints), mask=joint_validity)
            joint_reduction = self._reduce_structured_term(joint_term,sample_valid=inputs.get('sample_valid'))
            action_validity_mask = action_validity_mask.index_select(-1, geometry)
            term = replace(term, prediction=term.prediction.index_select(-1, geometry),
                           target=term.target.index_select(-1, geometry), mask=action_validity_mask)
        reduction = self._reduce_structured_term(
            term,
            sample_valid=inputs.get("sample_valid"),
        )
        action_raw_sqerr = reduction["raw_sqerr"]
        action_mask_f = reduction["contribution_mask"]
        action_sqerr = action_raw_sqerr * action_mask_f
        action_denom = reduction["denominator"]
        fm_loss = reduction["unweighted_loss"]
        action_loss = reduction["loss"]

        if joint_reduction is not None:
            fm_loss = fm_loss + joint_weight * joint_reduction['unweighted_loss']
            action_loss = action_loss + joint_weight * joint_reduction['loss']

        terms = {
            "action_loss": action_loss,
            "fm_loss": fm_loss,
            "action_mask": action_mask_f,
            "action_sqerr": action_sqerr,
            "action_denom": action_denom,
        }
        if joint_reduction is not None:
            # Diagnostics retain the external layout; each objective reduces its own group.
            joint_mask = joint_reduction['contribution_mask']
            terms['action_mask'] = action_mask_f.new_zeros(action_target.shape).index_copy(
                -1, geometry, action_mask_f).index_copy(-1, joints, joint_mask)
            terms['action_sqerr'] = action_sqerr.new_zeros(action_target.shape).index_copy(
                -1, geometry, action_sqerr).index_copy(-1, joints, joint_reduction['raw_sqerr'] * joint_mask)
            terms.update({'fm_loss/hand_joint': joint_reduction['unweighted_loss'].detach(),
                          'action_loss/hand_joint': (joint_weight*joint_reduction['loss']).detach()})
        if include_per_sample_eval:
            if joint_reduction is not None:
                terms['_eval_per_sample_action_loss'] = (
                    self._per_sample_masked_flow_loss(action_raw_sqerr,action_validity_mask,
                        action_weight,inputs.get('sample_valid')) + joint_weight *
                    self._per_sample_masked_flow_loss(joint_reduction['raw_sqerr'],joint_validity,
                        action_weight,inputs.get('sample_valid'))).detach()
            else:
                terms["_eval_per_sample_action_loss"] = self._per_sample_masked_flow_loss(
                    action_raw_sqerr,
                    action_validity_mask,
                    action_weight,
                    inputs.get("sample_valid"),
                ).detach()
        if bool(getattr(self.args, "log_action_timestep_buckets", False)):
            sigma_for_bucket = action_sigma.to(device=action_target.device, dtype=torch.float32)
            if sigma_for_bucket.ndim == 1:
                sigma_for_bucket = sigma_for_bucket[:, None].expand(int(action_target.shape[0]), int(action_target.shape[1]))
            else:
                sigma_for_bucket = sigma_for_bucket.reshape(int(action_target.shape[0]), -1)
                if int(sigma_for_bucket.shape[1]) == 1:
                    sigma_for_bucket = sigma_for_bucket.expand(int(action_target.shape[0]), int(action_target.shape[1]))
                elif int(sigma_for_bucket.shape[1]) != int(action_target.shape[1]):
                    sigma_for_bucket = sigma_for_bucket.mean(dim=1, keepdim=True).expand(
                        int(action_target.shape[0]),
                        int(action_target.shape[1]),
                    )
            sigma_min = float(getattr(self.args, "action_sigma_min", 0.0) or 0.0)
            sigma_max = float(getattr(self.args, "action_sigma_max", 1.0) or 1.0)
            sigma_norm = ((sigma_for_bucket - sigma_min) / max(sigma_max - sigma_min, 1e-8)).clamp(0.0, 1.0)
            buckets = {
                "low_noise": sigma_norm < (1.0 / 3.0),
                "mid_noise": (sigma_norm >= (1.0 / 3.0)) & (sigma_norm < (2.0 / 3.0)),
                "high_noise": sigma_norm >= (2.0 / 3.0),
            }
            for bucket_name, bucket_mask in buckets.items():
                bucket_weight = action_mask_f * bucket_mask[:, :, None].to(dtype=action_mask_f.dtype)
                bucket_denom = bucket_weight.sum()
                if joint_reduction is not None:
                    joint_bucket_weight = joint_mask * bucket_mask[:, :, None].to(dtype=joint_mask.dtype)
                    bucket_denom = bucket_denom + joint_bucket_weight.sum()
                if float(bucket_denom.detach().item()) > 0:
                    value = (action_raw_sqerr * bucket_weight).sum() / bucket_weight.sum().clamp_min(1.0)
                    if joint_reduction is not None:
                        value = value + joint_weight * (joint_reduction['raw_sqerr'] * joint_bucket_weight).sum() / joint_bucket_weight.sum().clamp_min(1.0)
                    terms[f"action_loss_by_timestep_bucket/{bucket_name}"] = value.detach()
        dim_mask = inputs.get('action_dim_mask')
        if split_hand_joints and dim_mask is not None:
            dim_mask = dim_mask.index_select(-1, geometry)
        fm_group = self._decompose_action_loss_by_group(
            action_raw_sqerr,
            action_mask_f,
            dim_mask,
            inputs.get("action_format"),
        )
        terms.update(fm_group)
        terms.update(
            self._decompose_action_loss_by_training_mode(
                action_raw_sqerr=action_raw_sqerr,
                action_validity_mask=action_validity_mask,
                action_weight=action_weight,
                sample_valid=sample_valid,
            )
        )
        return terms

    @classmethod
    def _decompose_action_loss_by_training_mode(
        cls,
        *,
        action_raw_sqerr: torch.Tensor,
        action_validity_mask: torch.Tensor,
        action_weight: torch.Tensor,
        sample_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Report detached video-action diagnostics over valid samples."""
        rows = sample_valid.to(device=action_raw_sqerr.device, dtype=torch.bool)
        if not bool(rows.any().item()):
            return {}
        mask = action_validity_mask * rows[:, None, None].to(dtype=action_validity_mask.dtype)
        denom = mask.sum()
        if float(denom.item()) <= 0:
            return {}
        scheduler_weight = cls._scheduler_weight_per_sample(
            action_weight,
            batch_size=int(action_raw_sqerr.shape[0]),
            device=action_raw_sqerr.device,
        )
        fm_value = (action_raw_sqerr * mask).sum() / denom
        mean_weight = scheduler_weight.masked_select(rows).mean()
        return {
            "fm_loss/video_action": fm_value.detach(),
            "action_loss/video_action": (fm_value * mean_weight).detach(),
        }
