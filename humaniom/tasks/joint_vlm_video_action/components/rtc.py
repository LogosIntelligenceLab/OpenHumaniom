"""Training-only clean action prefixes for real-time chunk continuation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from humaniom.contracts.artifacts import rtc_training_contract


@dataclass(frozen=True)
class RTCActionConditioning:
    noisy: torch.Tensor
    timestep: torch.Tensor
    suffix_mask: torch.Tensor
    prefix_lengths: torch.Tensor


def prepare_rtc_action_flow(
    *,
    clean: torch.Tensor,
    noisy: torch.Tensor,
    model_timestep: torch.Tensor,
    validity_mask: torch.Tensor,
    sample_valid: torch.Tensor | None,
    prefix_probability: float,
    min_prefix_steps: int,
    max_prefix_steps: int,
    clean_model_timestep: float,
) -> RTCActionConditioning:
    """Keep sampled valid prefixes clean and supervise only valid suffixes.

    Sampling is per physical batch row. A prefix must be contiguous from the
    first action and leave at least one valid action in that initial run.
    Short, inactive, and physical-padding rows receive a zero-length prefix.
    The caller retains the ordinary scheduler target and sample weights.
    """

    if clean.ndim != 3 or noisy.shape != clean.shape:
        raise ValueError("RTC clean/noisy actions must have matching [B,T,D] shapes")
    if validity_mask.shape != clean.shape:
        raise ValueError("RTC validity mask must match actions [B,T,D]")
    batch_size, steps, _ = clean.shape
    if tuple(model_timestep.shape) != (batch_size,):
        raise ValueError("RTC expects one sampled model timestep per batch row")
    if not 0.0 < float(prefix_probability) <= 1.0:
        raise ValueError("RTC prefix_probability must be in (0, 1]")
    if not 1 <= int(min_prefix_steps) <= int(max_prefix_steps):
        raise ValueError("RTC prefix bounds must satisfy 1 <= min <= max")
    valid_steps = validity_mask.bool().any(dim=-1)
    if sample_valid is not None:
        sample_valid = torch.as_tensor(sample_valid, device=clean.device, dtype=torch.bool)
        if tuple(sample_valid.shape) != (batch_size,):
            raise ValueError("RTC sample_valid must have shape [B]")
        valid_steps = valid_steps & sample_valid[:, None]
    leading_valid = valid_steps.long().cumprod(dim=1).sum(dim=1)
    upper = (leading_valid - 1).clamp(min=0, max=int(max_prefix_steps))
    eligible = upper >= int(min_prefix_steps)
    selected = torch.rand((batch_size,), device=clean.device) < float(prefix_probability)
    width = (upper - int(min_prefix_steps) + 1).clamp_min(1)
    lengths = int(min_prefix_steps) + (
        torch.rand((batch_size,), device=clean.device) * width
    ).long()
    lengths = torch.where(eligible & selected, lengths, torch.zeros_like(lengths))
    prefix_mask = torch.arange(steps, device=clean.device)[None, :] < lengths[:, None]
    timestep = model_timestep[:, None].expand(batch_size, steps).clone()
    timestep = timestep.masked_fill(prefix_mask, float(clean_model_timestep))
    return RTCActionConditioning(
        noisy=torch.where(prefix_mask[:, :, None], clean, noisy),
        timestep=timestep,
        suffix_mask=(~prefix_mask)[:, :, None],
        prefix_lengths=lengths,
    )


__all__ = ["RTCActionConditioning", "prepare_rtc_action_flow", "rtc_training_contract"]
