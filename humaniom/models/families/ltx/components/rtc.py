"""Clean committed-action conditioning in the LTX action schedule coordinates."""

from __future__ import annotations

import torch
from humaniom.models.components.diffusion.rtc import rtc_clean_action_timestep


CommittedActionPrefix = tuple[torch.Tensor, torch.Tensor]


def prepare_committed_action_prefix(
    reference: torch.Tensor,
    committed_action_prefix: torch.Tensor | None,
    committed_action_prefix_lengths: torch.Tensor | None = None,
) -> CommittedActionPrefix | None:
    """Validate clean model-coordinate actions [B,P,D] against [B,H,D].

    Integer lengths [B] may vary from zero to min(P,H-1). Missing lengths mean
    P committed rows for every sample. The returned values preserve gradients,
    use reference dtype/device, and are padded to H; the bool mask is [B,H].
    No input is mutated. An absent or all-zero prefix returns None so the old
    scalar-time path and random-number consumption remain unchanged.
    """
    if committed_action_prefix is None:
        if committed_action_prefix_lengths is not None:
            raise ValueError("committed_action_prefix_lengths requires committed_action_prefix")
        return None
    if not isinstance(reference, torch.Tensor) or reference.ndim != 3:
        raise ValueError("RTC reference actions must be [B,H,D]")
    prefix = committed_action_prefix
    batch, horizon, width = reference.shape
    if (not isinstance(prefix, torch.Tensor) or prefix.ndim != 3
            or prefix.shape[0] != batch or prefix.shape[2] != width
            or prefix.shape[1] > horizon or not prefix.is_floating_point()):
        raise ValueError("committed_action_prefix must be floating [B,P,D] with P <= H")
    if not bool(torch.isfinite(prefix).all()):
        raise ValueError("committed_action_prefix must contain finite clean model-coordinate actions")
    prefix_steps = int(prefix.shape[1])
    if committed_action_prefix_lengths is None:
        lengths = torch.full((batch,), prefix_steps, device=reference.device, dtype=torch.long)
    else:
        lengths = committed_action_prefix_lengths
        integer_dtypes = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
        if (not isinstance(lengths, torch.Tensor) or lengths.shape != (batch,)
                or lengths.dtype not in integer_dtypes):
            raise ValueError("committed_action_prefix_lengths must be integer [B]")
        lengths = lengths.to(device=reference.device, dtype=torch.long)
    if bool(((lengths < 0) | (lengths > min(prefix_steps, horizon - 1))).any()):
        raise ValueError("committed_action_prefix_lengths must be in [0,min(P,H-1)]")
    if not bool(lengths.any()):
        return None
    values = prefix.to(device=reference.device, dtype=reference.dtype)
    if prefix_steps < horizon:
        values = torch.nn.functional.pad(values, (0, 0, 0, horizon - prefix_steps))
    mask = torch.arange(horizon, device=reference.device)[None] < lengths[:, None]
    return values, mask


def condition_actions_on_committed_prefix(
    actions: torch.Tensor,
    action_timestep: torch.Tensor,
    prefix: CommittedActionPrefix | None,
    *,
    clean_timestep: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clamp clean rows and their embedded time; preserve uncommitted rows.

    Actions are [B,H,D], time is [B], [B,1] or [B,H]. A nonempty prefix expands
    time to [B,H]. With no prefix the exact original tensor objects are returned.
    """
    if prefix is None:
        return actions, action_timestep
    values, mask = prefix
    batch, horizon, _ = actions.shape
    if action_timestep.shape == (batch,):
        action_timestep = action_timestep[:, None].expand(batch, horizon)
    elif action_timestep.shape == (batch, 1):
        action_timestep = action_timestep.expand(batch, horizon)
    elif action_timestep.shape != (batch, horizon):
        raise ValueError("RTC action_timestep must be [B], [B,1] or [B,H]")
    return (
        torch.where(mask[:, :, None], values, actions),
        torch.where(mask, torch.full_like(action_timestep, clean_timestep), action_timestep),
    )
