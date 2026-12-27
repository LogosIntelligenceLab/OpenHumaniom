"""Masked current-state encoding for LTX conditioning."""

from __future__ import annotations

import torch
from torch import nn


def build_state_conditioning_module(config, *, output_dim: int | None = None) -> nn.Module | None:
    if not config.state_input_enabled:
        return None
    return nn.Sequential(
        nn.Linear(2 * int(config.state_dim), int(config.action_hidden_size)),
        nn.SiLU(),
        nn.Linear(int(config.action_hidden_size),
                  int(config.transformer_caption_channels) if output_dim is None else output_dim),
    )


def append_state_context(
    owner, text: torch.Tensor, text_mask: torch.Tensor, *,
    state: torch.Tensor | None, state_dim_mask: torch.Tensor | None,
    state_token_mask: torch.Tensor | None, has_state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode only observed dimensions; missing rows remain invisible to attention."""
    if owner.state_to_text is None:
        return text, text_mask
    tokens, token_mask = encode_state(
        owner, text, owner.state_to_text, state=state, state_dim_mask=state_dim_mask,
        state_token_mask=state_token_mask, has_state=has_state)
    return torch.cat([text, tokens], dim=1), torch.cat([text_mask, token_mask], dim=1)


def encode_state(owner, reference, module, *, state, state_dim_mask,
                 state_token_mask, has_state, retain_missing_token=False):
    """Keep observed values and dimension validity together in one state token."""
    batch = reference.shape[0]
    shape = (batch, int(owner.config.state_horizon), int(owner.config.state_dim))
    values = torch.zeros(shape, device=reference.device, dtype=reference.dtype) if state is None else state.to(device=reference.device)
    if tuple(values.shape) != shape:
        raise ValueError(f"LTX state must have shape {shape}, got {tuple(values.shape)}")
    dim_mask = torch.ones(shape, dtype=torch.bool, device=reference.device)
    if state_dim_mask is not None:
        dim_mask = state_dim_mask.to(device=reference.device, dtype=torch.bool)
        if tuple(dim_mask.shape) != shape:
            raise ValueError("LTX state_dim_mask must match state shape")
    token_mask = dim_mask.any(-1)
    if state_token_mask is not None:
        if tuple(state_token_mask.shape) != shape[:2]:
            raise ValueError("LTX state_token_mask must match [B,T_state]")
        token_mask = token_mask & state_token_mask.to(device=reference.device, dtype=torch.bool)
    if has_state is not None:
        if tuple(has_state.shape) != (batch,):
            raise ValueError("LTX has_state must have shape [B]")
        token_mask = token_mask & has_state.to(device=reference.device, dtype=torch.bool)[:, None]
    if state is None:
        token_mask = torch.zeros_like(token_mask)
    observed = dim_mask & token_mask[..., None]
    values = values.masked_fill(~observed, 0)
    if not bool(torch.isfinite(values).all()):
        raise ValueError("LTX state has non-finite observed values")
    features = torch.cat([values, observed.to(values.dtype)], dim=-1)
    tokens = module(features.to(module[0].weight.dtype)).to(reference.dtype)
    if not retain_missing_token:
        tokens = tokens.masked_fill(~token_mask[..., None], 0)
    return tokens, token_mask
