"""LTX MoT action block with independent action attention projections."""

from __future__ import annotations

import torch
from torch import nn

from humaniom.models.families.ltx.action.projections import (
    initialize_partial_identity,
)
from humaniom.models.families.ltx.components.transformer import (
    LTXRMSNorm,
    LTXVideoTransformerBlock,
)
from humaniom.models.families.ltx.variants.moe.block import (
    LTXMoEActionBlock,
)


def _copy_linear(
    target: nn.Linear,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> None:
    """Copy a composed linear projection with strict shape checks."""

    if tuple(target.weight.shape) != tuple(weight.shape):
        raise ValueError(
            "LTX MoT projection weight shape mismatch: "
            f"target={tuple(target.weight.shape)}, source={tuple(weight.shape)}"
        )
    if (target.bias is None) != (bias is None):
        raise ValueError("LTX MoT projection bias ownership mismatch")
    with torch.no_grad():
        target.weight.copy_(weight.to(target.weight))
        if target.bias is not None and bias is not None:
            target.bias.copy_(bias.to(target.bias))


def _bridge_weight(
    bridge: nn.Module | None,
    *,
    out_features: int,
    in_features: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a linear bridge weight or an explicit identity matrix."""

    if bridge is None or isinstance(bridge, nn.Identity):
        weight = torch.zeros(
            int(out_features),
            int(in_features),
            device=device,
            dtype=torch.float32,
        )
        diagonal = min(int(out_features), int(in_features))
        weight[:diagonal, :diagonal].copy_(
            torch.eye(diagonal, device=device, dtype=torch.float32)
        )
        return weight
    if not isinstance(bridge, nn.Linear):
        raise TypeError(
            "LTX attention bridge must be Linear, Identity, or None"
        )
    expected = (int(out_features), int(in_features))
    if tuple(bridge.weight.shape) != expected:
        raise ValueError(
            "LTX attention bridge shape mismatch: "
            f"expected={expected}, actual={tuple(bridge.weight.shape)}"
        )
    if bridge.bias is not None:
        raise ValueError("LTX action attention bridges must be bias-free")
    return bridge.weight.detach().to(device=device, dtype=torch.float32)


def _attention_core(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    attention_mask: torch.Tensor | None = None,
    attention_backend: str = "sdpa",
) -> torch.Tensor:
    """Run LTX attention without the paired video output projection."""

    query = query.unflatten(2, (int(heads), int(head_dim))).transpose(1, 2)
    key = key.unflatten(2, (int(heads), int(head_dim))).transpose(1, 2)
    value = value.unflatten(2, (int(heads), int(head_dim))).transpose(1, 2)
    from humaniom.models.families.ltx.components.attention import scaled_attention
    output = scaled_attention(
        query,
        key,
        value,
        attention_mask=attention_mask,
        backend=attention_backend,
    )
    return output.transpose(1, 2).flatten(2, 3).to(dtype=query.dtype)


class LTXMoTActionBlock(LTXMoEActionBlock):
    """Action transformer with independent Q/K/V/O and directional video K/V."""

    def __init__(
        self,
        *,
        action_hidden_size: int,
        video_hidden_size: int,
        mlp_ratio: float,
        eps: float = 1e-6,
        action_q_bias: bool = True,
        action_k_bias: bool = True,
        action_v_bias: bool = True,
        action_o_bias: bool = True,
        detach_video_kv: bool = False,
    ) -> None:
        super().__init__(
            action_hidden_size=action_hidden_size,
            video_hidden_size=video_hidden_size,
            mlp_ratio=mlp_ratio,
            eps=eps,
        )
        self.action_attn_in = None
        self.action_attn_out = None
        self.action_q = nn.Linear(
            self.action_hidden_size,
            self.video_hidden_size,
            bias=bool(action_q_bias),
        )
        self.action_k = nn.Linear(
            self.action_hidden_size,
            self.video_hidden_size,
            bias=bool(action_k_bias),
        )
        self.action_v = nn.Linear(
            self.action_hidden_size,
            self.video_hidden_size,
            bias=bool(action_v_bias),
        )
        self.action_o = nn.Linear(
            self.video_hidden_size,
            self.action_hidden_size,
            bias=bool(action_o_bias),
        )
        self.action_norm_q = LTXRMSNorm(
            self.video_hidden_size,
            eps=1e-5,
            elementwise_affine=True,
        )
        self.action_norm_k = LTXRMSNorm(
            self.video_hidden_size,
            eps=1e-5,
            elementwise_affine=True,
        )
        self.detach_video_kv = bool(detach_video_kv)
        self.reset_mot_attention_parameters()

    def reset_mot_attention_parameters(self) -> None:
        """Initialize every independent attention projection as a bridge."""

        initialize_partial_identity(self.action_q)
        initialize_partial_identity(self.action_k)
        initialize_partial_identity(self.action_v)
        initialize_partial_identity(self.action_o)

    def set_detach_video_kv(self, enabled: bool) -> None:
        """Set whether action loss gradients stop at current-video K/V."""

        self.detach_video_kv = bool(enabled)

    def initialize_attention_from_moe_modules(
        self,
        *,
        video_attention: nn.Module,
        action_attn_in: nn.Module | None,
        action_attn_out: nn.Module | None,
    ) -> None:
        """Compose shared MoE projections into independent MoT projections."""

        device = self.action_q.weight.device
        action_in = _bridge_weight(
            action_attn_in,
            out_features=self.video_hidden_size,
            in_features=self.action_hidden_size,
            device=device,
        )
        action_out = _bridge_weight(
            action_attn_out,
            out_features=self.action_hidden_size,
            in_features=self.video_hidden_size,
            device=device,
        )
        for target, source in (
            (self.action_q, video_attention.to_q),
            (self.action_k, video_attention.to_k),
            (self.action_v, video_attention.to_v),
        ):
            source_weight = source.weight.detach().to(
                device=device,
                dtype=torch.float32,
            )
            source_bias = (
                None
                if source.bias is None
                else source.bias.detach().to(device=device, dtype=torch.float32)
            )
            _copy_linear(
                target,
                torch.matmul(source_weight, action_in),
                source_bias,
            )

        video_output = video_attention.to_out[0]
        output_weight = video_output.weight.detach().to(
            device=device,
            dtype=torch.float32,
        )
        output_bias = (
            None
            if video_output.bias is None
            else torch.matmul(
                action_out,
                video_output.bias.detach().to(
                    device=device,
                    dtype=torch.float32,
                ),
            )
        )
        _copy_linear(
            self.action_o,
            torch.matmul(action_out, output_weight),
            output_bias,
        )
        self.action_norm_q.load_state_dict(video_attention.norm_q.state_dict())
        self.action_norm_k.load_state_dict(video_attention.norm_k.state_dict())

    def forward(
        self,
        *,
        video_block: LTXVideoTransformerBlock,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor | None,
        encoder_hidden_states: torch.Tensor,
        video_temb: torch.Tensor,
        action_condition: torch.Tensor | None,
        rotary_embedding: tuple[torch.Tensor, torch.Tensor],
        encoder_attention_mask: torch.Tensor | None,
        skip_action_branch: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the unchanged video block and directional MoT action attention."""

        shift_msa, scale_msa, _, _, _, _ = video_block.modulation(video_temb)
        video_normalized = video_block.norm1(video_tokens)
        video_normalized = video_normalized * (1 + scale_msa) + shift_msa
        _, video_key, video_value = video_block.attn1.project_qkv(
            video_normalized,
            rotary_embedding=rotary_embedding,
        )
        next_video = video_block(
            video_tokens,
            encoder_hidden_states,
            video_temb,
            rotary_embedding,
            encoder_attention_mask,
        )
        if skip_action_branch:
            return next_video, action_tokens
        if action_tokens is None or action_condition is None:
            raise ValueError("Action tokens and condition are required")

        normalized, gate = self._modulate(
            action_tokens,
            action_condition,
            self.self_norm,
            self.self_modulation,
        )
        action_query = self.action_norm_q(self.action_q(normalized))
        action_key = self.action_norm_k(self.action_k(normalized))
        action_value = self.action_v(normalized)
        if self.detach_video_kv:
            video_key = video_key.detach()
            video_value = video_value.detach()
        attended = _attention_core(
            action_query,
            torch.cat([video_key, action_key], dim=1),
            torch.cat([video_value, action_value], dim=1),
            heads=int(video_block.attn1.heads),
            head_dim=int(video_block.attn1.head_dim),
            attention_backend=video_block.attn1.attention_backend,
        )
        action_tokens = action_tokens + gate * self.action_o(attended).to(
            action_tokens
        )
        normalized, gate = self._modulate(
            action_tokens,
            action_condition,
            self.mlp_norm,
            self.mlp_modulation,
        )
        action_tokens = action_tokens + gate * self.mlp(normalized)
        return next_video, action_tokens


__all__ = ["LTXMoTActionBlock"]
