"""LTX shared-attention MoE action block."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from humaniom.models.families.ltx.action.projections import (
    initialize_partial_identity,
)
from humaniom.models.families.ltx.components.transformer import (
    LTXAttentionPrefix,
    LTXVideoTransformerBlock,
)


class LTXFP32LayerNorm(nn.LayerNorm):
    """LayerNorm with fp32 accumulation and input-dtype output."""

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            tensor.float(),
            self.normalized_shape,
            None if self.weight is None else self.weight.float(),
            None if self.bias is None else self.bias.float(),
            self.eps,
        ).to(dtype=tensor.dtype)


class LTXActionModulation(nn.Module):
    """AdaLN shift/scale/gate projection for one action sublayer."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.act = nn.SiLU()
        self.proj = nn.Linear(hidden_size, 3 * hidden_size)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        return self.proj(self.act(condition))


class LTXMoEActionBlock(nn.Module):
    """Action expert that reuses its paired video self-attention Q/K/V.

    Video tokens never attend to action tokens. Action queries attend to the
    concatenation of video and action K/V. The action branch owns no Q/K/V
    projection, which is enforced by state-dict tests.
    """

    def __init__(
        self,
        *,
        action_hidden_size: int,
        video_hidden_size: int,
        mlp_ratio: float,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.action_hidden_size = int(action_hidden_size)
        self.video_hidden_size = int(video_hidden_size)
        self.self_norm = LTXFP32LayerNorm(
            self.action_hidden_size,
            eps=eps,
            elementwise_affine=False,
        )
        self.self_modulation = LTXActionModulation(self.action_hidden_size)
        self.mlp_norm = LTXFP32LayerNorm(
            self.action_hidden_size,
            eps=eps,
            elementwise_affine=False,
        )
        self.mlp_modulation = LTXActionModulation(self.action_hidden_size)
        mlp_hidden = int(self.action_hidden_size * float(mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(self.action_hidden_size, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, self.action_hidden_size),
        )
        self.action_attn_in: nn.Module = nn.Identity()
        self.action_attn_out: nn.Module = nn.Identity()
        if self.action_hidden_size != self.video_hidden_size:
            self.action_attn_in = nn.Linear(
                self.action_hidden_size,
                self.video_hidden_size,
                bias=False,
            )
            self.action_attn_out = nn.Linear(
                self.video_hidden_size,
                self.action_hidden_size,
                bias=False,
            )
            initialize_partial_identity(self.action_attn_in)
            initialize_partial_identity(self.action_attn_out)

    @staticmethod
    def _modulate(
        tensor: torch.Tensor,
        condition: torch.Tensor,
        norm: nn.Module,
        modulation: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shift, scale, gate = modulation(condition).chunk(3, dim=-1)
        normalized = norm(tensor)
        if condition.ndim == 2:
            normalized = (
                normalized * (1 + scale[:, None]) + shift[:, None]
            )
            gate = gate[:, None]
        elif condition.ndim == 3:
            if int(condition.shape[1]) != int(tensor.shape[1]):
                raise ValueError(
                    "Token-wise action condition length does not match actions"
                )
            normalized = normalized * (1 + scale) + shift
        else:
            raise ValueError("Action condition must be [B,D] or [B,T,D]")
        return normalized.to(tensor), gate.to(tensor)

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
        attention_prefix: LTXAttentionPrefix | None = None,
        t5_text_conditioning_enabled: bool = True,
        action_rotary_embedding: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        next_video, video_key, video_value = self._forward_video_branch(
            video_block=video_block,
            video_tokens=video_tokens,
            encoder_hidden_states=encoder_hidden_states,
            video_temb=video_temb,
            rotary_embedding=rotary_embedding,
            encoder_attention_mask=encoder_attention_mask,
            attention_prefix=attention_prefix,
            t5_text_conditioning_enabled=t5_text_conditioning_enabled,
        )
        if skip_action_branch:
            return next_video, action_tokens
        return next_video, self._forward_actions(
            video_block=video_block, action_tokens=action_tokens, action_condition=action_condition,
            video_key=video_key, video_value=video_value, attention_prefix=attention_prefix,
            action_rotary_embedding=action_rotary_embedding)

    def forward_action_only(
        self, *, video_block, action_tokens, action_condition,
        attention_prefix=None, action_rotary_embedding=None,
    ):
        """Reuse shared Q/K/V with only state/action and Reasoner context."""
        return self._forward_actions(video_block=video_block, action_tokens=action_tokens,
            action_condition=action_condition, video_key=None, video_value=None,
            attention_prefix=attention_prefix, action_rotary_embedding=action_rotary_embedding)

    def _forward_actions(
        self, *, video_block, action_tokens, action_condition, video_key, video_value,
        attention_prefix, action_rotary_embedding,
    ):
        if action_tokens is None or action_condition is None:
            raise ValueError("Action tokens and condition are required")
        normalized, gate = self._modulate(
            action_tokens,
            action_condition,
            self.self_norm,
            self.self_modulation,
        )
        attention_input = self.action_attn_in(normalized)
        action_query, action_key, action_value = (
            video_block.attn1.project_qkv(
                attention_input, rotary_embedding=action_rotary_embedding
            )
        )
        action_attention_key = action_key if video_key is None else torch.cat([video_key, action_key], dim=1)
        action_attention_value = action_value if video_value is None else torch.cat([video_value, action_value], dim=1)
        action_attention_mask = None
        if attention_prefix is not None:
            (
                action_attention_key,
                action_attention_value,
                action_attention_mask,
            ) = attention_prefix.prepend_to(
                action_attention_key,
                action_attention_value,
            )
        attended = video_block.attn1.attend(
            action_query,
            action_attention_key,
            action_attention_value,
            attention_mask=action_attention_mask,
        )
        attended = self.action_attn_out(attended).to(action_tokens)
        action_tokens = action_tokens + gate * attended
        normalized, gate = self._modulate(
            action_tokens,
            action_condition,
            self.mlp_norm,
            self.mlp_modulation,
        )
        action_tokens = action_tokens + gate * self.mlp(normalized)
        return action_tokens

    @staticmethod
    def _forward_video_branch(
        *,
        video_block: LTXVideoTransformerBlock,
        video_tokens: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        video_temb: torch.Tensor,
        rotary_embedding: tuple[torch.Tensor, torch.Tensor],
        encoder_attention_mask: torch.Tensor | None,
        attention_prefix: LTXAttentionPrefix | None,
        t5_text_conditioning_enabled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one video branch and return the K/V reused by actions."""

        if attention_prefix is None and t5_text_conditioning_enabled:
            return LTXMoEActionBlock._forward_native_video_branch(
                video_block=video_block,
                video_tokens=video_tokens,
                encoder_hidden_states=encoder_hidden_states,
                video_temb=video_temb,
                rotary_embedding=rotary_embedding,
                encoder_attention_mask=encoder_attention_mask,
            )
        return video_block.forward_with_exposed_kv(
            hidden_states=video_tokens,
            encoder_hidden_states=encoder_hidden_states,
            temb=video_temb,
            image_rotary_emb=rotary_embedding,
            encoder_attention_mask=encoder_attention_mask,
            attention_prefix=attention_prefix,
            t5_text_conditioning_enabled=t5_text_conditioning_enabled,
        )

    @staticmethod
    def _forward_native_video_branch(
        *,
        video_block: LTXVideoTransformerBlock,
        video_tokens: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        video_temb: torch.Tensor,
        rotary_embedding: tuple[torch.Tensor, torch.Tensor],
        encoder_attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Preserve the original D1 video computation byte-for-byte."""

        shift_msa, scale_msa, _, _, _, _ = video_block.modulation(video_temb)
        video_normalized = video_block.norm1(video_tokens)
        video_normalized = (
            video_normalized * (1 + scale_msa) + shift_msa
        )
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
        return next_video, video_key, video_value
