"""Checkpoint-owned Qwen-to-LTX K/V projection bridges."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from humaniom.models.families.ltx.components.transformer import (
    LTXAttentionPrefix,
    LTXRMSNorm,
)


BRIDGE_INITIALIZATION = "repeat_scaled_ltx_kv_v1"


class UnifiedReasonerKVBridge(nn.Module):
    """Project one captured Qwen layer into native LTX K/V geometry."""

    def __init__(
        self,
        *,
        reasoner_hidden_size: int,
        source_attention: Any,
    ) -> None:
        super().__init__()
        source_to_k = _require_linear(source_attention, "to_k")
        source_to_v = _require_linear(source_attention, "to_v")
        source_norm_k = getattr(source_attention, "norm_k", None)
        if not isinstance(source_norm_k, LTXRMSNorm):
            raise TypeError("LTX source attention must expose LTXRMSNorm norm_k")
        self.reasoner_hidden_size = int(reasoner_hidden_size)
        self.generator_inner_size = int(source_to_k.out_features)
        if self.reasoner_hidden_size <= 0:
            raise ValueError("reasoner_hidden_size must be positive")
        if int(source_to_k.in_features) != self.generator_inner_size:
            raise ValueError("Unified requires square LTX self-attention K projection")
        if self.generator_inner_size != 2 * self.reasoner_hidden_size:
            raise ValueError(
                "repeat_scaled_ltx_kv_v1 requires LTX width to be twice "
                "the Qwen hidden size"
            )
        self.to_k = nn.Linear(
            self.reasoner_hidden_size,
            self.generator_inner_size,
            bias=source_to_k.bias is not None,
        )
        self.to_v = nn.Linear(
            self.reasoner_hidden_size,
            self.generator_inner_size,
            bias=source_to_v.bias is not None,
        )
        self.cross_k_norm = LTXRMSNorm(
            self.generator_inner_size,
            eps=float(source_norm_k.eps),
            elementwise_affine=True,
        )
        self.to(device=source_to_k.weight.device, dtype=source_to_k.weight.dtype)
        self._initialize_from_ltx(source_to_k, source_to_v, source_norm_k)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> LTXAttentionPrefix:
        if hidden_states.ndim != 3:
            raise ValueError("Captured Qwen hidden states must be [B,S,D]")
        if int(hidden_states.shape[-1]) != self.reasoner_hidden_size:
            raise ValueError("Captured Qwen hidden size does not match bridge")
        if tuple(attention_mask.shape) != tuple(hidden_states.shape[:2]):
            raise ValueError("Reasoner attention mask must match captured tokens")
        parameter = self.to_k.weight
        hidden_states = hidden_states.to(
            device=parameter.device,
            dtype=parameter.dtype,
        )
        return LTXAttentionPrefix(
            key=self.cross_k_norm(self.to_k(hidden_states)),
            value=self.to_v(hidden_states),
            attention_mask=attention_mask.to(
                device=parameter.device,
                dtype=torch.bool,
            ),
        )

    def initialization_manifest(self) -> dict[str, object]:
        return {
            "schema": "humaniom.unified.kv_bridge.v1",
            "policy": BRIDGE_INITIALIZATION,
            "reasoner_hidden_size": self.reasoner_hidden_size,
            "generator_inner_size": self.generator_inner_size,
            "prefix_position_mode": "none_v1",
        }

    def _initialize_from_ltx(
        self,
        source_to_k: nn.Linear,
        source_to_v: nn.Linear,
        source_norm_k: LTXRMSNorm,
    ) -> None:
        with torch.no_grad():
            _copy_repeat_scaled_projection(self.to_k, source_to_k)
            _copy_repeat_scaled_projection(self.to_v, source_to_v)
            if source_norm_k.weight is None or self.cross_k_norm.weight is None:
                raise ValueError("Bridge K normalization requires affine weights")
            self.cross_k_norm.weight.copy_(source_norm_k.weight)


def _require_linear(source_attention: Any, name: str) -> nn.Linear:
    value = getattr(source_attention, name, None)
    if not isinstance(value, nn.Linear):
        raise TypeError(f"LTX source attention must expose linear {name}")
    return value


def _copy_repeat_scaled_projection(
    target: nn.Linear,
    source: nn.Linear,
) -> None:
    half = int(target.in_features)
    if int(source.in_features) != 2 * half:
        raise ValueError("LTX projection width does not match repeat expansion")
    target.weight.copy_(
        (source.weight[:, :half] + source.weight[:, half:])
        / (2.0**0.5)
    )
    if target.bias is not None:
        if source.bias is None:
            target.bias.zero_()
        else:
            target.bias.copy_(source.bias)


__all__ = ["BRIDGE_INITIALIZATION", "UnifiedReasonerKVBridge"]
