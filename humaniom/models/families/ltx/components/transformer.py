"""PyTorch implementation of the LTX 0.9.6-dev video transformer.

The parameter names intentionally match Diffusers 0.35.2 LTX
implementation after its documented single-file key conversion. Diffusers is
used only as an offline qualification reference and is not a runtime
dependency of this module.

Portions of the numerical structure are derived from Diffusers, licensed under
the Apache License 2.0. Copyright 2025 The Lightricks team and The Hugging Face
Team.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import functional as F


@dataclass
class LTXTransformerOutput:
    """Transformer output compatible with the local backbone."""

    sample: torch.Tensor


@dataclass(frozen=True)
class LTXAttentionPrefix:
    """External K/V tokens prepended to one LTX self-attention context."""

    key: torch.Tensor
    value: torch.Tensor
    attention_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.key.ndim != 3 or self.value.ndim != 3:
            raise ValueError("LTX attention prefix key/value must be [B,S,D]")
        if self.key.shape != self.value.shape:
            raise ValueError("LTX attention prefix key/value shapes must match")
        if self.attention_mask is None:
            return
        if self.attention_mask.ndim != 2:
            raise ValueError("LTX attention prefix mask must be [B,S]")
        if tuple(self.attention_mask.shape) != tuple(self.key.shape[:2]):
            raise ValueError(
                "LTX attention prefix mask must match key batch/token axes"
            )

    def prepend_to(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Prepend this prefix and build its key-validity bias."""

        prefix_key = self.key.to(device=key.device, dtype=key.dtype)
        prefix_value = self.value.to(device=value.device, dtype=value.dtype)
        if int(prefix_key.shape[0]) != int(key.shape[0]):
            raise ValueError("LTX attention prefix batch size mismatch")
        if int(prefix_key.shape[2]) != int(key.shape[2]):
            raise ValueError("LTX attention prefix hidden size mismatch")
        attention_mask = None
        if self.attention_mask is not None:
            prefix_valid = self.attention_mask.to(
                device=key.device,
                dtype=torch.bool,
            )
            suffix_valid = torch.ones(
                int(prefix_valid.shape[0]),
                int(key.shape[1]),
                device=key.device,
                dtype=torch.bool,
            )
            valid = torch.cat([prefix_valid, suffix_valid], dim=1)
            attention_mask = torch.zeros(
                valid.shape,
                device=key.device,
                dtype=key.dtype,
            )
            attention_mask.masked_fill_(~valid, float("-inf"))
            attention_mask = attention_mask[:, None, None, :]
        return (
            torch.cat([prefix_key, key], dim=1),
            torch.cat([prefix_value, value], dim=1),
            attention_mask,
        )


def get_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    *,
    max_period: int = 10_000,
) -> torch.Tensor:
    """Create the sinusoidal embedding used by LTX AdaLN-single."""

    if timesteps.ndim != 1:
        raise ValueError(
            f"timesteps must be one-dimensional, got {tuple(timesteps.shape)}"
        )
    half_dim = int(embedding_dim) // 2
    exponent = -math.log(float(max_period)) * torch.arange(
        0,
        half_dim,
        dtype=torch.float32,
        device=timesteps.device,
    )
    exponent = exponent / float(half_dim)
    embedding = timesteps.float()[:, None] * torch.exp(exponent)[None, :]
    embedding = torch.cat([embedding.cos(), embedding.sin()], dim=-1)
    if int(embedding_dim) % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class LTXTimestepEmbedder(nn.Module):
    """Two-layer LTX timestep MLP with checkpoint-compatible names."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(256, hidden_size)
        self.linear_2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        embedding = get_timestep_embedding(timestep, 256)
        embedding = embedding.to(dtype=self.linear_1.weight.dtype)
        return self.linear_2(F.silu(self.linear_1(embedding)))


class LTXCombinedTimestepEmbeddings(nn.Module):
    """Checkpoint-compatible container for the LTX timestep embedder."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.timestep_embedder = LTXTimestepEmbedder(hidden_size)

    def forward(
        self,
        timestep: torch.Tensor,
        *,
        batch_size: int | None = None,
        hidden_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        del batch_size
        embedding = self.timestep_embedder(timestep)
        if hidden_dtype is not None:
            embedding = embedding.to(dtype=hidden_dtype)
        return embedding


class LTXAdaLayerNormSingle(nn.Module):
    """AdaLN-single projection used by every LTX transformer layer."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.emb = LTXCombinedTimestepEmbeddings(hidden_size)
        self.silu = nn.SiLU()
        self.linear = nn.Linear(hidden_size, 6 * hidden_size)

    def forward(
        self,
        timestep: torch.Tensor,
        *,
        batch_size: int,
        hidden_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.emb(
            timestep,
            batch_size=batch_size,
            hidden_dtype=hidden_dtype,
        )
        return self.linear(self.silu(embedded)), embedded


class LTXCaptionProjection(nn.Module):
    """T5-XXL token projection used by LTX."""

    def __init__(self, in_features: int, hidden_size: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_features, hidden_size)
        self.act_1 = nn.GELU(approximate="tanh")
        self.linear_2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, caption: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act_1(self.linear_1(caption)))


class LTXGELU(nn.Module):
    """Checkpoint-compatible GELU projection used in the feed-forward block."""

    def __init__(self, hidden_size: int, inner_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, inner_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(hidden_states), approximate="tanh")


class LTXFeedForward(nn.Module):
    """LTX transformer feed-forward network."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        inner_size = 4 * int(hidden_size)
        self.net = nn.ModuleList(
            [
                LTXGELU(hidden_size, inner_size),
                nn.Dropout(0.0),
                nn.Linear(inner_size, hidden_size),
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states


class LTXRMSNorm(nn.Module):
    """Diffusers-compatible RMSNorm with fp32 variance accumulation."""

    def __init__(
        self,
        dim: int,
        *,
        eps: float,
        elementwise_affine: bool,
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = (
            nn.Parameter(torch.ones(int(dim)))
            if elementwise_affine
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        variance = hidden_states.float().pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            if self.weight.dtype in (torch.float16, torch.bfloat16):
                hidden_states = hidden_states.to(dtype=self.weight.dtype)
            hidden_states = hidden_states * self.weight
        else:
            hidden_states = hidden_states.to(dtype=input_dtype)
        return hidden_states


def apply_rotary_emb(
    tensor: torch.Tensor,
    rotary_embedding: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Apply LTX real-valued rotary embeddings to flattened heads."""

    cos, sin = rotary_embedding
    real, imaginary = tensor.unflatten(2, (-1, 2)).unbind(-1)
    rotated = torch.stack([-imaginary, real], dim=-1).flatten(2)
    return (
        tensor.float() * cos + rotated.float() * sin
    ).to(dtype=tensor.dtype)


class LTXAttention(nn.Module):
    """LTX self/cross attention with RMS normalization across all heads."""

    def __init__(
        self,
        query_dim: int,
        *,
        heads: int,
        dim_head: int,
        cross_attention_dim: int | None = None,
        bias: bool = True,
        out_bias: bool = True,
    ) -> None:
        super().__init__()
        self.head_dim = int(dim_head)
        self.heads = int(heads)
        self.attention_backend = "sdpa"
        self.inner_dim = self.heads * self.head_dim
        context_dim = int(
            query_dim if cross_attention_dim is None else cross_attention_dim
        )
        self.norm_q = LTXRMSNorm(
            self.inner_dim,
            eps=1e-5,
            elementwise_affine=True,
        )
        self.norm_k = LTXRMSNorm(
            self.inner_dim,
            eps=1e-5,
            elementwise_affine=True,
        )
        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(context_dim, self.inner_dim, bias=bias)
        self.to_v = nn.Linear(context_dim, self.inner_dim, bias=bias)
        self.to_out = nn.ModuleList(
            [nn.Linear(self.inner_dim, query_dim, bias=out_bias), nn.Dropout(0.0)]
        )

    def project_qkv(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        *,
        rotary_embedding: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project normalized Q/K/V while preserving flattened-head layout."""

        context = (
            hidden_states
            if encoder_hidden_states is None
            else encoder_hidden_states
        )
        query = self.norm_q(self.to_q(hidden_states))
        key = self.norm_k(self.to_k(context))
        value = self.to_v(context)
        if rotary_embedding is not None:
            query = apply_rotary_emb(query, rotary_embedding)
            key = apply_rotary_emb(key, rotary_embedding)
        return query, key, value

    def attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run scaled dot-product attention and the output projection."""

        batch_size = int(query.shape[0])
        query = query.unflatten(2, (self.heads, self.head_dim)).transpose(1, 2)
        key = key.unflatten(2, (self.heads, self.head_dim)).transpose(1, 2)
        value = value.unflatten(2, (self.heads, self.head_dim)).transpose(1, 2)
        if attention_mask is not None:
            if attention_mask.ndim == 3:
                attention_mask = attention_mask.unsqueeze(1)
            if attention_mask.ndim != 4:
                raise ValueError(
                    "attention_mask must be [B,1,Q,K] or [B,Q,K], got "
                    f"{tuple(attention_mask.shape)}"
                )
            attention_mask = attention_mask.expand(
                batch_size,
                self.heads,
                attention_mask.shape[-2],
                attention_mask.shape[-1],
            )
        from .attention import scaled_attention
        output = scaled_attention(
            query,
            key,
            value,
            attention_mask=attention_mask,
            backend=self.attention_backend,
        )
        output = output.transpose(1, 2).flatten(2, 3).to(dtype=query.dtype)
        return self.to_out[1](self.to_out[0](output))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        query, key, value = self.project_qkv(
            hidden_states,
            encoder_hidden_states,
            rotary_embedding=image_rotary_emb,
        )
        return self.attend(
            query,
            key,
            value,
            attention_mask=attention_mask,
        )


class LTXVideoRotaryPosEmbed(nn.Module):
    """Three-axis temporal/spatial LTX rotary embedding."""

    def __init__(
        self,
        dim: int,
        *,
        base_num_frames: int = 20,
        base_height: int = 2048,
        base_width: int = 2048,
        patch_size: int = 1,
        patch_size_t: int = 1,
        theta: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.base_num_frames = int(base_num_frames)
        self.base_height = int(base_height)
        self.base_width = int(base_width)
        self.patch_size = int(patch_size)
        self.patch_size_t = int(patch_size_t)
        self.theta = float(theta)

    def _grid(
        self,
        *,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
        interpolation_scale: tuple[float, float, float] | torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        frame = torch.arange(num_frames, dtype=torch.float32, device=device)
        row = torch.arange(height, dtype=torch.float32, device=device)
        column = torch.arange(width, dtype=torch.float32, device=device)
        grid = torch.stack(
            torch.meshgrid(frame, row, column, indexing="ij"),
            dim=0,
        )
        grid = grid.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1)
        if interpolation_scale is not None:
            grid[:, 0:1] *= (
                interpolation_scale[0]
                * self.patch_size_t
                / self.base_num_frames
            )
            grid[:, 1:2] *= (
                interpolation_scale[1] * self.patch_size / self.base_height
            )
            grid[:, 2:3] *= (
                interpolation_scale[2] * self.patch_size / self.base_width
            )
        return grid.flatten(2, 4).transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        num_frames: int | None = None,
        height: int | None = None,
        width: int | None = None,
        rope_interpolation_scale: (
            tuple[float, float, float] | torch.Tensor | None
        ) = None,
        video_coords: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if video_coords is None:
            if num_frames is None or height is None or width is None:
                raise ValueError(
                    "num_frames, height, and width are required without video_coords"
                )
            grid = self._grid(
                batch_size=int(hidden_states.shape[0]),
                num_frames=int(num_frames),
                height=int(height),
                width=int(width),
                interpolation_scale=rope_interpolation_scale,
                device=hidden_states.device,
            )
        else:
            grid = torch.stack(
                [
                    video_coords[:, 0] / self.base_num_frames,
                    video_coords[:, 1] / self.base_height,
                    video_coords[:, 2] / self.base_width,
                ],
                dim=-1,
            )
        frequencies = self.theta ** torch.linspace(
            0.0,
            1.0,
            self.dim // 6,
            device=hidden_states.device,
            dtype=torch.float32,
        )
        frequencies = frequencies * math.pi / 2.0
        frequencies = frequencies * (grid.unsqueeze(-1) * 2.0 - 1.0)
        frequencies = frequencies.transpose(-1, -2).flatten(2)
        cos = frequencies.cos().repeat_interleave(2, dim=-1)
        sin = frequencies.sin().repeat_interleave(2, dim=-1)
        remainder = self.dim % 6
        if remainder:
            cos = torch.cat([torch.ones_like(cos[:, :, :remainder]), cos], dim=-1)
            sin = torch.cat(
                [torch.zeros_like(sin[:, :, :remainder]), sin],
                dim=-1,
            )
        return cos, sin


class LTXVideoTransformerBlock(nn.Module):
    """One pretrained LTX video transformer layer."""

    def __init__(
        self,
        hidden_size: int,
        *,
        num_attention_heads: int,
        attention_head_dim: int,
        cross_attention_dim: int,
    ) -> None:
        super().__init__()
        self.norm1 = LTXRMSNorm(
            hidden_size,
            eps=1e-6,
            elementwise_affine=False,
        )
        self.attn1 = LTXAttention(
            hidden_size,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
        )
        self.norm2 = LTXRMSNorm(
            hidden_size,
            eps=1e-6,
            elementwise_affine=False,
        )
        self.attn2 = LTXAttention(
            hidden_size,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            cross_attention_dim=cross_attention_dim,
        )
        self.ff = LTXFeedForward(hidden_size)
        self.scale_shift_table = nn.Parameter(
            torch.randn(6, hidden_size) / hidden_size**0.5
        )

    def modulation(
        self,
        temb: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        batch_size = int(temb.shape[0])
        values = self.scale_shift_table[None, None].to(temb.device)
        values = values + temb.reshape(
            batch_size,
            temb.size(1),
            6,
            -1,
        )
        return values.unbind(dim=2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation(temb)
        )
        normalized = self.norm1(hidden_states)
        normalized = normalized * (1 + scale_msa) + shift_msa
        hidden_states = hidden_states + gate_msa * self.attn1(
            normalized,
            image_rotary_emb=image_rotary_emb,
        )
        hidden_states = hidden_states + self.attn2(
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
        )
        normalized = self.norm2(hidden_states)
        normalized = normalized * (1 + scale_mlp) + shift_mlp
        return hidden_states + gate_mlp * self.ff(normalized)

    def forward_with_exposed_kv(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
        encoder_attention_mask: torch.Tensor | None,
        *,
        attention_prefix: LTXAttentionPrefix | None,
        t5_text_conditioning_enabled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run configurable video attention and expose unprefixed K/V."""

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation(temb)
        )
        normalized = self.norm1(hidden_states)
        normalized = normalized * (1 + scale_msa) + shift_msa
        query, key, value = self.attn1.project_qkv(
            normalized,
            rotary_embedding=image_rotary_emb,
        )
        attention_key = key
        attention_value = value
        attention_mask = None
        if attention_prefix is not None:
            attention_key, attention_value, attention_mask = (
                attention_prefix.prepend_to(key, value)
            )
        hidden_states = hidden_states + gate_msa * self.attn1.attend(
            query,
            attention_key,
            attention_value,
            attention_mask=attention_mask,
        )
        if t5_text_conditioning_enabled:
            hidden_states = hidden_states + self.attn2(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
            )
        normalized = self.norm2(hidden_states)
        normalized = normalized * (1 + scale_mlp) + shift_mlp
        hidden_states = hidden_states + gate_mlp * self.ff(normalized)
        return hidden_states, key, value


class LTXVideoTransformer(nn.Module):
    """LTX transformer without a Diffusers runtime dependency."""

    def __init__(
        self,
        *,
        in_channels: int = 128,
        out_channels: int = 128,
        patch_size: int = 1,
        patch_size_t: int = 1,
        num_attention_heads: int = 32,
        attention_head_dim: int = 64,
        cross_attention_dim: int = 2048,
        num_layers: int = 28,
        caption_channels: int = 4096,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.patch_size = int(patch_size)
        self.patch_size_t = int(patch_size_t)
        self.num_attention_heads = int(num_attention_heads)
        self.attention_head_dim = int(attention_head_dim)
        self.hidden_size = self.num_attention_heads * self.attention_head_dim
        self.cross_attention_dim = int(cross_attention_dim)
        self.caption_channels = int(caption_channels)
        self.proj_in = nn.Linear(self.in_channels, self.hidden_size)
        self.scale_shift_table = nn.Parameter(
            torch.randn(2, self.hidden_size) / self.hidden_size**0.5
        )
        self.time_embed = LTXAdaLayerNormSingle(self.hidden_size)
        self.caption_projection = LTXCaptionProjection(
            self.caption_channels,
            self.hidden_size,
        )
        self.rope = LTXVideoRotaryPosEmbed(
            self.hidden_size,
            patch_size=self.patch_size,
            patch_size_t=self.patch_size_t,
        )
        self.transformer_blocks = nn.ModuleList(
            [
                LTXVideoTransformerBlock(
                    self.hidden_size,
                    num_attention_heads=self.num_attention_heads,
                    attention_head_dim=self.attention_head_dim,
                    cross_attention_dim=self.cross_attention_dim,
                )
                for _ in range(int(num_layers))
            ]
        )
        self.norm_out = nn.LayerNorm(
            self.hidden_size,
            eps=1e-6,
            elementwise_affine=False,
        )
        self.proj_out = nn.Linear(self.hidden_size, self.out_channels)
        self.gradient_checkpointing = False

    @property
    def blocks(self) -> nn.ModuleList:
        """Stable local alias used by joint video-action orchestration."""

        return self.transformer_blocks

    def prepare_inputs(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
        *,
        num_frames: int,
        height: int,
        width: int,
        video_coords: torch.Tensor | None = None,
        project_caption: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor | None,
    ]:
        """Project inputs once for pure-video and joint MoE execution."""

        rotary = self.rope(
            hidden_states,
            num_frames=num_frames,
            height=height,
            width=width,
            video_coords=video_coords,
        )
        attention_bias = encoder_attention_mask
        if attention_bias is not None and attention_bias.ndim == 2:
            attention_bias = (
                1 - attention_bias.to(dtype=hidden_states.dtype)
            ) * -10_000.0
            attention_bias = attention_bias.unsqueeze(1)
        batch_size = int(hidden_states.shape[0])
        hidden_states = self.proj_in(hidden_states)
        temb, embedded_timestep = self.time_embed(
            timestep.flatten(),
            batch_size=batch_size,
            hidden_dtype=hidden_states.dtype,
        )
        temb = temb.view(batch_size, -1, temb.size(-1))
        embedded_timestep = embedded_timestep.view(
            batch_size,
            -1,
            embedded_timestep.size(-1),
        )
        if project_caption:
            encoder_hidden_states = self.caption_projection(
                encoder_hidden_states
            ).view(batch_size, -1, self.hidden_size)
        else:
            encoder_hidden_states = hidden_states.new_empty(
                batch_size,
                0,
                self.hidden_size,
            )
            attention_bias = None
        return (
            hidden_states,
            encoder_hidden_states,
            temb,
            embedded_timestep,
            rotary,
            attention_bias,
        )

    def finalize(
        self,
        hidden_states: torch.Tensor,
        embedded_timestep: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the final LTX modulation and latent velocity projection."""

        values = (
            self.scale_shift_table[None, None]
            + embedded_timestep[:, :, None]
        )
        shift, scale = values[:, :, 0], values[:, :, 1]
        hidden_states = self.norm_out(hidden_states)
        hidden_states = hidden_states * (1 + scale) + shift
        return self.proj_out(hidden_states)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
        *,
        num_frames: int,
        height: int,
        width: int,
        video_coords: torch.Tensor | None = None,
        return_dict: bool = True,
    ) -> LTXTransformerOutput | tuple[torch.Tensor]:
        (
            hidden_states,
            encoder_hidden_states,
            temb,
            embedded_timestep,
            rotary,
            attention_bias,
        ) = self.prepare_inputs(
            hidden_states,
            encoder_hidden_states,
            timestep,
            encoder_attention_mask,
            num_frames=num_frames,
            height=height,
            width=width,
            video_coords=video_coords,
        )
        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    rotary,
                    attention_bias,
                    use_reentrant=False,
                )
            else:
                hidden_states = block(
                    hidden_states,
                    encoder_hidden_states,
                    temb,
                    rotary,
                    attention_bias,
                )
        output = self.finalize(hidden_states, embedded_timestep)
        if not return_dict:
            return (output,)
        return LTXTransformerOutput(sample=output)
