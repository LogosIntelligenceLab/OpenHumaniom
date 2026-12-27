"""PyTorch implementation of the LTX 0.9.5+ video VAE.

The model structure and parameter names match Diffusers 0.35.2
conversion of the official LTX 0.9.6-dev single-file checkpoint. Diffusers is
not a runtime dependency.

Portions of the numerical structure are derived from Diffusers, licensed under
the Apache License 2.0. Copyright 2025 The Lightricks team and The Hugging Face
Team.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from humaniom.models.families.ltx.components.transformer import (
    LTXCombinedTimestepEmbeddings,
    LTXRMSNorm,
)


@dataclass
class LTXEncoderOutput:
    """VAE encoder output."""

    latent_dist: "LTXDiagonalGaussianDistribution"


@dataclass
class LTXDecoderOutput:
    """VAE decoder output."""

    sample: torch.Tensor


class LTXDiagonalGaussianDistribution:
    """Diagonal Gaussian posterior emitted by the LTX encoder."""

    def __init__(self, parameters: torch.Tensor) -> None:
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)

    def sample(
        self,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        noise = torch.randn(
            self.mean.shape,
            generator=generator,
            device=self.mean.device,
            dtype=self.mean.dtype,
        )
        return self.mean + self.std * noise

    def mode(self) -> torch.Tensor:
        return self.mean


class LTXVideoCausalConv3d(nn.Module):
    """3D convolution with edge replication on the temporal axis."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int | tuple[int, int, int] = 1,
        *,
        is_causal: bool = True,
        padding_mode: str = "zeros",
    ) -> None:
        super().__init__()
        self.is_causal = bool(is_causal)
        self.kernel_size = (
            kernel_size
            if isinstance(kernel_size, tuple)
            else (kernel_size, kernel_size, kernel_size)
        )
        stride = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            self.kernel_size,
            stride=stride,
            padding=(0, self.kernel_size[1] // 2, self.kernel_size[2] // 2),
            padding_mode=padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        temporal_padding = self.kernel_size[0] - 1
        if self.is_causal:
            left = hidden_states[:, :, :1].repeat(
                1,
                1,
                temporal_padding,
                1,
                1,
            )
            hidden_states = torch.cat([left, hidden_states], dim=2)
        else:
            side = temporal_padding // 2
            left = hidden_states[:, :, :1].repeat(1, 1, side, 1, 1)
            right = hidden_states[:, :, -1:].repeat(1, 1, side, 1, 1)
            hidden_states = torch.cat([left, hidden_states, right], dim=2)
        return self.conv(hidden_states)


class LTXVideoResnetBlock3d(nn.Module):
    """Residual 3D convolution block used throughout the LTX VAE."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        *,
        is_causal: bool,
        timestep_conditioning: bool = False,
    ) -> None:
        super().__init__()
        out_channels = int(out_channels or in_channels)
        self.norm1 = LTXRMSNorm(
            in_channels,
            eps=1e-8,
            elementwise_affine=False,
        )
        self.conv1 = LTXVideoCausalConv3d(
            in_channels,
            out_channels,
            is_causal=is_causal,
        )
        self.norm2 = LTXRMSNorm(
            out_channels,
            eps=1e-8,
            elementwise_affine=False,
        )
        self.dropout = nn.Dropout(0.0)
        self.conv2 = LTXVideoCausalConv3d(
            out_channels,
            out_channels,
            is_causal=is_causal,
        )
        self.norm3 = None
        self.conv_shortcut = None
        if int(in_channels) != int(out_channels):
            self.norm3 = nn.LayerNorm(
                in_channels,
                eps=1e-6,
                elementwise_affine=True,
                bias=True,
            )
            self.conv_shortcut = LTXVideoCausalConv3d(
                in_channels,
                out_channels,
                kernel_size=1,
                is_causal=is_causal,
            )
        self.scale_shift_table = None
        if timestep_conditioning:
            self.scale_shift_table = nn.Parameter(
                torch.randn(4, in_channels) / in_channels**0.5
            )

    def forward(
        self,
        inputs: torch.Tensor,
        temb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = self.norm1(inputs.movedim(1, -1)).movedim(-1, 1)
        if self.scale_shift_table is not None:
            if temb is None:
                raise ValueError("Decoder timestep conditioning is required")
            modulation = temb.unflatten(1, (4, -1))
            modulation = (
                modulation
                + self.scale_shift_table[None, ..., None, None, None]
            )
            shift_1, scale_1, shift_2, scale_2 = modulation.unbind(dim=1)
            hidden_states = hidden_states * (1 + scale_1) + shift_1
        hidden_states = self.conv1(torch.nn.functional.silu(hidden_states))
        hidden_states = self.norm2(hidden_states.movedim(1, -1)).movedim(-1, 1)
        if self.scale_shift_table is not None:
            hidden_states = hidden_states * (1 + scale_2) + shift_2
        hidden_states = self.conv2(
            self.dropout(torch.nn.functional.silu(hidden_states))
        )
        shortcut = inputs
        if self.norm3 is not None:
            shortcut = self.norm3(shortcut.movedim(1, -1)).movedim(-1, 1)
        if self.conv_shortcut is not None:
            shortcut = self.conv_shortcut(shortcut)
        return hidden_states + shortcut


class LTXVideoDownsampler3d(nn.Module):
    """Residual-aware 0.9.5 VAE downsampler."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: tuple[int, int, int],
        is_causal: bool,
    ) -> None:
        super().__init__()
        self.stride = tuple(int(item) for item in stride)
        self.group_size = (
            int(in_channels)
            * self.stride[0]
            * self.stride[1]
            * self.stride[2]
        ) // int(out_channels)
        conv_channels = int(out_channels) // (
            self.stride[0] * self.stride[1] * self.stride[2]
        )
        self.conv = LTXVideoCausalConv3d(
            in_channels,
            conv_channels,
            is_causal=is_causal,
        )

    def _rearrange(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = (
            hidden_states.unflatten(4, (-1, self.stride[2]))
            .unflatten(3, (-1, self.stride[1]))
            .unflatten(2, (-1, self.stride[0]))
        )
        return hidden_states.permute(0, 1, 3, 5, 7, 2, 4, 6).flatten(1, 4)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        prefix = hidden_states[:, :, : self.stride[0] - 1]
        hidden_states = torch.cat([prefix, hidden_states], dim=2)
        # Drop only the incomplete trailing stride group. Inputs with
        # 1 + 8k frames keep every frame.
        target_frames = (
            int(hidden_states.shape[2]) // self.stride[0]
        ) * self.stride[0]
        target_height = (
            int(hidden_states.shape[3]) // self.stride[1]
        ) * self.stride[1]
        target_width = (
            int(hidden_states.shape[4]) // self.stride[2]
        ) * self.stride[2]
        hidden_states = hidden_states[
            :,
            :,
            :target_frames,
            :target_height,
            :target_width,
        ]
        residual = self._rearrange(hidden_states)
        residual = residual.unflatten(1, (-1, self.group_size)).mean(dim=2)
        return self._rearrange(self.conv(hidden_states)) + residual


class LTXVideoUpsampler3d(nn.Module):
    """Residual-aware 0.9.5 VAE upsampler."""

    def __init__(
        self,
        in_channels: int,
        *,
        stride: tuple[int, int, int],
        is_causal: bool,
        residual: bool,
        upscale_factor: int,
    ) -> None:
        super().__init__()
        self.stride = tuple(int(item) for item in stride)
        self.residual = bool(residual)
        self.upscale_factor = int(upscale_factor)
        out_channels = (
            int(in_channels)
            * self.stride[0]
            * self.stride[1]
            * self.stride[2]
        ) // self.upscale_factor
        self.conv = LTXVideoCausalConv3d(
            in_channels,
            out_channels,
            is_causal=is_causal,
        )

    def _rearrange(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, _, num_frames, height, width = hidden_states.shape
        hidden_states = hidden_states.reshape(
            batch_size,
            -1,
            self.stride[0],
            self.stride[1],
            self.stride[2],
            num_frames,
            height,
            width,
        )
        return (
            hidden_states.permute(0, 1, 5, 2, 6, 3, 7, 4)
            .flatten(6, 7)
            .flatten(4, 5)
            .flatten(2, 3)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = None
        if self.residual:
            residual = self._rearrange(hidden_states)
            repeats = (
                self.stride[0] * self.stride[1] * self.stride[2]
            ) // self.upscale_factor
            residual = residual.repeat(1, repeats, 1, 1, 1)
            residual = residual[:, :, self.stride[0] - 1 :]
        hidden_states = self._rearrange(self.conv(hidden_states))
        hidden_states = hidden_states[:, :, self.stride[0] - 1 :]
        if residual is not None:
            hidden_states = hidden_states + residual
        return hidden_states


class LTXVideo095DownBlock3D(nn.Module):
    """One encoder stage in the 0.9.5+ VAE."""

    _STRIDES = {
        "spatial": (1, 2, 2),
        "temporal": (2, 1, 1),
        "spatiotemporal": (2, 2, 2),
    }

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_layers: int,
        downsample_type: str,
        is_causal: bool,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                LTXVideoResnetBlock3d(
                    in_channels,
                    is_causal=is_causal,
                )
                for _ in range(int(num_layers))
            ]
        )
        self.downsamplers = nn.ModuleList(
            [
                LTXVideoDownsampler3d(
                    in_channels,
                    out_channels,
                    stride=self._STRIDES[downsample_type],
                    is_causal=is_causal,
                )
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)
        for downsampler in self.downsamplers:
            hidden_states = downsampler(hidden_states)
        return hidden_states


class LTXVideoMidBlock3d(nn.Module):
    """Middle stack shared by the encoder and decoder."""

    def __init__(
        self,
        in_channels: int,
        *,
        num_layers: int,
        is_causal: bool,
        timestep_conditioning: bool = False,
    ) -> None:
        super().__init__()
        self.time_embedder = None
        if timestep_conditioning:
            self.time_embedder = LTXCombinedTimestepEmbeddings(
                in_channels * 4
            )
        self.resnets = nn.ModuleList(
            [
                LTXVideoResnetBlock3d(
                    in_channels,
                    is_causal=is_causal,
                    timestep_conditioning=timestep_conditioning,
                )
                for _ in range(int(num_layers))
            ]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.time_embedder is not None:
            if temb is None:
                raise ValueError("Decoder timestep conditioning is required")
            temb = self.time_embedder(
                temb.flatten(),
                batch_size=int(hidden_states.shape[0]),
                hidden_dtype=hidden_states.dtype,
            )
            temb = temb.view(hidden_states.size(0), -1, 1, 1, 1)
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, temb)
        return hidden_states


class LTXVideoUpBlock3d(nn.Module):
    """One decoder stage in the 0.9.5+ VAE."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_layers: int,
        is_causal: bool,
        timestep_conditioning: bool,
        upsample_residual: bool,
        upscale_factor: int,
    ) -> None:
        super().__init__()
        self.time_embedder = None
        if timestep_conditioning:
            self.time_embedder = LTXCombinedTimestepEmbeddings(
                in_channels * 4
            )
        self.conv_in = None
        if int(in_channels) != int(out_channels):
            self.conv_in = LTXVideoResnetBlock3d(
                in_channels,
                out_channels,
                is_causal=is_causal,
                timestep_conditioning=timestep_conditioning,
            )
        self.upsamplers = nn.ModuleList(
            [
                LTXVideoUpsampler3d(
                    out_channels * int(upscale_factor),
                    stride=(2, 2, 2),
                    is_causal=is_causal,
                    residual=upsample_residual,
                    upscale_factor=upscale_factor,
                )
            ]
        )
        self.resnets = nn.ModuleList(
            [
                LTXVideoResnetBlock3d(
                    out_channels,
                    is_causal=is_causal,
                    timestep_conditioning=timestep_conditioning,
                )
                for _ in range(int(num_layers))
            ]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.conv_in is not None:
            hidden_states = self.conv_in(hidden_states, temb)
        if self.time_embedder is not None:
            if temb is None:
                raise ValueError("Decoder timestep conditioning is required")
            temb = self.time_embedder(
                temb.flatten(),
                batch_size=int(hidden_states.shape[0]),
                hidden_dtype=hidden_states.dtype,
            )
            temb = temb.view(hidden_states.size(0), -1, 1, 1, 1)
        for upsampler in self.upsamplers:
            hidden_states = upsampler(hidden_states)
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, temb)
        return hidden_states


class LTXVideoEncoder3d(nn.Module):
    """Exact 0.9.5+ LTX encoder topology."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_size = 4
        self.patch_size_t = 1
        channels = (128, 256, 512, 1024, 2048)
        layers = (4, 6, 6, 2, 2)
        downsample_types = (
            "spatial",
            "temporal",
            "spatiotemporal",
            "spatiotemporal",
        )
        self.conv_in = LTXVideoCausalConv3d(
            3 * self.patch_size**2,
            channels[0],
            is_causal=True,
        )
        self.down_blocks = nn.ModuleList(
            [
                LTXVideo095DownBlock3D(
                    channels[index],
                    channels[index + 1],
                    num_layers=layers[index],
                    downsample_type=downsample_types[index],
                    is_causal=True,
                )
                for index in range(4)
            ]
        )
        self.mid_block = LTXVideoMidBlock3d(
            channels[-1],
            num_layers=layers[-1],
            is_causal=True,
        )
        self.norm_out = LTXRMSNorm(
            128,
            eps=1e-8,
            elementwise_affine=False,
        )
        self.conv_act = nn.SiLU()
        self.conv_out = LTXVideoCausalConv3d(
            channels[-1],
            129,
            is_causal=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, channels, frames, height, width = hidden_states.shape
        patch = self.patch_size
        hidden_states = hidden_states.reshape(
            batch_size,
            channels,
            frames,
            1,
            height // patch,
            patch,
            width // patch,
            patch,
        )
        hidden_states = (
            hidden_states.permute(0, 1, 3, 7, 5, 2, 4, 6).flatten(1, 4)
        )
        hidden_states = self.conv_in(hidden_states)
        for down_block in self.down_blocks:
            hidden_states = down_block(hidden_states)
        hidden_states = self.mid_block(hidden_states)
        hidden_states = self.norm_out(
            hidden_states.movedim(1, -1)
        ).movedim(-1, 1)
        hidden_states = self.conv_out(self.conv_act(hidden_states))
        last_channel = hidden_states[:, -1:].repeat(
            1,
            hidden_states.size(1) - 2,
            1,
            1,
            1,
        )
        return torch.cat([hidden_states, last_channel], dim=1)


class LTXVideoDecoder3d(nn.Module):
    """Exact 0.9.5+ timestep-conditioned LTX decoder topology."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_size = 4
        self.patch_size_t = 1
        self.out_channels = 3 * self.patch_size**2
        channels = (1024, 512, 256)
        self.conv_in = LTXVideoCausalConv3d(
            128,
            channels[0],
            is_causal=False,
        )
        self.mid_block = LTXVideoMidBlock3d(
            channels[0],
            num_layers=5,
            is_causal=False,
            timestep_conditioning=True,
        )
        upsample_factors = (2, 2, 2)
        upsample_residuals = (True, True, True)
        self.up_blocks = nn.ModuleList()
        output_channel = channels[0]
        for index, block_channel in enumerate(channels):
            input_channel = output_channel // upsample_factors[index]
            output_channel = block_channel // upsample_factors[index]
            self.up_blocks.append(
                LTXVideoUpBlock3d(
                    input_channel,
                    output_channel,
                    num_layers=5,
                    is_causal=False,
                    timestep_conditioning=True,
                    upsample_residual=upsample_residuals[index],
                    upscale_factor=upsample_factors[index],
                )
            )
        self.norm_out = LTXRMSNorm(
            3,
            eps=1e-8,
            elementwise_affine=False,
        )
        self.conv_act = nn.SiLU()
        self.conv_out = LTXVideoCausalConv3d(
            output_channel,
            self.out_channels,
            is_causal=False,
        )
        self.timestep_scale_multiplier = nn.Parameter(
            torch.tensor(1000.0, dtype=torch.float32)
        )
        self.time_embedder = LTXCombinedTimestepEmbeddings(
            output_channel * 2
        )
        self.scale_shift_table = nn.Parameter(
            torch.randn(2, output_channel) / output_channel**0.5
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.conv_in(hidden_states)
        temb = temb * self.timestep_scale_multiplier
        hidden_states = self.mid_block(hidden_states, temb)
        for up_block in self.up_blocks:
            hidden_states = up_block(hidden_states, temb)
        hidden_states = self.norm_out(
            hidden_states.movedim(1, -1)
        ).movedim(-1, 1)
        modulation = self.time_embedder(
            temb.flatten(),
            batch_size=int(hidden_states.shape[0]),
            hidden_dtype=hidden_states.dtype,
        )
        modulation = modulation.view(
            hidden_states.size(0),
            -1,
            1,
            1,
            1,
        ).unflatten(1, (2, -1))
        modulation = (
            modulation
            + self.scale_shift_table[None, ..., None, None, None]
        )
        shift, scale = modulation.unbind(dim=1)
        hidden_states = hidden_states * (1 + scale) + shift
        hidden_states = self.conv_out(self.conv_act(hidden_states))
        batch_size, _, frames, height, width = hidden_states.shape
        patch = self.patch_size
        hidden_states = hidden_states.reshape(
            batch_size,
            -1,
            1,
            patch,
            patch,
            frames,
            height,
            width,
        )
        return (
            hidden_states.permute(0, 1, 5, 2, 6, 4, 7, 3)
            .flatten(6, 7)
            .flatten(4, 5)
            .flatten(2, 3)
        )


class LTXVideoVAE(nn.Module):
    """Self-contained LTX VAE included in every training checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = LTXVideoEncoder3d()
        self.decoder = LTXVideoDecoder3d()
        self.register_buffer(
            "latents_mean",
            torch.zeros(128),
            persistent=True,
        )
        self.register_buffer(
            "latents_std",
            torch.ones(128),
            persistent=True,
        )
        self.spatial_compression_ratio = 32
        self.temporal_compression_ratio = 8
        self.config = SimpleNamespace(
            latent_channels=128,
            scaling_factor=1.0,
            scale_factor_spatial=32,
            scale_factor_temporal=8,
            spatial_compression_ratio=32,
            temporal_compression_ratio=8,
            timestep_conditioning=True,
        )

    def encode(
        self,
        sample: torch.Tensor,
        *,
        return_dict: bool = True,
    ) -> LTXEncoderOutput | tuple[LTXDiagonalGaussianDistribution]:
        posterior = LTXDiagonalGaussianDistribution(self.encoder(sample))
        if not return_dict:
            return (posterior,)
        return LTXEncoderOutput(latent_dist=posterior)

    def decode(
        self,
        latents: torch.Tensor,
        temb: torch.Tensor,
        *,
        return_dict: bool = True,
    ) -> LTXDecoderOutput | tuple[torch.Tensor]:
        sample = self.decoder(latents, temb)
        if not return_dict:
            return (sample,)
        return LTXDecoderOutput(sample=sample)
