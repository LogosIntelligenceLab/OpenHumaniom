"""LTX video backbone assembly and multiview latent IO."""

from __future__ import annotations

from collections import OrderedDict
import warnings

import torch
from torch import nn

from humaniom.models.families.ltx.backbone.latent_codec import (
    denormalize_latents,
    latent_frames_for_video_frames,
    normalize_latents,
    pack_latents,
    unpack_latents,
)
from humaniom.models.families.ltx.backbone.cross_view import (
    LTXCrossViewAttentionBlock,
    LTXCrossViewLayoutPlan,
    build_ltx_cross_view_layout_plan_from_rows,
)
from humaniom.models.families.ltx.components.transformer import LTXVideoTransformer
from humaniom.models.families.ltx.components.vae import (
    LTXDecoderOutput,
    LTXDiagonalGaussianDistribution,
    LTXEncoderOutput,
    LTXVideoVAE,
)


class _LTXTinyVideoVAE(nn.Module):
    """Small VAE fixture used only by ``ltx_variant=test_tiny``."""

    def __init__(self, latent_channels: int) -> None:
        super().__init__()
        from types import SimpleNamespace

        self._encoder_output_cls = LTXEncoderOutput
        self._decoder_output_cls = LTXDecoderOutput
        self._distribution_cls = LTXDiagonalGaussianDistribution
        self.encoder_proj = nn.Conv3d(3, 2 * latent_channels, kernel_size=1)
        self.decoder_proj = nn.Conv3d(latent_channels, 3, kernel_size=1)
        self.register_buffer("latents_mean", torch.zeros(latent_channels))
        self.register_buffer("latents_std", torch.ones(latent_channels))
        self.spatial_compression_ratio = 1
        self.temporal_compression_ratio = 1
        self.config = SimpleNamespace(
            latent_channels=latent_channels,
            scaling_factor=1.0,
            scale_factor_spatial=1,
            scale_factor_temporal=1,
            spatial_compression_ratio=1,
            temporal_compression_ratio=1,
            timestep_conditioning=True,
        )

    @property
    def encoder(self) -> nn.Module:
        """Expose the native encoder boundary without registering a second alias."""
        return self.encoder_proj

    def encode(self, sample: torch.Tensor):
        return self._encoder_output_cls(
            latent_dist=self._distribution_cls(self.encoder_proj(sample))
        )

    def decode(self, latents: torch.Tensor, temb: torch.Tensor):
        del temb
        return self._decoder_output_cls(sample=self.decoder_proj(latents))


class LTXVideoBackbone(nn.Module):
    """Checkpoint-contained LTX transformer, VAE, and view embeddings."""

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.latent_channels = int(config.latent_channels)
        self.transformer = LTXVideoTransformer(
            in_channels=int(config.transformer_in_channels),
            out_channels=int(config.transformer_out_channels),
            patch_size=int(config.transformer_patch_size),
            patch_size_t=int(config.transformer_patch_size_t),
            num_attention_heads=int(config.transformer_num_attention_heads),
            attention_head_dim=int(config.transformer_attention_head_dim),
            cross_attention_dim=int(config.transformer_cross_attention_dim),
            num_layers=int(config.transformer_num_layers),
            caption_channels=int(config.transformer_caption_channels),
        )
        self.transformer.gradient_checkpointing = bool(
            config.transformer_gradient_checkpointing
        )
        if str(config.ltx_variant) == "test_tiny":
            self.vae = _LTXTinyVideoVAE(self.latent_channels)
        else:
            self.vae = LTXVideoVAE()
        self._compiled_vae_encode = None
        self.view_embedding = None
        if bool(config.use_view_embedding):
            self.view_embedding = nn.Embedding(
                int(config.max_view_embeddings),
                int(config.view_embedding_dim),
            )
            nn.init.trunc_normal_(self.view_embedding.weight, std=0.02)
        self.cross_view_block_indices: list[int] = []
        self.cross_view_blocks: nn.ModuleList | None = None
        self._cross_view_block_positions: dict[int, int] = {}
        self._cross_view_layout_plan_cache: OrderedDict[
            tuple[str, tuple[tuple[int, ...], ...]],
            LTXCrossViewLayoutPlan,
        ] = OrderedDict()
        self._cross_view_layout_plan_cache_max_entries = 16
        if bool(config.use_cross_view_attention):
            self.cross_view_block_indices = sorted(
                {int(index) for index in config.cross_view_attention_layers}
            )
            invalid = [
                index
                for index in self.cross_view_block_indices
                if index < 0 or index >= int(config.transformer_num_layers)
            ]
            if invalid:
                raise ValueError(
                    "cross_view_attention_layers contains invalid indices: "
                    + ", ".join(str(index) for index in invalid)
                )
            hidden_size = (
                int(config.transformer_num_attention_heads)
                * int(config.transformer_attention_head_dim)
            )
            self.cross_view_blocks = nn.ModuleList(
                [
                    LTXCrossViewAttentionBlock(
                        hidden_size=hidden_size,
                        num_heads=int(config.transformer_num_attention_heads),
                    )
                    for _ in self.cross_view_block_indices
                ]
            )
            self._cross_view_block_positions = {
                int(layer_index): int(position)
                for position, layer_index in enumerate(
                    self.cross_view_block_indices
                )
            }
            for block in self.cross_view_blocks:
                block.set_batched_grouped_attention_enabled(
                    bool(config.batched_grouped_cross_view_attention)
                )
        from humaniom.models.families.ltx.components.transformer import LTXAttention
        for module in self.modules():
            if isinstance(module, LTXAttention):
                module.attention_backend = getattr(config, "attention_backend", "sdpa")
        if bool(config.freeze_vae):
            self.vae.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    def get_cross_view_layout_plan(
        self,
        latent_view_indices: torch.Tensor | None,
    ) -> LTXCrossViewLayoutPlan | None:
        """Resolve one shared layout plan for every cross-view layer."""

        if latent_view_indices is None or self.cross_view_blocks is None:
            return None
        if latent_view_indices.ndim != 2:
            raise ValueError("latent_view_indices must be [B,T]")
        rows = latent_view_indices.detach().cpu().tolist()
        row_key = tuple(
            tuple(int(value) for value in row)
            for row in rows
        )
        cache_key = (str(latent_view_indices.device), row_key)
        cached = self._cross_view_layout_plan_cache.get(cache_key)
        if cached is not None:
            self._cross_view_layout_plan_cache.move_to_end(cache_key)
            return cached
        plan = build_ltx_cross_view_layout_plan_from_rows(
            rows,
            device=latent_view_indices.device,
        )
        self._cross_view_layout_plan_cache[cache_key] = plan
        self._cross_view_layout_plan_cache.move_to_end(cache_key)
        while (
            len(self._cross_view_layout_plan_cache)
            > int(self._cross_view_layout_plan_cache_max_entries)
        ):
            self._cross_view_layout_plan_cache.popitem(last=False)
        return plan

    @staticmethod
    def _normalize_view_indices(
        view_indices: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if view_indices is None:
            return None
        if view_indices.ndim == 1:
            view_indices = view_indices.unsqueeze(0)
        if view_indices.ndim != 2:
            raise ValueError(
                "view_indices must be [B,T] or [T], got "
                f"{tuple(view_indices.shape)}"
            )
        return view_indices

    @staticmethod
    def _split_view_blocks(
        view_indices: torch.Tensor,
    ) -> list[tuple[int, int, int]]:
        values = view_indices.detach().cpu().tolist()
        if not values:
            return []
        blocks: list[tuple[int, int, int]] = []
        start = 0
        for index in range(1, len(values)):
            if values[index] != values[index - 1]:
                blocks.append((int(values[start]), start, index))
                start = index
        blocks.append((int(values[start]), start, len(values)))
        return blocks

    @staticmethod
    def _match_num_frames(
        frames: torch.Tensor,
        target_frames: int,
    ) -> torch.Tensor:
        current = int(frames.shape[2])
        target = int(target_frames)
        if current == target:
            return frames
        if current < target:
            padding = frames[:, :, -1:].expand(
                -1,
                -1,
                target - current,
                -1,
                -1,
            )
            return torch.cat([frames, padding], dim=2)
        return frames[:, :, :target]

    def _num_latent_frames_for_frames(self, num_frames: int) -> int:
        return latent_frames_for_video_frames(
            int(num_frames),
            temporal_compression_ratio=int(
                self.vae.temporal_compression_ratio
            ),
        )

    def build_latent_view_indices(
        self,
        view_indices: torch.Tensor | None,
    ) -> torch.Tensor | None:
        view_indices = self._normalize_view_indices(view_indices)
        if view_indices is None:
            return None
        rows: list[torch.Tensor] = []
        expected_length: int | None = None
        for row in view_indices:
            chunks = [
                torch.full(
                    (self._num_latent_frames_for_frames(end - start),),
                    view_id,
                    device=row.device,
                    dtype=row.dtype,
                )
                for view_id, start, end in self._split_view_blocks(row)
            ]
            latent_row = torch.cat(chunks) if chunks else row.new_empty(0)
            if expected_length is None:
                expected_length = int(latent_row.shape[0])
            elif expected_length != int(latent_row.shape[0]):
                raise ValueError(
                    "Every sample must map to the same latent-frame count"
                )
            rows.append(latent_row)
        return torch.stack(rows)

    def encode_video(
        self,
        video: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Encode one-view videos and normalize with checkpoint statistics."""

        parameter = next(self.vae.parameters())
        video = video.to(device=parameter.device, dtype=parameter.dtype)
        with torch.inference_mode():
            if self._compiled_vae_encode is not None:
                try:
                    posterior_parameters = self._compiled_vae_encode(video)
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception as error:
                    warnings.warn(
                        "LTX VAE encode compilation failed at runtime; "
                        f"falling back to eager encode: {error}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self._compiled_vae_encode = None
                    posterior = self.vae.encode(video).latent_dist
                else:
                    posterior = LTXDiagonalGaussianDistribution(
                        posterior_parameters
                    )
            else:
                posterior = self.vae.encode(video).latent_dist
            latents = (
                posterior.mode()
                if bool(deterministic)
                else self._select_vae_latents(posterior)
            )
        return normalize_latents(
            latents,
            self.vae.latents_mean,
            self.vae.latents_std,
        )

    def _encode_vae_posterior_parameters(
        self,
        video: torch.Tensor,
    ) -> torch.Tensor:
        """Run only the deterministic VAE encoder inside a compiled graph."""

        return self.vae.encode(video).latent_dist.parameters

    def _select_vae_latents(
        self,
        posterior: LTXDiagonalGaussianDistribution,
    ) -> torch.Tensor:
        """Sample the posterior eagerly so RNG state is never graph-captured."""

        if bool(self.config.sample_posterior) and self.training:
            return posterior.sample()
        return posterior.mode()

    def _maybe_compile_vae_encode(self) -> None:
        """Compile the frozen VAE encode path when explicitly enabled."""

        if not bool(getattr(self.config, "compile_vae_encode", False)):
            return
        if self._compiled_vae_encode is not None:
            return
        if not hasattr(torch, "compile"):
            return
        try:
            self._compiled_vae_encode = torch.compile(
                self._encode_vae_posterior_parameters,
                fullgraph=False,
                options={
                    "triton.cudagraphs": False,
                    "emulate_precision_casts": True,
                    "layout_optimization": False,
                },
            )
        except Exception as error:
            warnings.warn(
                "Unable to compile LTX VAE encode; using eager encode: "
                f"{error}",
                RuntimeWarning,
                stacklevel=2,
            )
            self._compiled_vae_encode = None

    @torch.inference_mode()
    def encode_multiview_video(
        self,
        video: torch.Tensor,
        view_indices: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Batch equal-length camera blocks through the VAE."""

        view_indices = self._normalize_view_indices(view_indices)
        if video.ndim != 5:
            raise ValueError(
                f"video must be [B,C,T,H,W], got {tuple(video.shape)}"
            )
        if view_indices is None:
            return self.encode_video(
                video,
                deterministic=bool(deterministic),
            ), None
        if tuple(view_indices.shape) != (
            int(video.shape[0]),
            int(video.shape[2]),
        ):
            raise ValueError("video/view_indices batch or time mismatch")

        batch_size = int(video.shape[0])
        sample_latent_chunks: list[list[torch.Tensor | None]] = []
        sample_view_chunks: list[list[torch.Tensor | None]] = []
        grouped_chunks: dict[int, list[tuple[int, int, int, int]]] = {}

        for batch_index in range(int(video.shape[0])):
            blocks = self._split_view_blocks(view_indices[batch_index])
            sample_latent_chunks.append([None] * len(blocks))
            sample_view_chunks.append([None] * len(blocks))
            for block_order, (view_id, start, end) in enumerate(blocks):
                grouped_chunks.setdefault(int(end - start), []).append(
                    (batch_index, block_order, int(view_id), int(start))
                )

        for num_frames, block_specs in grouped_chunks.items():
            batched_video = torch.cat(
                [
                    video[
                        batch_index : batch_index + 1,
                        :,
                        start : start + num_frames,
                    ]
                    for batch_index, _, _, start in block_specs
                ],
                dim=0,
            )
            batched_latents = self.encode_video(
                batched_video,
                deterministic=bool(deterministic),
            )
            for block_index, (
                batch_index,
                block_order,
                view_id,
                _,
            ) in enumerate(block_specs):
                latent_chunk = batched_latents[
                    block_index : block_index + 1
                ]
                sample_latent_chunks[batch_index][block_order] = latent_chunk
                sample_view_chunks[batch_index][block_order] = torch.full(
                    (int(latent_chunk.shape[2]),),
                    view_id,
                    device=view_indices.device,
                    dtype=view_indices.dtype,
                )

        rows: list[torch.Tensor] = []
        view_rows: list[torch.Tensor] = []
        expected_shape: tuple[int, ...] | None = None
        for batch_index in range(batch_size):
            latent_chunks = sample_latent_chunks[batch_index]
            id_chunks = sample_view_chunks[batch_index]
            if not latent_chunks:
                raise ValueError(
                    "Every multiview sample must contain at least one view"
                )
            if any(chunk is None for chunk in latent_chunks) or any(
                chunk is None for chunk in id_chunks
            ):
                raise RuntimeError(
                    "Incomplete LTX multiview latent assembly for batch index "
                    f"{batch_index}"
                )
            latents = torch.cat(
                [chunk for chunk in latent_chunks if chunk is not None],
                dim=2,
            )
            latent_ids = torch.cat(
                [chunk for chunk in id_chunks if chunk is not None],
                dim=0,
            )
            shape = tuple(int(value) for value in latents.shape[1:])
            if expected_shape is None:
                expected_shape = shape
            elif shape != expected_shape:
                raise ValueError(
                    "Every sample must map to the same multiview latent shape"
                )
            rows.append(latents.squeeze(0))
            view_rows.append(latent_ids)
        return torch.stack(rows), torch.stack(view_rows)

    @torch.inference_mode()
    def decode_latents(
        self,
        latents: torch.Tensor,
        *,
        target_num_frames: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Denormalize and decode LTX latents."""

        parameter = next(self.vae.parameters())
        latents = denormalize_latents(
            latents,
            self.vae.latents_mean,
            self.vae.latents_std,
        ).to(device=parameter.device, dtype=parameter.dtype)
        timestep = torch.full(
            (int(latents.shape[0]),),
            float(self.config.vae_decode_timestep),
            device=latents.device,
            dtype=latents.dtype,
        )
        noise_scale = float(self.config.vae_decode_noise_scale)
        if noise_scale:
            latents = (
                (1.0 - noise_scale) * latents
                + noise_scale
                * torch.randn(
                    latents.shape,
                    device=latents.device,
                    dtype=latents.dtype,
                    generator=generator,
                )
            )
        frames = self.vae.decode(latents, timestep).sample
        if target_num_frames is not None:
            frames = self._match_num_frames(frames, target_num_frames)
        return frames

    @torch.inference_mode()
    def decode_multiview_latents(
        self,
        latents: torch.Tensor,
        view_indices: torch.Tensor | None = None,
        *,
        target_num_frames: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Decode camera blocks independently and restore raw-frame layout."""

        view_indices = self._normalize_view_indices(view_indices)
        if view_indices is None:
            return self.decode_latents(
                latents,
                target_num_frames=target_num_frames,
                generator=generator,
            )
        if int(view_indices.shape[0]) == 1 and int(latents.shape[0]) > 1:
            view_indices = view_indices.expand(int(latents.shape[0]), -1)
        latent_view_indices = self.build_latent_view_indices(view_indices)
        if (
            latent_view_indices is None
            or int(latent_view_indices.shape[1]) != int(latents.shape[2])
        ):
            raise ValueError("Raw and latent multiview layouts do not match")
        rows: list[torch.Tensor] = []
        for batch_index in range(int(latents.shape[0])):
            raw_blocks = self._split_view_blocks(view_indices[batch_index])
            latent_blocks = self._split_view_blocks(
                latent_view_indices[batch_index]
            )
            chunks: list[torch.Tensor] = []
            for raw_block, latent_block in zip(
                raw_blocks,
                latent_blocks,
                strict=True,
            ):
                raw_view, raw_start, raw_end = raw_block
                latent_view, latent_start, latent_end = latent_block
                if raw_view != latent_view:
                    raise ValueError("Raw and latent view identities differ")
                chunks.append(
                    self.decode_latents(
                        latents[
                            batch_index : batch_index + 1,
                            :,
                            latent_start:latent_end,
                        ],
                        target_num_frames=raw_end - raw_start,
                        generator=generator,
                    )
                )
            rows.append(torch.cat(chunks, dim=2).squeeze(0))
        decoded = torch.stack(rows)
        if target_num_frames is not None:
            decoded = self._match_num_frames(decoded, target_num_frames)
        return decoded

    def apply_view_embedding(
        self,
        latents: torch.Tensor,
        latent_view_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        """Concatenate learned view identity channels before token projection."""

        if self.view_embedding is None:
            return latents
        if latent_view_indices is None:
            latent_view_indices = torch.zeros(
                (int(latents.shape[0]), int(latents.shape[2])),
                device=latents.device,
                dtype=torch.long,
            )
        else:
            # Trainer-side VAE encoding intentionally runs under inference mode.
            # Re-materialize the integer layout before a trainable embedding saves
            # it for backward; `.to(...)` alone can return the inference tensor.
            latent_view_indices = latent_view_indices.clone()
        embeddings = self.view_embedding(
            latent_view_indices.to(device=latents.device, dtype=torch.long)
        ).to(dtype=latents.dtype)
        embeddings = embeddings.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)
        embeddings = embeddings.expand(
            -1,
            -1,
            -1,
            int(latents.shape[3]),
            int(latents.shape[4]),
        )
        if bool(self.config.concat_view_embedding):
            return torch.cat([latents, embeddings], dim=1)
        if int(embeddings.shape[1]) != int(latents.shape[1]):
            raise ValueError(
                "Additive view embeddings must match latent channels"
            )
        return latents + embeddings

    def pack_video_tokens(
        self,
        latents: torch.Tensor,
        latent_view_indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply view embeddings and pack LTX video tokens."""

        hidden_states = self.apply_view_embedding(
            latents,
            latent_view_indices,
        )
        return pack_latents(
            hidden_states,
            patch_size=int(self.config.transformer_patch_size),
            patch_size_t=int(self.config.transformer_patch_size_t),
        ), hidden_states

    def unpack_video_tokens(
        self,
        tokens: torch.Tensor,
        *,
        num_frames: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Unpack predicted latent velocity tokens."""

        return unpack_latents(
            tokens,
            num_frames=int(num_frames),
            height=int(height),
            width=int(width),
            patch_size=int(self.config.transformer_patch_size),
            patch_size_t=int(self.config.transformer_patch_size_t),
        )
