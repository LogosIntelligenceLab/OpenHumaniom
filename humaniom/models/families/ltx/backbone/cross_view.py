"""Unsubmitted operator prototype: batch samples with producer-verified layouts."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from humaniom.models.families.ltx.components.transformer import (
    LTXAttention,
    LTXRMSNorm,
)


class LTXCrossViewGroupSpec(NamedTuple):
    """Device tensors describing views with the same neighbor cardinality."""

    view_indices: torch.Tensor
    neighbor_indices: torch.Tensor | None


class LTXCrossViewSamplePlan(NamedTuple):
    """Static cross-view layout for one sample."""

    blocks: tuple[tuple[int, int, int], ...]
    can_use_grouped_cross_view: bool
    frames_per_view: int
    group_specs: tuple[LTXCrossViewGroupSpec, ...]
    frame_spans: tuple[tuple[int, int], ...] | None = None


class LTXCrossViewBatchPlan(NamedTuple):
    """Producer-verified uniform grouping; no GPU predicates in attention."""

    views: int
    frames: int
    neighbor_indices: torch.Tensor | None


class LTXCrossViewLayoutPlan(NamedTuple):
    """Reusable cross-view layouts for every sample in one batch."""

    batch_size: int
    num_frames: int
    samples: tuple[LTXCrossViewSamplePlan, ...]
    batched_grouped: LTXCrossViewBatchPlan | None = None


def _split_blocks(values: list[int]) -> tuple[tuple[int, int, int], ...]:
    if not values:
        return ()
    blocks: list[tuple[int, int, int]] = []
    start = 0
    for index in range(1, len(values)):
        if values[index] != values[index - 1]:
            blocks.append((int(values[start]), start, index))
            start = index
    blocks.append((int(values[start]), start, len(values)))
    return tuple(blocks)


def build_ltx_cross_view_layout_plan(
    latent_view_indices: torch.Tensor,
) -> LTXCrossViewLayoutPlan:
    """Resolve one batch layout with a single device-to-host synchronization."""

    if latent_view_indices.ndim != 2:
        raise ValueError("latent_view_indices must be [B,T]")
    rows = latent_view_indices.detach().cpu().tolist()
    return build_ltx_cross_view_layout_plan_from_rows(
        rows,
        device=latent_view_indices.device,
    )


def build_ltx_cross_view_layout_plan_from_rows(
    rows: list[list[int]],
    *,
    device: torch.device,
) -> LTXCrossViewLayoutPlan:
    """Build a device plan from an already materialized batch layout."""

    batch_size = len(rows)
    num_frames = len(rows[0]) if rows else 0
    if any(len(row) != num_frames for row in rows):
        raise ValueError("Every cross-view layout row must have equal length")
    sample_plans: list[LTXCrossViewSamplePlan] = []
    for row in rows:
        blocks = tuple(
            block for block in _split_blocks(row) if int(block[0]) >= 0
        )
        view_ids = [int(view_id) for view_id, _, _ in blocks]
        block_lengths = [int(end - start) for _, start, end in blocks]
        can_group = (
            len(blocks) > 1
            and len(set(view_ids)) == len(view_ids)
            and bool(block_lengths)
            and min(block_lengths) > 0
            and len(set(block_lengths)) == 1
        )
        group_specs: tuple[LTXCrossViewGroupSpec, ...] = ()
        frames_per_view = int(block_lengths[0]) if can_group else 0
        if can_group:
            view_count = len(blocks)
            query_indices = torch.arange(
                view_count,
                device=device,
                dtype=torch.long,
            )
            neighbor_indices = torch.stack(
                [
                    torch.cat(
                        [
                            query_indices[:view_index],
                            query_indices[view_index + 1 :],
                        ]
                    )
                    for view_index in range(view_count)
                ]
            )
            group_specs = (
                LTXCrossViewGroupSpec(
                    view_indices=query_indices,
                    neighbor_indices=neighbor_indices,
                ),
            )
        sample_plans.append(
            LTXCrossViewSamplePlan(
                blocks=blocks,
                can_use_grouped_cross_view=bool(can_group),
                frames_per_view=frames_per_view,
                group_specs=group_specs,
                frame_spans=tuple((start, end) for _, start, end in blocks),
            )
        )
    batched_grouped = None
    if sample_plans and sample_plans[0].frame_spans:
        spans = sample_plans[0].frame_spans
        views = len(spans)
        frames = spans[0][1] - spans[0][0]
        canonical = tuple((i * frames, (i + 1) * frames) for i in range(views))
        if frames > 0 and views * frames == num_frames and all(
            sample.frame_spans == canonical
            and (views == 1 or sample.can_use_grouped_cross_view)
            for sample in sample_plans
        ):
            batched_grouped = LTXCrossViewBatchPlan(
                views=views, frames=frames,
                neighbor_indices=(None if views == 1
                                  else sample_plans[0].group_specs[0].neighbor_indices),
            )
    return LTXCrossViewLayoutPlan(
        batch_size=int(batch_size),
        num_frames=int(num_frames),
        samples=tuple(sample_plans),
        batched_grouped=batched_grouped,
    )


class LTXCrossViewAttentionBlock(nn.Module):
    """Attend from each view to the same latent time in neighboring views."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
    ) -> None:
        super().__init__()
        self.norm = LTXRMSNorm(
            int(hidden_size),
            eps=1e-6,
            elementwise_affine=True,
        )
        self.attn = LTXAttention(
            int(hidden_size),
            heads=int(num_heads),
            dim_head=int(hidden_size) // int(num_heads),
            cross_attention_dim=int(hidden_size),
        )
        nn.init.zeros_(self.attn.to_out[0].weight)
        if self.attn.to_out[0].bias is not None:
            nn.init.zeros_(self.attn.to_out[0].bias)
        self._batched_grouped = True

    def set_batched_grouped_attention_enabled(self, enabled: bool) -> None:
        """Enable equal-length grouped attention across query views."""

        self._batched_grouped = bool(enabled)

    @staticmethod
    def _reshape_grouped_queries(
        view_states: torch.Tensor,
        view_indices: torch.Tensor,
        frames_per_view: int,
        spatial_tokens: int,
        hidden_dim: int,
    ) -> torch.Tensor:
        gathered = view_states.index_select(0, view_indices)
        return gathered.reshape(
            int(view_indices.shape[0]) * frames_per_view,
            spatial_tokens,
            hidden_dim,
        )

    @staticmethod
    def _reshape_grouped_neighbor_context(
        view_states: torch.Tensor,
        neighbor_indices: torch.Tensor,
        frames_per_view: int,
        spatial_tokens: int,
        hidden_dim: int,
    ) -> torch.Tensor:
        group_count = int(neighbor_indices.shape[0])
        neighbor_count = int(neighbor_indices.shape[1])
        gathered = view_states.index_select(0, neighbor_indices.reshape(-1))
        gathered = gathered.reshape(
            group_count,
            neighbor_count,
            frames_per_view,
            spatial_tokens,
            hidden_dim,
        )
        gathered = gathered.permute(0, 2, 1, 3, 4)
        return gathered.reshape(
            group_count * frames_per_view,
            neighbor_count * spatial_tokens,
            hidden_dim,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        latent_view_indices: torch.Tensor | None,
        *,
        num_frames: int,
        height: int,
        width: int,
        layout_plan: LTXCrossViewLayoutPlan | None = None,
    ) -> torch.Tensor:
        """Apply a zero-initialized residual without changing token layout."""

        if latent_view_indices is None:
            return hidden_states
        if tuple(latent_view_indices.shape) != (
            int(hidden_states.shape[0]),
            int(num_frames),
        ):
            raise ValueError(
                "latent_view_indices must match batch and latent frames"
            )
        spatial = int(height) * int(width)
        if int(hidden_states.shape[1]) != int(num_frames) * spatial:
            raise ValueError("Cross-view token layout does not match latent grid")
        if layout_plan is None:
            layout_plan = build_ltx_cross_view_layout_plan(
                latent_view_indices
            )
        if (
            int(layout_plan.batch_size) != int(hidden_states.shape[0])
            or int(layout_plan.num_frames) != int(num_frames)
        ):
            raise ValueError("Cross-view layout plan does not match hidden layout")

        normalized = self.norm(hidden_states).reshape(
            int(hidden_states.shape[0]),
            int(num_frames),
            spatial,
            int(hidden_states.shape[-1]),
        )
        residual_rows: list[torch.Tensor] = []
        hidden_dim = int(hidden_states.shape[-1])
        batched = getattr(layout_plan, 'batched_grouped', None)
        if self._batched_grouped and batched is not None:
            batch = int(hidden_states.shape[0])
            views, frames = batched.views, batched.frames
            states = normalized.reshape(batch, views, frames, spatial, hidden_dim)
            queries = states.reshape(batch * views * frames, spatial, hidden_dim)
            if views == 1:
                context = queries
            else:
                context = states.index_select(1, batched.neighbor_indices.reshape(-1))
                context = context.reshape(batch, views, views - 1, frames, spatial, hidden_dim)
                context = context.permute(0, 1, 3, 2, 4, 5).reshape(
                    batch * views * frames, (views - 1) * spatial, hidden_dim)
            residual = self.attn(queries, encoder_hidden_states=context).to(states)
            return hidden_states + residual.reshape_as(hidden_states)
        for batch_index, sample_plan in enumerate(layout_plan.samples):
            # Camera identities remain in blocks for semantic consumers. Attention
            # only reads spans, so unused identities do not become compiler guards.
            spans = sample_plan.frame_spans
            if spans is None:
                spans = tuple((start, end) for _, start, end in sample_plan.blocks)
            if not spans:
                residual_rows.append(torch.zeros_like(normalized[batch_index]))
                continue
            if sample_plan.can_use_grouped_cross_view:
                frames_per_view = int(sample_plan.frames_per_view)
                view_states = torch.stack(
                    [
                        normalized[batch_index, start:end]
                        for start, end in spans
                    ],
                    dim=0,
                )
                view_outputs = torch.zeros_like(view_states)
                if self._batched_grouped:
                    for group_spec in sample_plan.group_specs:
                        queries = self._reshape_grouped_queries(
                            view_states,
                            group_spec.view_indices,
                            frames_per_view,
                            spatial,
                            hidden_dim,
                        )
                        if group_spec.neighbor_indices is None:
                            context = queries
                        else:
                            context = self._reshape_grouped_neighbor_context(
                                view_states,
                                group_spec.neighbor_indices,
                                frames_per_view,
                                spatial,
                                hidden_dim,
                            )
                        output = self.attn(
                            queries,
                            encoder_hidden_states=context,
                        ).to(view_outputs)
                        output = output.reshape(
                            int(group_spec.view_indices.shape[0]),
                            frames_per_view,
                            spatial,
                            hidden_dim,
                        )
                        view_outputs = view_outputs.index_copy(
                            0,
                            group_spec.view_indices,
                            output,
                        )
                else:
                    per_view_outputs: list[torch.Tensor] = []
                    for view_index in range(len(spans)):
                        neighbors = [
                            index
                            for index in range(len(spans))
                            if index != view_index
                        ]
                        query = view_states[view_index]
                        context = (
                            view_states[neighbors]
                            .permute(1, 0, 2, 3)
                            .reshape(
                                frames_per_view,
                                len(neighbors) * spatial,
                                hidden_dim,
                            )
                            if neighbors
                            else query
                        )
                        per_view_outputs.append(
                            self.attn(
                                query,
                                encoder_hidden_states=context,
                            ).to(view_outputs)
                        )
                    view_outputs = torch.stack(per_view_outputs, dim=0)
                sample_chunks: list[torch.Tensor] = []
                cursor = 0
                for view_index, (start, end) in enumerate(spans):
                    if cursor < start:
                        sample_chunks.append(
                            torch.zeros_like(
                                normalized[batch_index, cursor:start]
                            )
                        )
                    sample_chunks.append(view_outputs[view_index])
                    cursor = end
                if cursor < int(num_frames):
                    sample_chunks.append(
                        torch.zeros_like(
                            normalized[batch_index, cursor:int(num_frames)]
                        )
                    )
                residual_rows.append(torch.cat(sample_chunks, dim=0))
                continue

            # Irregular layouts keep a safe per-block self-attention fallback.
            sample_chunks = []
            cursor = 0
            for start, end in spans:
                if end <= start:
                    continue
                if cursor < start:
                    sample_chunks.append(
                        torch.zeros_like(
                            normalized[batch_index, cursor:start]
                        )
                    )
                query = normalized[batch_index, start:end]
                sample_chunks.append(
                    self.attn(
                        query,
                        encoder_hidden_states=query,
                    ).to(normalized)
                )
                cursor = end
            if cursor < int(num_frames):
                sample_chunks.append(
                    torch.zeros_like(
                        normalized[batch_index, cursor:int(num_frames)]
                    )
                )
            residual_rows.append(
                torch.cat(sample_chunks, dim=0)
                if sample_chunks
                else torch.zeros_like(normalized[batch_index])
            )
        residual = torch.stack(residual_rows, dim=0)
        return hidden_states + residual.reshape_as(hidden_states)


__all__ = [
    "LTXCrossViewAttentionBlock",
    "LTXCrossViewGroupSpec",
    "LTXCrossViewLayoutPlan",
    "LTXCrossViewSamplePlan",
    "build_ltx_cross_view_layout_plan",
    "build_ltx_cross_view_layout_plan_from_rows",
]
