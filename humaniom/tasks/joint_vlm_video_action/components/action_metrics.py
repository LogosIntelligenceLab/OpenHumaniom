"""Action metric and loss-group helpers for video-action training.

This module owns eval/action logging helpers that are shared by training loss
and open-loop evaluation. It does not sample actions, mutate model state, or
write files; callers pass tensors that are already on the intended device.
"""

from __future__ import annotations

import torch

from humaniom.contracts.action import HAND_JOINT_ACTION_LAYOUT, action_metric_groups, get_action_layout
from humaniom.utils.env import get_project_env


class VideoActionMetricsMixin:
    """Mixin for action evaluation steps and action-dimension grouping."""

    def _get_action_eval_steps(self) -> int:
        """Return the denoising step count used by action/video eval sampling."""
        denoised_steps = int(getattr(self.args, "eval_video_denoised_steps", 0) or 0)
        if denoised_steps > 0:
            return denoised_steps
        return 25

    _FM_LOSS_GROUPS = ("pos", "rot", "gripper", "joint", "hand", "left_hand", "right_hand", "waist")

    @staticmethod
    def _action_group_indices(
        action_dim: int,
        *,
        action_dim_mask: torch.Tensor | None = None,
        action_format: str | None = None,
        action_layout: str | None = None,
    ) -> dict[str, list[int]]:
        """Best-effort split of action dims into semantic metric groups.

        `action_dim_mask` may be `[D]`, `[B,D]`, or any tensor whose last dim is
        `D`; truthy entries mark valid action dimensions. When `action_format`
        is omitted, `HUMANIOM_ACTION_FORMAT` decides whether a
        compact 7D/14D action should be interpreted as eef or joint layout.
        """
        d = int(action_dim)
        empty: dict[str, list[int]] = {
            "pos": [],
            "rot": [],
            "gripper": [],
            "joint": [],
            "hand": [],
            "left_hand": [],
            "right_hand": [],
            "waist": [],
            "other": [],
        }
        if d <= 0:
            return empty

        if action_format is None:
            action_format = str(get_project_env("ACTION_FORMAT", "eef")).strip().lower()
        else:
            action_format = str(action_format).strip().lower()
        is_joint = action_format in ("joint", "joints")

        # Infer effective dim span from mask
        m_any = None
        if action_dim_mask is not None and torch.is_tensor(action_dim_mask):
            m = action_dim_mask.detach()
            if m.ndim == 1:
                m_any = m.to(torch.bool)
            elif m.ndim == 2:
                m_any = m.to(torch.bool).any(dim=0)
            else:
                m_any = m.reshape(-1, m.shape[-1]).to(torch.bool).any(dim=0)
            if int(m_any.numel()) != d:
                if int(m_any.numel()) > d:
                    m_any = m_any[:d]
                else:
                    m_any = torch.cat([m_any, torch.zeros(d - int(m_any.numel()), dtype=torch.bool, device=m_any.device)])

        eff = d
        if m_any is not None and bool(m_any.any().item()):
            eff = int(torch.nonzero(m_any, as_tuple=False).max().item()) + 1

        # Padded compact samples retain their effective-dimension interpretation.
        declared_layout = action_layout
        if (declared_layout is not None and get_action_layout(declared_layout).dim > eff
                and (declared_layout != HAND_JOINT_ACTION_LAYOUT or eff in (7, 14))):
            declared_layout = None
        groups = action_metric_groups(
            action_layout=declared_layout,
            action_dim=d,
            effective_dim=eff,
            action_format="joint" if is_joint else action_format,
        )
        if eff in (7, 14):
            return {name: list(indices) for name, indices in groups.items()}

        def _active(indices: tuple[int, ...]) -> list[int]:
            if m_any is None:
                return list(indices)
            return [index for index in indices if bool(m_any[index])]

        filtered = {
            name: _active(indices)
            for name, indices in groups.items()
            if name != "other"
        }
        used = {
            index
            for name, indices in filtered.items()
            if name not in {"left_hand", "right_hand"}
            for index in indices
        }
        filtered["other"] = [index for index in range(d) if index not in used]
        return filtered

    def _decompose_action_loss_by_group(
        self,
        action_raw_sqerr: torch.Tensor,
        action_mask: torch.Tensor,
        action_dim_mask: torch.Tensor | None,
        action_formats: list | None,
    ) -> dict[str, torch.Tensor | None]:
        """Per-sample action group loss decomposition (auxiliary log only).

        Inputs are shaped `[B,T,D]`. `action_mask` is numeric with 1.0 for valid
        action elements and 0.0 for padded/disabled elements. The returned values
        are detached raw MSE scalars and intentionally do not include scheduler
        weighting.

        Outputs raw per-group MSE **without** scheduler weight, matching VLA's
        fm_loss_pos/rot/gripper/joint/hand/waist semantics. Dimension-mask reads
        and group-mask assembly stay on CPU after one metadata transfer. Group
        totals return together; all resulting scalars remain detached logs.
        """
        names = tuple(self._FM_LOSS_GROUPS)
        result: dict[str, torch.Tensor | None] = {f"fm_loss_{name}": None for name in names}
        try:
            batch, _, dim = action_raw_sqerr.shape
            # Python grouping must not read individual CUDA entries or enqueue
            # one device write for each active dimension.
            metadata = action_dim_mask.detach().cpu() if torch.is_tensor(action_dim_mask) else action_dim_mask
            masks = torch.zeros((len(names), batch, dim), dtype=torch.bool, device="cpu")
            for index in range(batch):
                row = metadata[index] if metadata is not None else None
                action_format = action_formats[index] if action_formats is not None and index < len(action_formats) else None
                groups = self._action_group_indices(dim, action_dim_mask=row,
                    action_format=action_format,
                    action_layout=getattr(getattr(self, "args", None), "action_layout", None))
                for group_index, name in enumerate(names):
                    indices = groups.get(name, [])
                    if indices:
                        masks[group_index, index, indices] = True
            masks = masks.to(action_raw_sqerr.device)
            # Log-only values do not need an autograd graph.
            with torch.no_grad():
                weights = [action_mask * mask[:, None, :].to(dtype=action_mask.dtype) for mask in masks]
                totals = [weight.sum() for weight in weights]
                host_totals = torch.stack(totals).cpu().tolist() if totals else []
                for name, weight, total, host_total in zip(names, weights, totals, host_totals):
                    if float(host_total) > 0:
                        result[f"fm_loss_{name}"] = ((action_raw_sqerr * weight).sum() / total).detach()
        except Exception:
            result = {f"fm_loss_{name}": None for name in names}
        return result
