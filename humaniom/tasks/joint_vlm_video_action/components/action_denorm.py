"""Action denormalization helpers for video-action evaluation.

The mixin in this module only resolves dataset statistics and converts generated
or ground-truth action tensors back to metric space. It does not alter training
targets, action losses, or dataset normalization state.
"""

from __future__ import annotations

import torch
from torch.utils.data import ConcatDataset, Subset


class VideoActionDenormMixin:
    """Mixin that restores normalized actions for open-loop/eval metrics."""

    @staticmethod
    def _iter_action_denorm_datasets(dataset):
        """Yield dataset leaves that may carry action normalization statistics."""

        seen: set[int] = set()
        pending = [dataset]
        while pending:
            ds = pending.pop()
            if ds is None:
                continue
            ds_id = id(ds)
            if ds_id in seen:
                continue
            seen.add(ds_id)
            yield ds
            if isinstance(ds, Subset):
                pending.append(ds.dataset)
                continue
            if isinstance(ds, ConcatDataset):
                pending.extend(reversed(list(ds.datasets)))
            for name in ('_action_dataset', 'base_dataset'):
                child = getattr(ds, name, None)
                if child is not None:
                    pending.append(child)
            sources = getattr(ds, "sources", None) or []
            for source in reversed(list(sources)):
                child = getattr(source, "dataset", None)
                if child is not None:
                    pending.append(child)

    def _get_action_denorm_datasets(self):
        """Return unique train/eval dataset leaves that expose norm statistics."""

        out = []
        seen: set[int] = set()
        for dataset in (self.eval_dataset, self.train_dataset):
            for ds in self._iter_action_denorm_datasets(dataset):
                if not hasattr(ds, "lerobot_dataset"):
                    continue
                ds_id = id(ds)
                if ds_id in seen:
                    continue
                seen.add(ds_id)
                out.append(ds)
        return out

    def _lookup_action_denorm_spec(self, repo_id: str | None, *,
                                  robot_name: str | None = None, source_yaml: str | None = None) -> dict | None:
        """Resolve the denormalization spec for one repo id.

        The returned spec mirrors the old trainer contract: either q-range
        parameters with optional gripper inversion, mean/std statistics, or
        `None` when no matching statistics are available.
        """

        requested_robot = robot_name

        def _spec_from_stats_source(stats_source, *, robot_name: str | None) -> dict | None:
            """Build one denorm spec from a LeRobot stats holder.

            Returns a small dict consumed by metric-only denormalization. This
            helper does not mutate the stats holder or dataset state.
            """
            if stats_source is None:
                return None
            scoped_norm = getattr(stats_source, '_scoped_norm_artifact', None)
            if scoped_norm is not None:
                from humaniom.data.action.norm_groups import scoped_robot_statistics, effective_action_norm_scale

                _, stats = scoped_robot_statistics(scoped_norm, robot_name=robot_name, source_yaml=source_yaml)
                std = effective_action_norm_scale(stats['std'])
                return {'mode': 'mean_std', 'mean': stats['mean'], 'std': std}
            if bool(getattr(stats_source, "_use_qrange", False)):
                qrange = None
                if robot_name and robot_name in getattr(stats_source, "qrange_by_robot", {}):
                    qrange = stats_source.qrange_by_robot.get(robot_name)
                elif getattr(stats_source, "qrange_global", None) is not None:
                    qrange = stats_source.qrange_global
                if qrange is None:
                    return None
                invert = False
                if robot_name and robot_name in getattr(stats_source, "gripper_invert_by_robot", {}):
                    invert = bool(stats_source.gripper_invert_by_robot.get(robot_name))
                elif "global" in getattr(stats_source, "gripper_invert_by_robot", {}):
                    invert = bool(stats_source.gripper_invert_by_robot.get("global"))
                indices = None
                if robot_name and robot_name in getattr(stats_source, "gripper_indices_by_robot", {}):
                    indices = stats_source.gripper_indices_by_robot.get(robot_name)
                elif "global" in getattr(stats_source, "gripper_indices_by_robot", {}):
                    indices = stats_source.gripper_indices_by_robot.get("global")
                if invert and not indices:
                    indices = [6, 13]
                return {
                    "mode": "qrange",
                    "q_low": qrange[0],
                    "q_high": qrange[1],
                    "invert_gripper": invert,
                    "gripper_indices": list(indices or []),
                }

            stats = None
            if robot_name and robot_name in getattr(stats_source, "stats_by_robot", {}):
                stats = stats_source.stats_by_robot.get(robot_name)
            if stats is None:
                stats = getattr(stats_source, "stats_global", None)
            if not isinstance(stats, dict):
                return None
            action_stats = stats.get("action", stats)
            if not isinstance(action_stats, dict):
                return None
            if "mean" not in action_stats or "std" not in action_stats:
                return None
            return {
                "mode": "mean_std",
                "mean": action_stats["mean"],
                "std": action_stats["std"],
            }

        for dataset in self._get_action_denorm_datasets():
            lerobot_ds = getattr(dataset, "lerobot_dataset", None)
            norm_repo_id = str(repo_id) if repo_id is not None else None
            if norm_repo_id and lerobot_ds is not None and hasattr(lerobot_ds, "_norm_repo_id"):
                try:
                    norm_repo_id = lerobot_ds._norm_repo_id(norm_repo_id)
                except Exception:
                    pass

            robot_name = requested_robot
            repo_to_robot = getattr(lerobot_ds, "_repo_id_to_robot_name", None) or {}
            if norm_repo_id and not robot_name:
                robot_name = repo_to_robot.get(norm_repo_id)

            spec = _spec_from_stats_source(lerobot_ds, robot_name=robot_name)
            if spec is not None:
                return spec


        return None

    def _denormalize_actions_for_metrics(
        self,
        actions: torch.Tensor,
        repo_ids: list[str | None] | None,
        action_dim_mask: torch.Tensor | None = None,
        *,
        source_yamls: list[str | None] | None = None,
        robot_names: list[str | None] | None = None,
    ) -> torch.Tensor:
        """Convert action tensors from normalized training space to metric space.

        `actions` keeps the original batch/time/action-dim layout. Optional
        `action_dim_mask` is applied after denormalization to preserve the
        previous metric behavior for padded or unused action dimensions.
        """

        if not torch.is_tensor(actions):
            return actions
        output = actions.detach().clone().float()
        batch_size = int(output.shape[0])
        if repo_ids is None:
            repo_ids = [None] * batch_size
        for batch_idx in range(batch_size):
            spec = self._lookup_action_denorm_spec(repo_ids[batch_idx] if batch_idx < len(repo_ids) else None,
                robot_name=robot_names[batch_idx] if robot_names and batch_idx < len(robot_names) else None,
                source_yaml=source_yamls[batch_idx] if source_yamls and batch_idx < len(source_yamls) else None)
            if spec is None:
                continue
            action_dim = int(output.shape[-1])
            if spec["mode"] == "qrange":
                cur = output[batch_idx]
                q_low = torch.as_tensor(spec["q_low"], device=cur.device, dtype=cur.dtype).reshape(-1)
                q_high = torch.as_tensor(spec["q_high"], device=cur.device, dtype=cur.dtype).reshape(-1)
                if int(q_low.numel()) < action_dim or int(q_high.numel()) < action_dim:
                    continue
                q_low = q_low[:action_dim]
                q_high = q_high[:action_dim]
                if bool(spec.get("invert_gripper", False)):
                    for index in spec.get("gripper_indices", []):
                        if 0 <= int(index) < action_dim:
                            cur[..., int(index)] = -cur[..., int(index)]
                output[batch_idx] = ((cur + 1.0) * 0.5) * (q_high - q_low) + q_low
                continue

            mean = torch.as_tensor(spec["mean"], device=output.device, dtype=output.dtype).reshape(-1)
            std = torch.as_tensor(spec["std"], device=output.device, dtype=output.dtype).reshape(-1)
            if int(mean.numel()) < action_dim or int(std.numel()) < action_dim:
                continue
            mean = mean[:action_dim]
            std = std[:action_dim]
            output[batch_idx] = output[batch_idx] * std + mean
        if action_dim_mask is not None and torch.is_tensor(action_dim_mask):
            dim_mask = action_dim_mask.to(device=output.device, dtype=torch.bool)
            if dim_mask.ndim == 1:
                dim_mask = dim_mask.unsqueeze(0)
            if int(dim_mask.shape[0]) == 1 and batch_size > 1:
                dim_mask = dim_mask.expand(batch_size, -1)
            if int(dim_mask.shape[0]) == batch_size:
                action_dim = int(output.shape[-1])
                if int(dim_mask.shape[-1]) < action_dim:
                    pad = torch.zeros(
                        (batch_size, action_dim - int(dim_mask.shape[-1])),
                        dtype=torch.bool,
                        device=output.device,
                    )
                    dim_mask = torch.cat([dim_mask, pad], dim=-1)
                elif int(dim_mask.shape[-1]) > action_dim:
                    dim_mask = dim_mask[..., :action_dim]
                output = output * dim_mask[:, None, :].to(dtype=output.dtype)
        return output
