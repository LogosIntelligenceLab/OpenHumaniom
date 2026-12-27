"""Open-loop action evaluation helpers for video-action training.

This module owns repo index selection and generated-action metric accumulation
for open-loop evaluation. The high-level `evaluate()` method stays on the
Transformers Trainer subclass, while this mixin keeps metric traversal and
per-source/per-repo aggregation out of the main trainer file.
"""

from __future__ import annotations

import math
import os
import random

import torch
from torch.utils.data import Subset


class VideoActionEvalActionsMixin:
    """Mixin for open-loop action evaluation and metric aggregation."""

    @staticmethod
    def _dataset_plan_eval_base(dataset):
        current = dataset
        while isinstance(current, Subset):
            if (
                getattr(current, "sampling_plan", None) is not None
                and getattr(current, "sources", None)
            ):
                return current
            current = current.dataset
        if (
            current is not None
            and getattr(current, "sampling_plan", None) is not None
            and getattr(current, "sources", None)
        ):
            return current
        return None

    @classmethod
    def _is_dataset_plan_eval_dataset(cls, dataset) -> bool:
        return bool(
            cls._dataset_plan_eval_base(dataset) is not None
        )

    @staticmethod
    def _dataset_supports_action_eval(dataset) -> bool:
        """Return whether a dataset leaf contains action targets for open-loop eval."""
        return type(dataset).__name__ != "WanVideoOnlyForActionDataset"

    def _build_indices_by_repo(self, dataset, stride: int, eval_all: bool) -> dict[str, list[int]]:
        """Group eval indices by repo_id, applying stride sampling per sub-dataset."""
        indices_by_repo: dict[str, list[int]] = {}
        lerobot_ds = getattr(dataset, "lerobot_dataset", None)

        structural_ds = lerobot_ds
        anchor_stride = 1
        seen_wrappers: set[int] = set()
        # Anchor-stride wrappers proxy unknown attributes to the raw concat
        # dataset, so inspect wrapper-owned state before using concat offsets.
        while structural_ds is not None:
            wrapper_state = getattr(structural_ds, "__dict__", {})
            if "stride" not in wrapper_state or "dataset" not in wrapper_state:
                break
            marker = id(structural_ds)
            if marker in seen_wrappers:
                break
            seen_wrappers.add(marker)
            anchor_stride *= max(int(wrapper_state["stride"]), 1)
            structural_ds = wrapper_state["dataset"]

        if (
            lerobot_ds is not None
            and structural_ds is not None
            and hasattr(structural_ds, "cumulative_sizes")
            and hasattr(structural_ds, "_datasets")
        ):
            # Fast path: split directly from the ConcatDataset structure.
            raw_offset = 0
            wrapped_length = int(len(lerobot_ds))
            for raw_end, sub_ds in zip(
                structural_ds.cumulative_sizes,
                structural_ds._datasets,
                strict=False,
            ):
                raw_end = int(raw_end)
                local_begin = (int(raw_offset) + anchor_stride - 1) // anchor_stride
                local_end = min(
                    (raw_end + anchor_stride - 1) // anchor_stride,
                    wrapped_length,
                )
                raw_offset = raw_end
                if not self._dataset_supports_action_eval(sub_ds):
                    continue
                repo_id = getattr(sub_ds, "repo_id", None)
                rid = (
                    structural_ds._norm_repo_id(repo_id)
                    if hasattr(structural_ds, "_norm_repo_id")
                    else (repo_id or "unknown")
                )
                sub_indices = (
                    list(range(local_begin, local_end))
                    if eval_all
                    else list(range(local_begin, local_end, stride))
                )
                indices_by_repo.setdefault(rid, []).extend(sub_indices)
        elif lerobot_ds is not None and hasattr(lerobot_ds, "get_repo_id_for_index"):
            # Fallback path for datasets without structural boundaries.
            n = len(dataset)
            all_indices = list(range(n)) if eval_all else list(range(0, n, stride))
            for idx in all_indices:
                ds_leaf, _ = self._unwrap_dataset_index(dataset, idx)
                if not self._dataset_supports_action_eval(ds_leaf):
                    continue
                rid = lerobot_ds.get_repo_id_for_index(idx) or "unknown"
                indices_by_repo.setdefault(rid, []).append(idx)
        else:
            n = len(dataset)
            all_indices = list(range(n)) if eval_all else list(range(0, n, stride))
            filtered_indices: list[int] = []
            for idx in all_indices:
                ds_leaf, _ = self._unwrap_dataset_index(dataset, idx)
                if not self._dataset_supports_action_eval(ds_leaf):
                    continue
                filtered_indices.append(idx)
            if filtered_indices:
                indices_by_repo["all"] = filtered_indices

        return indices_by_repo

    def _build_dataset_plan_indices_by_source_repo(
        self,
        dataset,
        *,
        stride: int,
        eval_all: bool,
        use_source_future_steps: bool = False,
    ) -> dict[tuple[str, str], list[int]]:
        """Group DatasetPlan indices by stable source id and repository id."""

        plan_dataset = self._dataset_plan_eval_base(dataset) or dataset
        sources = tuple(getattr(plan_dataset, "sources", ()) or ())
        if (
            dataset is plan_dataset
            and sources
            and all(hasattr(source, "dataset") for source in sources)
        ):
            grouped: dict[tuple[str, str], list[int]] = {}
            offset = 0
            for source in sources:
                source_id = str(source.source_id)
                source_dataset = source.dataset
                source_stride = int(stride)
                if use_source_future_steps:
                    source_stride = max(
                        int(
                            getattr(
                                source_dataset,
                                "future_action_steps",
                                source_stride,
                            )
                            or source_stride
                        ),
                        1,
                    )
                by_repo = self._build_indices_by_repo(
                    source_dataset,
                    source_stride,
                    eval_all,
                )
                for repo_id, local_indices in by_repo.items():
                    grouped[(source_id, str(repo_id))] = [
                        int(offset + local_index) for local_index in local_indices
                    ]
                offset += int(len(source_dataset))
            return grouped

        grouped: dict[tuple[str, str], list[int]] = {}
        for index in range(int(len(dataset))):
            leaf_dataset, _ = self._unwrap_dataset_index(dataset, index)
            if not self._dataset_supports_action_eval(leaf_dataset):
                continue
            source_id = self._source_id_for_dataset_index(dataset, index) or "unknown"
            repo_id = self._repo_id_for_dataset_index(dataset, index) or "unknown"
            grouped.setdefault((str(source_id), str(repo_id)), []).append(index)

        sampled: dict[tuple[str, str], list[int]] = {}
        for key, indices in grouped.items():
            if eval_all:
                sampled[key] = indices
                continue
            source_stride = max(int(stride), 1)
            if use_source_future_steps and indices:
                leaf_dataset, _ = self._unwrap_dataset_index(dataset, indices[0])
                source_stride = max(
                    int(
                        getattr(
                            leaf_dataset,
                            "future_action_steps",
                            source_stride,
                        )
                        or source_stride
                    ),
                    1,
                )
            sampled[key] = indices[::source_stride]
        return sampled

    @staticmethod
    def _count_eval_source_yamls(dataset) -> int:
        """Count distinct source yaml files represented by eval dataset leaves."""
        lerobot_ds = getattr(dataset, "lerobot_dataset", None)
        if lerobot_ds is None:
            return 0
        leaves = getattr(lerobot_ds, "_datasets", None) or []
        source_yamls: set[str] = set()
        for leaf in leaves:
            src = getattr(leaf, "_source_yaml", None)
            if src:
                source_yamls.add(os.path.abspath(str(src)))
        return int(len(source_yamls))

    @staticmethod
    def _subsample_repo_indices(
        indices: list[int],
        *,
        max_points: int,
        seed: int,
    ) -> list[int]:
        """Return a deterministic sorted sample of repo indices for light eval."""
        if len(indices) <= int(max_points):
            return list(indices)
        rng = random.Random(int(seed))
        chosen = rng.sample(list(indices), int(max_points))
        chosen.sort()
        return chosen

    @staticmethod
    def _cap_dataset_plan_eval_indices(
        indices_by_repo: dict[tuple[str, str], list[int]],
        *,
        max_points: int,
        seed: int,
    ) -> dict[tuple[str, str], list[int]]:
        """Apply the DatasetPlan eval budget while preserving source coverage."""
        total = sum(len(indices) for indices in indices_by_repo.values())
        budget = int(max_points)
        if budget <= 0 or total <= budget:
            return {
                key: list(indices)
                for key, indices in indices_by_repo.items()
            }

        candidates_by_source: dict[
            str,
            list[tuple[tuple[str, str], int]],
        ] = {}
        all_candidates: list[tuple[tuple[str, str], int]] = []
        for key, indices in indices_by_repo.items():
            source_id = str(key[0])
            for position in range(len(indices)):
                candidate = (key, int(position))
                candidates_by_source.setdefault(source_id, []).append(candidate)
                all_candidates.append(candidate)

        source_ids = sorted(candidates_by_source)
        if budget < len(source_ids):
            raise ValueError(
                "DATA_PLAN_EVAL_SUBSET_SOURCE_COVERAGE: "
                f"subset_size={budget} must be at least the number of eval "
                f"sources={len(source_ids)}"
            )

        rng = random.Random(int(seed))
        selected = {
            rng.choice(candidates_by_source[source_id])
            for source_id in source_ids
        }
        remaining = [
            candidate
            for candidate in all_candidates
            if candidate not in selected
        ]
        additional = budget - len(selected)
        if additional > 0:
            selected.update(rng.sample(remaining, additional))

        capped: dict[tuple[str, str], list[int]] = {}
        for key, indices in indices_by_repo.items():
            kept = [
                int(index)
                for position, index in enumerate(indices)
                if (key, int(position)) in selected
            ]
            if kept:
                capped[key] = kept
        return capped

    @torch.no_grad()
    def _evaluate_generated_actions(self, metric_key_prefix: str) -> dict[str, float]:
        """Evaluate generated actions with stride sampling, per-repo + per-group metrics.

        Metric names preserve the established open-loop TensorBoard contract.
        """
        if self.eval_dataset is None:
            return {}

        # --- config ---
        raw_stride = int(getattr(self.args, "action_eval_stride", 0) or 0)
        future_steps = int(getattr(self.args, "future_action_steps", 60) or 60)
        eval_all = raw_stride < 0
        stride = future_steps if raw_stride == 0 else (raw_stride if raw_stride > 0 else 1)

        dataset = self.eval_dataset
        dataset_plan_eval = self._is_dataset_plan_eval_dataset(dataset)
        if dataset_plan_eval:
            indices_by_repo = self._build_dataset_plan_indices_by_source_repo(
                dataset,
                stride=stride,
                eval_all=eval_all,
                use_source_future_steps=raw_stride == 0,
            )
            subset_seed_fn = getattr(self, "_eval_subset_seed", None)
            subset_seed = (
                int(subset_seed_fn())
                if callable(subset_seed_fn)
                else int(getattr(self.args, "seed", 42) or 42)
            )
            indices_by_repo = self._cap_dataset_plan_eval_indices(
                indices_by_repo,
                max_points=int(
                    getattr(self.args, "eval_subset_size", 0) or 0
                ),
                seed=subset_seed,
            )
        else:
            indices_by_repo = self._build_indices_by_repo(dataset, stride, eval_all)
        if not indices_by_repo:
            return {}
        source_yaml_count = self._count_eval_source_yamls(dataset)
        single_yaml_light_eval = bool(
            not dataset_plan_eval
            and source_yaml_count == 1
            and len(indices_by_repo) > 0
        )
        sampled_repo_id = None
        if single_yaml_light_eval:
            repo_items_all = list(indices_by_repo.items())
            repo_rng = random.Random(int(getattr(self.args, "seed", 42) or 42))
            sampled_repo_id, sampled_indices = repo_items_all[repo_rng.randrange(len(repo_items_all))]
            sampled_indices = self._subsample_repo_indices(
                sampled_indices,
                max_points=64,
                seed=int(getattr(self.args, "seed", 42) or 42),
            )
            indices_by_repo = {sampled_repo_id: sampled_indices}

        # --- distributed ---
        dist_available = torch.distributed.is_available() and torch.distributed.is_initialized()
        rank = torch.distributed.get_rank() if dist_available else 0
        world = torch.distributed.get_world_size() if dist_available else 1
        device = next(self._unwrap_model(self.model).parameters()).device
        batch_size = max(int(getattr(self.args, "per_device_eval_batch_size", 1) or 1), 1)
        collator = self.data_collator
        _groups = self._FM_LOSS_GROUPS
        progress_log_interval = 50
        repo_items = list(indices_by_repo.items())
        repo_total = len(repo_items)

        def _empty_acc():
            """Create scalar accumulators for global and per-action-group metrics."""
            return {"sum_abs": 0.0, "sum_sq": 0.0, "count": 0.0,
                    **{f"sum_abs_{g}": 0.0 for g in _groups},
                    **{f"sum_sq_{g}": 0.0 for g in _groups},
                    **{f"count_{g}": 0.0 for g in _groups}}

        def _accumulate_action_metrics(
            acc: dict,
            *,
            pred_actions: torch.Tensor,
            batch: dict,
            repo_ids_batch: list[str | None],
            real_in_batch: int,
        ) -> None:
            """Accumulate masked L1/MSE sums for generated actions.

            `pred_actions` and `batch["future_actions"]` are shaped
            `[batch, future_steps, action_dim]`. Pad masks remove padded time
            steps and action_dim_mask removes inactive dimensions. The function
            only mutates the passed accumulator dict.
            """
            if int(real_in_batch) <= 0:
                return
            pred_denorm = self._denormalize_actions_for_metrics(
                pred_actions,
                repo_ids_batch,
                batch.get("action_dim_mask"),
                source_yamls=batch.get('source_yaml'), robot_names=batch.get('robot_name'),
            )
            gt_denorm = self._denormalize_actions_for_metrics(
                batch["future_actions"],
                repo_ids_batch,
                batch.get("action_dim_mask"),
                source_yamls=batch.get('source_yaml'), robot_names=batch.get('robot_name'),
            ).to(device=pred_denorm.device, dtype=pred_denorm.dtype)

            mask = self._build_action_validity_mask(gt_denorm, batch).bool()
            dim_mask = batch.get("action_dim_mask")

            diff = (pred_denorm - gt_denorm).float()
            mask_f = mask.float()
            bsz = diff.shape[0]
            action_dim = diff.shape[-1]
            action_formats = batch.get("action_format")

            sample_valid = batch.get("sample_valid")
            if sample_valid is None:
                valid_samples = torch.ones((bsz,), device=diff.device, dtype=torch.bool)
            else:
                valid_samples = torch.as_tensor(
                    sample_valid,
                    device=diff.device,
                    dtype=torch.bool,
                ).reshape(-1)
                if int(valid_samples.numel()) != int(bsz):
                    raise RuntimeError(
                        "DATA_PLAN_EVAL_VALID_MASK_SHAPE: "
                        f"batch={int(bsz)} sample_valid={int(valid_samples.numel())}"
                    )
            aligned_valid = torch.arange(bsz, device=diff.device) < int(real_in_batch)
            valid_samples = valid_samples & aligned_valid

            for bi in range(int(bsz)):
                if not bool(valid_samples[bi]):
                    continue
                bi_mask = mask_f[bi]
                bi_diff = diff[bi]
                acc["sum_abs"] += (bi_diff.abs() * bi_mask).sum().item()
                acc["sum_sq"] += (bi_diff.square() * bi_mask).sum().item()
                acc["count"] += bi_mask.sum().item()

                af = action_formats[bi] if action_formats else None
                adm = dim_mask[bi] if dim_mask is not None else None
                groups = self._action_group_indices(action_dim, action_dim_mask=adm, action_format=af,
                    action_layout=getattr(getattr(self, "args", None), "action_layout", None))
                for g in _groups:
                    g_indices = groups.get(g, [])
                    if not g_indices:
                        continue
                    idx_t = torch.tensor(g_indices, device=diff.device, dtype=torch.long)
                    g_mask = bi_mask[:, idx_t]
                    g_diff = bi_diff[:, idx_t]
                    acc[f"sum_abs_{g}"] += (g_diff.abs() * g_mask).sum().item()
                    acc[f"sum_sq_{g}"] += (g_diff.square() * g_mask).sum().item()
                    acc[f"count_{g}"] += g_mask.sum().item()

        per_repo_local: dict[str | tuple[str, str], dict] = {}
        npoints_total = 0
        global_processed_real = 0

        if rank == 0:
            total_repo_points = sum(len(repo_indices) for _, repo_indices in repo_items)
            print(
                "[openloop-eval] start "
                f"repos={repo_total} "
                f"total_points={total_repo_points} "
                f"stride={'all' if eval_all else stride} "
                f"world={world} "
                f"per_device_eval_batch_size={batch_size}",
                flush=True,
            )

        for repo_idx, (repo_key, repo_indices) in enumerate(repo_items, start=1):
            if dataset_plan_eval:
                source_id, repo_id = repo_key
            else:
                source_id, repo_id = None, str(repo_key)
            # distributed sharding
            idxs_local = repo_indices[rank::world]
            real_count = len(idxs_local)
            npoints_total += len(repo_indices)

            # Align batch counts across ranks to prevent NCCL deadlocks.
            n_batches_local = math.ceil(len(idxs_local) / batch_size) if idxs_local else 0
            if dist_available:
                n_batches_t = torch.tensor([n_batches_local], device=device, dtype=torch.long)
                torch.distributed.all_reduce(n_batches_t, op=torch.distributed.ReduceOp.MAX)
                n_batches_max = int(n_batches_t.item())
            else:
                n_batches_max = n_batches_local
            target_len = n_batches_max * batch_size
            if idxs_local and len(idxs_local) < target_len:
                idxs_local = idxs_local + [idxs_local[-1]] * (target_len - len(idxs_local))
            elif not idxs_local and target_len > 0:
                # Pad an empty rank with the repository's first sample.
                pad_idx = repo_indices[0] if repo_indices else 0
                idxs_local = [pad_idx] * target_len
                real_count = 0

            acc = _empty_acc()
            processed = 0
            if rank == 0:
                print(
                    "[openloop-eval] repo-start "
                    f"{repo_idx}/{repo_total} "
                    f"repo_id={repo_id} "
                    f"global_points={len(repo_indices)} "
                    f"rank0_points={real_count} "
                    f"aligned_batches={n_batches_max}",
                    flush=True,
                )

            for start in range(0, len(idxs_local), batch_size):
                batch_indices = idxs_local[start: start + batch_size]
                examples = [dataset[i] for i in batch_indices]
                batch = collator(examples)
                batch = self._prepare_inputs(batch)
                _, pred_actions = self._sample_joint_future(batch)

                repo_ids_batch = list(batch.get("repo_id", []))
                real_in_batch = max(0, min(int(batch["future_actions"].shape[0]), int(real_count - processed)))
                _accumulate_action_metrics(
                    acc,
                    pred_actions=pred_actions,
                    batch=batch,
                    repo_ids_batch=repo_ids_batch,
                    real_in_batch=real_in_batch,
                )

                processed += real_in_batch
                global_processed_real += real_in_batch

                if rank == 0 and real_count > 0:
                    batch_idx = start // batch_size + 1
                    if processed == real_count or batch_idx % progress_log_interval == 0:
                        print(
                            "[openloop-eval] repo-progress "
                            f"{repo_idx}/{repo_total} "
                            f"repo_id={repo_id} "
                            f"rank0_samples={processed}/{real_count} "
                            f"rank0_cumulative={global_processed_real}/{npoints_total}",
                            flush=True,
                        )

            per_repo_local[repo_key] = acc
            if rank == 0:
                print(
                    "[openloop-eval] repo-done "
                    f"{repo_idx}/{repo_total} "
                    f"repo_id={repo_id} "
                    f"rank0_samples={processed}/{real_count} "
                    f"rank0_cumulative={global_processed_real}/{npoints_total}",
                    flush=True,
                )

        # Exchange per-repository statistics across ranks.
        local_payload = {"base": per_repo_local}
        if dist_available:
            gathered: list[dict | None] = [None] * world
            torch.distributed.all_gather_object(gathered, local_payload)
        else:
            gathered = [local_payload]

        # Rank 0 merges and emits metrics.
        metrics: dict[str, float] = {}
        if rank == 0:
            merged: dict[str | tuple[str, str], dict] = {}
            for rank_data in gathered:
                if rank_data is None:
                    continue
                base_rank_data = rank_data.get("base", {})
                for rid, acc in base_rank_data.items():
                    if rid not in merged:
                        merged[rid] = _empty_acc()
                    for k in merged[rid]:
                        merged[rid][k] += acc.get(k, 0.0)

            pfx = metric_key_prefix
            metrics[f"{pfx}/openloop_npoints"] = float(npoints_total)
            metrics[f"{pfx}/openloop_stride"] = float(stride) if not eval_all else -1.0

            if dataset_plan_eval:
                per_source: dict[str, dict] = {}
                for source_repo_key, acc in merged.items():
                    source_id, _ = source_repo_key
                    source_acc = per_source.setdefault(source_id, _empty_acc())
                    for key in source_acc:
                        source_acc[key] += acc[key]

                macro_values: dict[str, list[float]] = {}
                for source_id, source_acc in sorted(per_source.items()):
                    source_prefix = f"{pfx}/source/{source_id}"
                    count = source_acc["count"]
                    if count <= 0:
                        continue
                    source_metrics = {
                        "l1": source_acc["sum_abs"] / count,
                        "mse": source_acc["sum_sq"] / count,
                        "rmse": math.sqrt(source_acc["sum_sq"] / count),
                    }
                    for group_name in _groups:
                        group_count = source_acc[f"count_{group_name}"]
                        if group_count > 0:
                            source_metrics[f"l1_{group_name}"] = (
                                source_acc[f"sum_abs_{group_name}"] / group_count
                            )
                            source_metrics[f"mse_{group_name}"] = (
                                source_acc[f"sum_sq_{group_name}"] / group_count
                            )
                            source_metrics[f"rmse_{group_name}"] = math.sqrt(
                                source_acc[f"sum_sq_{group_name}"] / group_count
                            )
                    metrics[f"{source_prefix}/openloop_count"] = float(count)
                    for metric_name, metric_value in source_metrics.items():
                        metrics[f"{source_prefix}/openloop_{metric_name}"] = float(metric_value)
                        macro_values.setdefault(metric_name, []).append(float(metric_value))

                for metric_name, values in macro_values.items():
                    if values:
                        metrics[f"{pfx}/openloop_{metric_name}"] = sum(values) / len(values)

                if len(merged) > 1:
                    for source_repo_key, acc in merged.items():
                        source_id, rid = source_repo_key
                        rid_tag = rid.replace("/", ".").replace(" ", "_")
                        repo_prefix = f"{pfx}/source/{source_id}/repo/{rid_tag}"
                        rc = acc["count"]
                        if rc <= 0:
                            continue
                        metrics[f"{repo_prefix}/openloop_l1"] = acc["sum_abs"] / rc
                        metrics[f"{repo_prefix}/openloop_mse"] = acc["sum_sq"] / rc
                        metrics[f"{repo_prefix}/openloop_rmse"] = math.sqrt(acc["sum_sq"] / rc)
            else:
                # Legacy evaluation retains the established sample/dimension-weighted metrics.
                overall = _empty_acc()
                for acc in merged.values():
                    for key in overall:
                        overall[key] += acc[key]

                if overall["count"] > 0:
                    metrics[f"{pfx}/openloop_l1"] = overall["sum_abs"] / overall["count"]
                    metrics[f"{pfx}/openloop_mse"] = overall["sum_sq"] / overall["count"]
                    metrics[f"{pfx}/openloop_rmse"] = math.sqrt(overall["sum_sq"] / overall["count"])
                    for group_name in _groups:
                        group_count = overall[f"count_{group_name}"]
                        if group_count > 0:
                            metrics[f"{pfx}/openloop_l1_{group_name}"] = (
                                overall[f"sum_abs_{group_name}"] / group_count
                            )
                            metrics[f"{pfx}/openloop_mse_{group_name}"] = (
                                overall[f"sum_sq_{group_name}"] / group_count
                            )
                            metrics[f"{pfx}/openloop_rmse_{group_name}"] = math.sqrt(
                                overall[f"sum_sq_{group_name}"] / group_count
                            )

                if len(merged) > 1:
                    for rid, acc in merged.items():
                        rid_tag = rid.replace("/", ".").replace(" ", "_")
                        rc = acc["count"]
                        if rc <= 0:
                            continue
                        metrics[f"{pfx}/openloop_l1_{rid_tag}"] = acc["sum_abs"] / rc
                        metrics[f"{pfx}/openloop_mse_{rid_tag}"] = acc["sum_sq"] / rc
                        metrics[f"{pfx}/openloop_rmse_{rid_tag}"] = math.sqrt(acc["sum_sq"] / rc)
                        for group_name in _groups:
                            group_count = acc[f"count_{group_name}"]
                            if group_count > 0:
                                metrics[f"{pfx}/openloop_l1_{group_name}_{rid_tag}"] = (
                                    acc[f"sum_abs_{group_name}"] / group_count
                                )
                                metrics[f"{pfx}/openloop_mse_{group_name}_{rid_tag}"] = (
                                    acc[f"sum_sq_{group_name}"] / group_count
                                )
                                metrics[f"{pfx}/openloop_rmse_{group_name}_{rid_tag}"] = math.sqrt(
                                    acc[f"sum_sq_{group_name}"] / group_count
                                )

            print(
                "[openloop-eval] done "
                f"repos={len(merged)} "
                f"total_points={npoints_total}",
                flush=True,
            )

        # Broadcast metrics; evaluate() handles empty dictionaries on nonzero ranks.
        return metrics
