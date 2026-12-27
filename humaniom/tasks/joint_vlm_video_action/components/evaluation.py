"""Shared evaluation datasets, frame utilities, and sample selection."""

from __future__ import annotations

import bisect
import json
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, Subset

from humaniom.models.components.diffusion.conditioning import split_view_blocks


class VideoEvaluationMixin:
    def _normalize_gt_frames(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5:
            raise ValueError(f"video must be [B, C, T, H, W], got {tuple(video.shape)}")
        return video.permute(0, 2, 3, 4, 1)

    @staticmethod
    def _split_view_blocks(view_indices: torch.Tensor) -> list[tuple[int, int, int]]:
        return split_view_blocks(view_indices)

    def _tile_multiview_frames(
        self,
        frames: torch.Tensor,
        view_indices: torch.Tensor | None,
        *,
        num_frames_hint: int | None = None,
    ) -> torch.Tensor:
        if view_indices is None:
            return frames
        if frames.ndim != 5 or view_indices.ndim != 2:
            return frames
        if int(frames.shape[0]) != int(view_indices.shape[0]):
            return frames
        if int(frames.shape[1]) != int(view_indices.shape[1]):
            raise ValueError(
                "Multi-view length mismatch: frames T="
                f"{int(frames.shape[1])} vs view_indices T={int(view_indices.shape[1])}. "
                "Please check VAE decode length or num_frames settings."
            )

        tiled: list[torch.Tensor] = []
        for b in range(int(frames.shape[0])):
            blocks = self._split_view_blocks(view_indices[b])
            if not blocks:
                tiled.append(frames[b])
                continue
            block_len = blocks[0][2] - blocks[0][1]
            if any((end - start) != block_len for _, start, end in blocks):
                block_len = 0
            if block_len <= 0:
                if num_frames_hint and int(frames.shape[1]) % int(num_frames_hint) == 0:
                    block_len = int(num_frames_hint)
                    blocks = [
                        (i, i * block_len, (i + 1) * block_len)
                        for i in range(int(frames.shape[1]) // block_len)
                    ]
                else:
                    tiled.append(frames[b])
                    continue
            slices = [frames[b, start:end] for _, start, end in blocks]
            if not slices:
                tiled.append(frames[b])
                continue
            lengths = [int(s.shape[0]) for s in slices]
            if len(set(lengths)) > 1:
                raise ValueError(f"Multi-view block length mismatch: {lengths}")
            tiled.append(torch.cat(slices, dim=2))
        return torch.stack(tiled, dim=0)

    def _save_video(self, path: Path, frames: torch.Tensor, fps: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = frames.clamp(0.0, 1.0).mul(255).to(torch.uint8).cpu()
        try:
            from torchvision.io import write_video
        except Exception as exc:
            torch.save(frames, str(path.with_suffix(".pt")))
            raise RuntimeError("torchvision.io.write_video unavailable; saved .pt instead") from exc
        write_video(str(path), frames, fps=fps)

    @staticmethod
    def _stack_video_frames_vertical(top_frames: torch.Tensor, bottom_frames: torch.Tensor) -> torch.Tensor:
        if top_frames.ndim != 4 or bottom_frames.ndim != 4:
            raise ValueError(
                f"Expected video frames shaped [T, H, W, C], got {tuple(top_frames.shape)} and {tuple(bottom_frames.shape)}"
            )
        if tuple(top_frames.shape) != tuple(bottom_frames.shape):
            raise ValueError(
                f"Video compare shape mismatch: top={tuple(top_frames.shape)} bottom={tuple(bottom_frames.shape)}"
            )
        return torch.cat([top_frames, bottom_frames], dim=1)

    @staticmethod
    def _extract_batch_task_texts(batch: dict) -> list[str]:
        values = batch.get("task", [])
        if isinstance(values, (list, tuple)):
            return [str(value or "") for value in values]
        if values is None:
            return []
        return [str(values or "")]

    @staticmethod
    def _save_eval_task_record(
        out_dir: Path,
        *,
        sample_idx: int,
        task_text: str,
        pred_name: str,
        gt_name: str | None,
        source_yaml: str | None = None,
        repo_id: str | None = None,
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        task_path = out_dir / f"sample_{int(sample_idx)}.task.txt"
        task_path.write_text(str(task_text or "").strip() + "\n", encoding="utf-8")

        manifest_path = out_dir / "samples.jsonl"
        record = {
            "sample_idx": int(sample_idx),
            "task": str(task_text or ""),
            "pred_video": str(pred_name),
            "gt_video": str(gt_name) if gt_name else None,
            "task_file": str(task_path.name),
            "source_yaml": str(source_yaml) if source_yaml else None,
            "repo_id": str(repo_id) if repo_id else None,
        }
        with manifest_path.open("a", encoding="utf-8") as file_obj:
            file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _local_eval_dataset_for_generation(self):
        dataset = self.eval_dataset
        if dataset is None:
            return None
        return self._sample_eval_subset(dataset)

    @staticmethod
    def _is_source_coverage_eval_dataset(dataset) -> bool:
        """Return whether an eval dataset preserves one sample per source.

        The coverage marker lives on the Subset produced by the indexed multi-source data
        builder. Preserve it while unwrapping nested subsets so the convention
        eval_num_videos=0 means all source-coverage samples, not no videos.
        """
        ds = dataset
        while isinstance(ds, Subset):
            if bool(getattr(ds, "is_source_coverage_eval_subset", False)):
                return True
            ds = ds.dataset
        return bool(getattr(ds, "is_source_coverage_eval_subset", False))

    @staticmethod
    def _unwrap_dataset_index(dataset, index: int):
        ds = dataset
        idx = int(index)
        while True:
            if isinstance(ds, Subset):
                idx = int(ds.indices[idx])
                ds = ds.dataset
                continue
            if isinstance(ds, ConcatDataset):
                dataset_idx = bisect.bisect_right(ds.cumulative_sizes, idx)
                prev = 0 if dataset_idx == 0 else int(ds.cumulative_sizes[dataset_idx - 1])
                idx = int(idx - prev)
                ds = ds.datasets[dataset_idx]
                continue
            return ds, idx

    @staticmethod
    def _repo_id_for_dataset_index(dataset, index: int) -> str | None:
        ds, idx = VideoEvaluationMixin._unwrap_dataset_index(dataset, index)
        if hasattr(ds, "get_repo_id_for_index"):
            try:
                rid = ds.get_repo_id_for_index(idx)
                if rid:
                    return str(rid)
            except Exception:
                pass
        lerobot_ds = getattr(ds, "lerobot_dataset", None)
        if lerobot_ds is not None and hasattr(lerobot_ds, "get_repo_id_for_index"):
            try:
                rid = lerobot_ds.get_repo_id_for_index(idx)
                if rid:
                    return str(rid)
            except Exception:
                pass
        return None

    @staticmethod
    def _source_yaml_for_dataset_index(dataset, index: int) -> str | None:
        ds, idx = VideoEvaluationMixin._unwrap_dataset_index(dataset, index)
        if hasattr(ds, "get_item_without_video"):
            try:
                item = ds.get_item_without_video(idx)
                source_yaml = item.get("source_yaml") if isinstance(item, dict) else None
                if source_yaml:
                    return str(source_yaml)
            except Exception:
                pass
        source_yaml = getattr(ds, "_source_yaml", None)
        if source_yaml:
            return str(source_yaml)
        lerobot_ds = getattr(ds, "lerobot_dataset", None)
        if lerobot_ds is not None and hasattr(lerobot_ds, "cumulative_sizes") and hasattr(lerobot_ds, "_datasets"):
            try:
                dataset_idx = bisect.bisect_right(lerobot_ds.cumulative_sizes, idx)
                leaf = lerobot_ds._datasets[dataset_idx]
                source_yaml = getattr(leaf, "_source_yaml", None)
                if source_yaml:
                    return str(source_yaml)
            except Exception:
                pass
        return None

    @staticmethod
    def _source_id_for_dataset_index(dataset, index: int) -> str | None:
        ds, idx = VideoEvaluationMixin._unwrap_dataset_index(dataset, index)
        if hasattr(ds, "get_source_id_for_index"):
            try:
                source_id = ds.get_source_id_for_index(idx)
                if source_id:
                    return str(source_id)
            except Exception:
                pass
        return None

    @staticmethod
    def _eval_source_key(*, source_yaml: str | None, repo_id: str | None) -> str:
        if source_yaml:
            return f"yaml::{source_yaml}"
        if repo_id:
            return f"repo::{repo_id}"
        return "unknown"

    def _estimate_eval_source_order(self, dataset) -> list[str]:
        source_order: list[str] = []
        source_seen: set[str] = set()
        total = int(len(dataset))
        for idx in range(total):
            source_yaml = self._source_yaml_for_dataset_index(dataset, idx)
            rid = self._repo_id_for_dataset_index(dataset, idx)
            source_key = self._eval_source_key(source_yaml=source_yaml, repo_id=rid)
            if source_key in source_seen:
                continue
            source_seen.add(source_key)
            source_order.append(source_key)
        return source_order

    def _select_eval_sample_indices_round_robin(
        self,
        dataset,
        target: int,
        *,
        prefer_source_id: bool = False,
    ) -> list[int]:
        target = max(int(target), 0)
        if target <= 0:
            return []
        buckets: dict[str, list[int]] = {}
        source_order: list[str] = []
        total = int(len(dataset))
        for idx in range(total):
            source_id = (
                self._source_id_for_dataset_index(dataset, idx)
                if prefer_source_id
                else None
            )
            if source_id:
                source_key = f"source::{source_id}"
            else:
                source_yaml = self._source_yaml_for_dataset_index(dataset, idx)
                repo_id = self._repo_id_for_dataset_index(dataset, idx)
                source_key = self._eval_source_key(source_yaml=source_yaml, repo_id=repo_id)
            if source_key not in buckets:
                buckets[source_key] = []
                source_order.append(source_key)
            if len(buckets[source_key]) < target:
                buckets[source_key].append(int(idx))

        selected: list[int] = []
        offset = 0
        while len(selected) < target:
            made_progress = False
            for source_key in source_order:
                bucket = buckets.get(source_key, [])
                if offset >= len(bucket):
                    continue
                selected.append(bucket[offset])
                made_progress = True
                if len(selected) >= target:
                    break
            if not made_progress:
                break
            offset += 1
        return selected

    def _select_eval_sample_indices_source_round_robin(self, dataset, target: int) -> list[int]:
        return self._select_eval_sample_indices_round_robin(
            dataset,
            target,
            prefer_source_id=True,
        )

    @staticmethod
    def _extract_batch_repo_ids(batch: dict, batch_size: int) -> list[str]:
        values = batch.get("repo_id", None)
        if isinstance(values, list) and values:
            out: list[str] = []
            for i in range(int(batch_size)):
                rid = values[i] if i < len(values) else None
                out.append(str(rid or "unknown"))
            return out
        return ["unknown"] * int(batch_size)

    @staticmethod
    def _extract_batch_source_yamls(batch: dict, batch_size: int) -> list[str | None]:
        values = batch.get("source_yaml", None)
        if isinstance(values, list) and values:
            out: list[str | None] = []
            for i in range(int(batch_size)):
                source_yaml = values[i] if i < len(values) else None
                out.append(str(source_yaml) if source_yaml else None)
            return out
        return [None] * int(batch_size)

    def _prepare_model_for_eval_only(self):
        """Prepare model wrappers for eval paths that skip Trainer.evaluation_loop."""
        if self.is_deepspeed_enabled and self.deepspeed is None:
            from transformers.integrations.deepspeed import deepspeed_init

            _, _ = deepspeed_init(self, num_training_steps=0, inference=True)

        dataloader = self.get_eval_dataloader()
        model = self._wrap_model(self.model, training=False, dataloader=dataloader)
        if len(self.accelerator._models) == 0 and model is self.model:
            model = self.accelerator.prepare(model) if self.is_deepspeed_enabled else self.accelerator.prepare_model(
                model,
                evaluation_mode=True,
            )
            if model is not self.model:
                self.model_wrapped = model
            if self.is_deepspeed_enabled:
                self.deepspeed = self.model_wrapped
        if hasattr(model, "eval") and callable(model.eval):
            model.eval()
        return model

    def get_eval_dataloader(self, eval_dataset=None):
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if dataset is None:
            raise ValueError("evaluation requires an eval_dataset")
        dataset = self._sample_eval_subset(dataset)
        return super().get_eval_dataloader(dataset)
