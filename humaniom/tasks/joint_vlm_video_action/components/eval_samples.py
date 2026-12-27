"""Eval sample video saving helpers for video-action training.

This module owns rank-0 eval sample materialization: generated mp4 files,
TensorBoard video logging, jsonl task records, and `.pt` action payloads under
`output_dir/eval_samples/step_*`. It does not compute numeric open-loop metrics;
those live in `eval_actions.py`.
"""

from __future__ import annotations

from pathlib import Path

import torch


class VideoActionEvalSamplesMixin:
    """Mixin for saving generated eval videos and action sample payloads."""

    @staticmethod
    def _batch_visual_signature(
        batch: dict,
    ) -> tuple[object, ...]:
        """Return visual and routing fields used to group compatible eval samples.
        """

        def _tensor_tail_shape(value) -> tuple[int, ...] | None:
            return tuple(int(v) for v in value.shape[1:]) if torch.is_tensor(value) else None

        def _first_metadata_value(value) -> str | None:
            if isinstance(value, (list, tuple)):
                value = value[0] if value else None
            if value is None:
                return None
            return str(value)

        current_video = batch.get("current_video", None)
        current_view_indices = batch.get("current_view_indices", None)
        future_video = batch.get("future_video", None)
        future_view_indices = batch.get("future_view_indices", None)
        return (
            _tensor_tail_shape(current_video),
            _tensor_tail_shape(current_view_indices),
            _tensor_tail_shape(future_video),
            _tensor_tail_shape(future_view_indices),
            _first_metadata_value(batch.get("source_id")),
            _first_metadata_value(batch.get("repo_id")),
            _first_metadata_value(batch.get("shape_bucket_id")),
        )

    def _eval_sample_video_fps(self, batch: dict, sample_index: int) -> int:
        """Resolve saved-video FPS from the explicit override or batch metadata."""

        configured = int(getattr(self.args, "eval_save_video_fps", 0) or 0)
        if configured > 0:
            return configured
        batch_fps = batch.get("video_fps")
        if torch.is_tensor(batch_fps) and int(batch_fps.numel()) > 0:
            values = batch_fps.detach().reshape(-1)
            index = min(max(int(sample_index), 0), int(values.numel()) - 1)
            return max(int(round(float(values[index].item()))), 1)
        return max(int(round(float(getattr(self.args, "video_fps", 10) or 10))), 1)

    @torch.no_grad()
    def _sample_and_save_eval_joint_samples(self) -> None:
        """Generate and save rank-0 eval samples without changing training state.

        The eval dataset yields collator outputs containing `future_video`
        shaped `[B,C,T,H,W]`, optional view indices `[B,T]`, future actions
        `[B,T,D]`, and action masks. The method writes mp4/jsonl/pt artifacts
        under `output_dir/eval_samples/step_*` and logs videos to TensorBoard.
        Distributed ranks other than world process zero return immediately.
        """
        if not self.is_world_process_zero():
            return
        if not bool(getattr(self.args, "eval_save_videos", False)):
            return
        sample_strategy = str(
            getattr(self.args, "eval_video_sample_strategy", "default") or "default"
        ).strip().lower()
        dataset = (
            self.eval_dataset
            if sample_strategy in {"source_round_robin", "fixed_indices"}
            else self._local_eval_dataset_for_generation()
        )
        if dataset is None or len(dataset) == 0:
            return

        num_videos = int(getattr(self.args, "eval_num_videos", 0) or 0)
        if num_videos <= 0:
            # Zero selects all representatives for source coverage and disables ordinary sampling.
            if self._is_source_coverage_eval_dataset(dataset):
                num_videos = int(len(dataset))
            else:
                return

        total = int(len(dataset))
        target = min(int(num_videos), total)
        if sample_strategy == "fixed_indices":
            selected_indices = [
                int(index)
                for index in (
                    getattr(self.args, "eval_video_fixed_indices", None) or []
                )
            ]
            if len(selected_indices) != int(num_videos):
                raise ValueError(
                    "fixed_indices strategy requires exactly eval_num_videos "
                    "indices"
                )
            if len(set(selected_indices)) != len(selected_indices):
                raise ValueError("eval_video_fixed_indices must be unique")
            invalid = [
                index
                for index in selected_indices
                if index < 0 or index >= total
            ]
            if invalid:
                raise ValueError(
                    "eval_video_fixed_indices are outside the eval dataset: "
                    + ", ".join(str(index) for index in invalid)
                )
        elif sample_strategy == "source_round_robin":
            selected_indices = self._select_eval_sample_indices_source_round_robin(dataset, target)
        else:
            selected_indices: list[int] = []
            selected_index_set: set[int] = set()
            source_order = self._estimate_eval_source_order(dataset)
            phase1_target = min(int(target), len(source_order)) if source_order else 0
            phase1_saved: dict[str, int] = {source_key: 0 for source_key in source_order}

            if phase1_target > 0:
                for idx in range(total):
                    repo_id = self._repo_id_for_dataset_index(dataset, idx)
                    source_yaml = self._source_yaml_for_dataset_index(dataset, idx)
                    source_key = self._eval_source_key(source_yaml=source_yaml, repo_id=repo_id)
                    if source_key not in phase1_saved or int(phase1_saved.get(source_key, 0)) > 0:
                        continue
                    selected_indices.append(int(idx))
                    selected_index_set.add(int(idx))
                    phase1_saved[source_key] = 1
                    if len(selected_indices) >= phase1_target:
                        break

            if len(selected_indices) < target:
                for idx in range(total):
                    if int(idx) in selected_index_set:
                        continue
                    selected_indices.append(int(idx))
                    if len(selected_indices) >= target:
                        break

        if not selected_indices:
            return

        step = int(getattr(self.state, "global_step", 0) or 0)
        out_dir = Path(str(self.args.output_dir)) / "eval_samples" / f"step_{step:07d}"
        batch_size = max(int(getattr(self.args, "per_device_eval_batch_size", 1) or 1), 1)
        manifest_path = out_dir / "samples.jsonl"
        if manifest_path.exists():
            manifest_path.unlink()

        current_examples: list[dict] = []
        current_indices: list[int] = []
        current_sig: tuple[object, ...] | None = None
        saved_idx = 0
        part_idx = 0

        def _flush_examples() -> None:
            """Collate, sample, save artifacts, and clear the pending eval group."""
            nonlocal current_examples, current_indices, current_sig, saved_idx, part_idx
            if not current_examples:
                return

            batch = self.data_collator(current_examples)
            batch = self._prepare_inputs(batch)
            pred_video, pred_actions = self._sample_joint_future(batch)
            pred_video_full = self._normalize_gt_frames(pred_video)
            gt_video_raw, combined_view_indices, _ = self._combine_context_and_future_video(batch)
            _, context_view_indices, _ = self._conditioning_context_from_inputs(batch)
            gt_video_full = self._normalize_gt_frames(gt_video_raw)
            pred_video_future, pred_view_indices = self._extract_future_visual_segment(
                pred_video_full,
                combined_view_indices,
                batch.get("future_view_indices"),
            )
            gt_video_future, gt_view_indices = self._extract_future_visual_segment(
                gt_video_full,
                combined_view_indices,
                batch.get("future_view_indices"),
            )
            repo_ids = list(batch.get("repo_id", []))
            tasks = self._extract_batch_task_texts(batch)
            pred_actions_denorm = self._denormalize_actions_for_metrics(
                pred_actions,
                repo_ids,
                batch.get("action_dim_mask"),
                source_yamls=batch.get('source_yaml'), robot_names=batch.get('robot_name'),
            )
            gt_actions_denorm = self._denormalize_actions_for_metrics(
                batch["future_actions"],
                repo_ids,
                batch.get("action_dim_mask"),
                source_yamls=batch.get('source_yaml'), robot_names=batch.get('robot_name'),
            )
            size = int(batch["future_video"].shape[0])
            batch_source_yamls = self._extract_batch_source_yamls(batch, size)
            batch_repo_ids = self._extract_batch_repo_ids(batch, size)
            for local_idx, dataset_idx in enumerate(current_indices):
                if local_idx < len(batch_source_yamls) and not batch_source_yamls[local_idx]:
                    batch_source_yamls[local_idx] = self._source_yaml_for_dataset_index(
                        dataset,
                        dataset_idx,
                    )
                if local_idx < len(batch_repo_ids) and batch_repo_ids[local_idx] == "unknown":
                    batch_repo_ids[local_idx] = (
                        self._repo_id_for_dataset_index(dataset, dataset_idx) or "unknown"
                    )

            for local_idx in range(size):
                global_idx = saved_idx + local_idx
                fps = self._eval_sample_video_fps(batch, local_idx)
                pred_frames_full = self._tile_multiview_frames(
                    pred_video_full[local_idx : local_idx + 1],
                    combined_view_indices[local_idx : local_idx + 1] if combined_view_indices is not None else None,
                    num_frames_hint=int(gt_video_raw.shape[2]),
                )
                pred_frames_full_01 = (pred_frames_full[0] + 1.0) * 0.5
                self._save_video(out_dir / f"sample_{global_idx}_with_history.mp4", pred_frames_full_01, fps=fps)
                self._log_video_tensorboard(
                    f"eval_samples_with_history/sample_{global_idx}",
                    pred_frames_full_01,
                    fps=fps,
                    step=step,
                )

                pred_frames = self._tile_multiview_frames(
                    pred_video_future[local_idx : local_idx + 1],
                    pred_view_indices[local_idx : local_idx + 1] if pred_view_indices is not None else None,
                    num_frames_hint=int(batch["future_video"].shape[2]),
                )
                pred_frames_01 = (pred_frames[0] + 1.0) * 0.5
                self._save_video(out_dir / f"sample_{global_idx}.mp4", pred_frames_01, fps=fps)
                self._log_video_tensorboard(f"eval_samples/sample_{global_idx}", pred_frames_01, fps=fps, step=step)

                if bool(getattr(self.args, "eval_save_gt", False)):
                    gt_frames_full = self._tile_multiview_frames(
                        gt_video_full[local_idx : local_idx + 1],
                        combined_view_indices[local_idx : local_idx + 1] if combined_view_indices is not None else None,
                        num_frames_hint=int(gt_video_raw.shape[2]),
                    )
                    gt_frames_full_01 = (gt_frames_full[0] + 1.0) * 0.5
                    self._save_video(out_dir / f"gt_{global_idx}_with_history.mp4", gt_frames_full_01, fps=fps)
                    self._log_video_tensorboard(
                        f"eval_samples_with_history/gt_{global_idx}",
                        gt_frames_full_01,
                        fps=fps,
                        step=step,
                    )

                    gt_frames = self._tile_multiview_frames(
                        gt_video_future[local_idx : local_idx + 1],
                        gt_view_indices[local_idx : local_idx + 1] if gt_view_indices is not None else None,
                        num_frames_hint=int(batch["future_video"].shape[2]),
                    )
                    gt_frames_01 = (gt_frames[0] + 1.0) * 0.5
                    self._save_video(out_dir / f"gt_{global_idx}.mp4", gt_frames_01, fps=fps)
                    self._log_video_tensorboard(f"eval_samples/gt_{global_idx}", gt_frames_01, fps=fps, step=step)

                    compare_frames_full_01 = self._stack_video_frames_vertical(gt_frames_full_01, pred_frames_full_01)
                    self._save_video(out_dir / f"compare_{global_idx}_with_history.mp4", compare_frames_full_01, fps=fps)
                    self._log_video_tensorboard(
                        f"eval_samples_with_history/compare_{global_idx}",
                        compare_frames_full_01,
                        fps=fps,
                        step=step,
                    )

                    compare_frames_01 = self._stack_video_frames_vertical(gt_frames_01, pred_frames_01)
                    self._save_video(out_dir / f"compare_{global_idx}.mp4", compare_frames_01, fps=fps)
                    self._log_video_tensorboard(
                        f"eval_samples/compare_{global_idx}",
                        compare_frames_01,
                        fps=fps,
                        step=step,
                    )

                self._save_eval_task_record(
                    out_dir,
                    sample_idx=global_idx,
                    task_text=tasks[local_idx] if local_idx < len(tasks) else "",
                    pred_name=f"sample_{global_idx}.mp4",
                    gt_name=f"gt_{global_idx}.mp4" if bool(getattr(self.args, "eval_save_gt", False)) else None,
                    source_yaml=batch_source_yamls[local_idx] if local_idx < len(batch_source_yamls) else None,
                    repo_id=batch_repo_ids[local_idx] if local_idx < len(batch_repo_ids) else None,
                )

            torch.save(
                {
                    "pred_video_full_shape": tuple(pred_video_full.shape),
                    "pred_video_future_shape": tuple(pred_video_future.shape),
                    "gt_video_full_shape": tuple(gt_video_full.shape),
                    "gt_video_future_shape": tuple(gt_video_future.shape),
                    "combined_view_indices": combined_view_indices.detach().cpu() if combined_view_indices is not None else None,
                    "pred_view_indices": pred_view_indices.detach().cpu() if pred_view_indices is not None else None,
                    "gt_view_indices": gt_view_indices.detach().cpu() if gt_view_indices is not None else None,
                    "context_view_indices": context_view_indices.detach().cpu() if context_view_indices is not None else None,
                    "future_view_indices": batch.get("future_view_indices").detach().cpu()
                    if batch.get("future_view_indices") is not None
                    else None,
                    "pred_actions": pred_actions.detach().cpu(),
                    "pred_actions_denorm": pred_actions_denorm.detach().cpu(),
                    "gt_actions": batch["future_actions"].detach().cpu(),
                    "gt_actions_denorm": gt_actions_denorm.detach().cpu(),
                    "future_action_is_pad": batch.get("future_action_is_pad").detach().cpu()
                    if batch.get("future_action_is_pad") is not None
                    else None,
                    "action_dim_mask": batch.get("action_dim_mask").detach().cpu()
                    if batch.get("action_dim_mask") is not None
                    else None,
                    "future_action_component_mask": batch["future_action_component_mask"].detach().cpu()
                    if batch.get("future_action_component_mask") is not None else None,
                    "task": list(batch.get("task", [])),
                    "repo_id": list(batch.get("repo_id", [])),
                    "dataset_indices": list(current_indices),
                },
                out_dir / f"action_eval_sample_part_{part_idx:03d}.pt",
            )
            saved_idx += size
            part_idx += 1
            current_examples = []
            current_indices = []
            current_sig = None

        for dataset_idx in selected_indices:
            example = dataset[int(dataset_idx)]
            raw_batch = self.data_collator([example])
            batch_sig = self._batch_visual_signature(raw_batch)
            if current_examples and (batch_sig != current_sig or len(current_examples) >= batch_size):
                _flush_examples()
            current_examples.append(example)
            current_indices.append(int(dataset_idx))
            current_sig = batch_sig

        _flush_examples()
