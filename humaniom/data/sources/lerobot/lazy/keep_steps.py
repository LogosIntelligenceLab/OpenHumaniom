"""Static-step filtering sidecar helpers for lazy LeRobot."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from humaniom.data.storage.keep_steps import build_keep_steps, save_keep_steps_sidecar, summarize_keep_steps


class LazyLeRobotKeepStepsMixin:
    """Static-step filtering sidecar helpers for ``LazyLeRobotDataset``."""

    def _default_keep_steps_path(self, episode_ids: list[int]) -> Path:
        safe_repo = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(self.repo_id))
        identity = json.dumps(
            {
                "repo_id": self.repo_id,
                "root": str(self.root.resolve()),
                "episodes": [int(ep) for ep in episode_ids],
                "static_filter_key": self.static_filter_key,
                "static_filter_columns": self._static_filter_columns(),
                "static_filter_eps": f"{self.static_filter_eps:g}",
            },
            sort_keys=True,
        )
        digest = hashlib.blake2s(identity.encode("utf-8")).hexdigest()[:10]
        return Path("work_dirs/meta_data") / f"{safe_repo}_{digest}_lazy_static_keep_steps.npz"

    def _static_filter_columns(self) -> list[str]:
        if self.static_filter_key == "action":
            columns = list(self.select_action_keys)
        elif self.static_filter_key == "state":
            columns = list(self.select_state_keys)
        else:
            raise ValueError(
                f"Unsupported static_filter_key={self.static_filter_key!r}; expected 'action' or 'state'."
            )
        if not columns:
            raise ValueError(f"static_filter_key={self.static_filter_key!r} has no selected columns.")
        return columns

    def _read_static_filter_signal(self, ep_idx: int, raw_length: int) -> np.ndarray:
        import pyarrow.parquet as pq

        table = pq.read_table(str(self._parquet_path(int(ep_idx))), columns=self._static_filter_columns())
        arrays: list[np.ndarray] = []
        for column_name in table.column_names:
            values = table.column(column_name).to_pylist()
            try:
                arr = np.stack(values)
            except (TypeError, ValueError):
                arr = np.asarray(values)
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            else:
                arr = arr.reshape(arr.shape[0], -1)
            arrays.append(arr)

        rows = min([int(raw_length)] + [int(arr.shape[0]) for arr in arrays])
        if rows <= 0:
            raise ValueError(f"episode {int(ep_idx)} is empty")
        return np.concatenate([arr[:rows] for arr in arrays], axis=1)

    def _build_and_save_keep_steps(
        self,
        selected_episodes: list[dict],
        selected_raw_lengths: list[int],
    ) -> list[np.ndarray]:
        keep_steps_by_episode: list[np.ndarray] = []
        for ep, raw_length in zip(selected_episodes, selected_raw_lengths, strict=False):
            ep_idx = int(ep["episode_index"])
            signal = self._read_static_filter_signal(ep_idx, int(raw_length))
            keep_steps_by_episode.append(build_keep_steps(signal, self.static_filter_eps))

        save_keep_steps_sidecar(self._keep_steps_path, selected_raw_lengths, keep_steps_by_episode)
        raw_steps, kept_steps, keep_ratio = summarize_keep_steps(selected_raw_lengths, keep_steps_by_episode)
        rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or ""
        prefix = f"[rank{rank}] " if rank else ""
        print(
            f"{prefix}[LazyLeRobotDataset] saved keep_steps={self._keep_steps_path} "
            f"raw={raw_steps} kept={kept_steps} ratio={keep_ratio:.3f} "
            f"key={self.static_filter_key} eps={self.static_filter_eps:g}",
            flush=True,
        )
        return keep_steps_by_episode

    def _refresh_keep_steps_summary(self) -> None:
        if not self._episode_keep_steps_by_id or not self.episodes:
            self._keep_steps_summary = None
            return

        episode_lengths: list[int] = []
        keep_steps: list[np.ndarray] = []
        for ep_idx in self.episodes:
            steps = self._episode_keep_steps_by_id.get(int(ep_idx))
            if steps is None:
                self._keep_steps_summary = None
                return
            episode_lengths.append(int(self._raw_ep_to_length.get(int(ep_idx), int(np.asarray(steps).size))))
            keep_steps.append(steps)

        self._keep_steps_summary = summarize_keep_steps(episode_lengths, keep_steps)
