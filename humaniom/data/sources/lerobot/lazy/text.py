"""Episode-level task text helpers for lazy LeRobot."""

from __future__ import annotations

import json
import random

from humaniom.data.text.episode import normalize_task_values


class LazyLeRobotTextMixin:
    """Episode-level task text helpers for ``LazyLeRobotDataset``."""

    def _load_episode_multi_texts(self, episode_indices: list[int]) -> dict[int, list[str]]:
        if not self.multi_text_training:
            return {}
        path = self.root / "meta" / "episodes_multi_text.jsonl"
        if not path.exists():
            return {}
        episode_set = set(int(ep) for ep in episode_indices)
        out: dict[int, list[str]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ep_idx = int(row.get("episode_index", -1))
            if ep_idx not in episode_set:
                continue
            texts = normalize_task_values(row.get("tasks"), {})
            if texts:
                out[ep_idx] = texts
        return out

    def _episode_task_text(self, ep_idx: int) -> str:
        task_override = str(getattr(self, "task_override", "") or "").strip()
        if task_override:
            return task_override
        texts = self._ep_to_multi_texts.get(int(ep_idx)) if self.multi_text_training else None
        if texts:
            return random.choice(texts) if self.split == "train" else texts[0]
        return str(self._ep_to_task.get(int(ep_idx), "") or "").strip()
