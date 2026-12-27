"""Parquet loading helpers for lazy LeRobot."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from humaniom.data.storage.errors import MissingEpisodeAssetError, episode_asset_recovery_enabled


class LazyLeRobotParquetMixin:
    """Parquet loading and column-read helpers for ``LazyLeRobotDataset``."""

    def _load_episode_parquet(self, ep_idx: int) -> dict[str, np.ndarray]:
        """Load a single episode's parquet file into numpy arrays.

        The selected column set can differ between metadata-only and action
        sampling. Extend an existing episode cache with only its missing
        columns so a metadata read cannot leave a state-only cache entry that
        later action sampling mistakes for a complete episode.
        """
        path = self._parquet_path(ep_idx)
        path_str = str(path)
        if path_str in self._bad_parquet_paths or int(ep_idx) in self._bad_episode_ids:
            raise RuntimeError(
                f"blacklisted bad parquet: repo_id={self.repo_id} episode_index={int(ep_idx)} parquet_path={path_str}"
            )

        requested_columns = list(dict.fromkeys(self._parquet_columns))
        cached_arrays = self._all_arrays.get(ep_idx)
        missing_columns = [
            column
            for column in requested_columns
            if cached_arrays is None or column not in cached_arrays
        ]
        if not missing_columns:
            if cached_arrays is None:
                cached_arrays = {}
                self._all_arrays[ep_idx] = cached_arrays
            self._all_arrays.move_to_end(ep_idx)
            while len(self._all_arrays) > self._cache_max_size:
                self._all_arrays.popitem(last=False)
            return cached_arrays

        try:
            loaded_arrays = self._read_episode_arrays(ep_idx, missing_columns)
        except Exception as exc:
            strict = getattr(self, "strict_sample_errors", False)
            if strict or episode_asset_recovery_enabled():
                if (isinstance(exc, FileNotFoundError) and path.suffix == ".parquet"
                        and (exc.filename == path_str or (exc.filename is None and path_str in str(exc)))
                        and not path.exists() and (Path(self.root) / "meta" / "info.json").is_file()):
                    source = getattr(self, "_source_yaml", None) or self.repo_id
                    raise MissingEpisodeAssetError(
                        f"[missing_episode_asset] source={source} repo_id={self.repo_id} "
                        f"episode={ep_idx} path={path_str}", episode_index=int(ep_idx),
                    ) from exc
            if strict:
                raise
            self._bad_episode_ids.add(int(ep_idx))
            self._bad_parquet_paths.add(path_str)
            task = self._ep_to_task.get(int(ep_idx), None)
            source_yaml = getattr(self, "_source_yaml", None)
            print(
                "[lazy_lerobot][bad_parquet] "
                f"repo_id={self.repo_id} "
                f"source_yaml={source_yaml} "
                f"episode_index={int(ep_idx)} "
                f"task={task!r} "
                f"parquet_path={path_str} "
                f"error={type(exc).__name__}: {exc}",
                flush=True,
            )
            raise RuntimeError(
                f"lazy parquet failed for repo_id={self.repo_id} "
                f"episode_index={int(ep_idx)} parquet_path={path_str}"
            ) from exc

        arrays: dict[str, np.ndarray] = dict(cached_arrays or {})
        arrays.update(loaded_arrays)
        self._all_arrays[ep_idx] = arrays
        self._all_arrays.move_to_end(ep_idx)
        # LRU eviction: remove oldest entries when cache exceeds limit
        while len(self._all_arrays) > self._cache_max_size:
            self._all_arrays.popitem(last=False)
        return arrays

    def _read_episode_arrays(self, ep_idx: int, columns: list[str]) -> dict[str, np.ndarray]:
        """Read requested columns; sources may supply validated episode ranges."""
        if self.source_store is not None:
            return self.source_store.read_episode(ep_idx, columns)
        import pyarrow.parquet as pq

        table = pq.read_table(str(self._parquet_path(ep_idx)), columns=columns)
        arrays = {}
        for name in columns:
            values = table.column(name).to_pylist()
            try:
                arrays[name] = np.stack(values).astype(np.float32)
            except (ValueError, TypeError):
                arrays[name] = np.array(values, dtype=np.float32)
        return arrays
