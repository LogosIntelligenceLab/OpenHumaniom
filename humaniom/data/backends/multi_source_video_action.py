from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from itertools import chain
from pathlib import Path
from stat import S_ISREG
from typing import Any

from torch.utils.data import Dataset

from humaniom.data.action.normalization import maybe_build_or_load_global_norm
from humaniom.data.backends.wan_base import (
    MissingLeRobotSplitRepoError,
    WanDatasetBase,
    _load_and_merge_lerobot_splits,
    _resolve_lerobot_split_repo_id,
)
from humaniom.data.backends.wan_video_action import (
    WanVideoActionDataset,
    _random_subset,
)
from humaniom.data.collator import VideoActionDataCollator
from humaniom.data.config.dataset_plan import DataPlanError, SourceBinding
from humaniom.data.config.runtime import VideoActionDataConfig
from humaniom.data.config.source import LeRobotSourceConfig, SourceManifest
from humaniom.data.resolved_plan import (
    build_episode_pool_identity,
    build_source_sample_membership,
)
from humaniom.data.sources.lerobot.loaders.registry import resolve_lerobot_plugin
from humaniom.data.sources.lerobot.ranges import sample_scoped_episode_ids
from humaniom.data.text.coverage import build_text_coverage_contract
from humaniom.data.video_action.data_module import build_supervised_data_module
from humaniom.data.backends.multi_source_video import (
    DatasetPlanMultiSourceDataset,
    PlannedSourceInfo,
    _dataset_runtime_owner,
    _unwrap_leaf_dataset,
)


_PROJECT_REPO_ROOT = Path(__file__).resolve().parents[3]
_REPO_REVISION_ALGORITHM_VERSION = "lerobot_file_inventory_v2"


def _binding_repo_root(binding: SourceBinding) -> Path:
    """Recover the repo root used to resolve one parsed DatasetPlan binding."""

    relative_manifest = binding.manifest_repo_path
    if relative_manifest:
        candidate = Path(binding.manifest_path).resolve()
        for _ in Path(relative_manifest).parts:
            candidate = candidate.parent
        if (candidate / relative_manifest).resolve() == Path(binding.manifest_path).resolve():
            return candidate
    return _PROJECT_REPO_ROOT


def _resolve_local_root(root: str | None, *, repo_root: Path) -> Path | None:
    if not root:
        return None
    candidate = Path(os.path.expanduser(str(root)))
    if not candidate.is_absolute():
        candidate = repo_root / candidate
    return candidate.resolve()


def _episode_id_from_record(record: Any) -> int | None:
    if not isinstance(record, dict):
        return None
    for key in ("episode_index", "episode_id", "index", "id"):
        if key in record:
            try:
                return int(record[key])
            except (TypeError, ValueError):
                return None
    return None


def _local_repo_path(
    config: LeRobotSourceConfig,
    *,
    repo_root: Path,
) -> Path | None:
    root = _resolve_local_root(config.root, repo_root=repo_root)
    if root is None or not root.exists():
        return None
    repo_path = root / str(config.repo_id)
    if not (repo_path / "meta").is_dir() and (root / "meta").is_dir():
        repo_path = root
    return repo_path.resolve()


def _load_local_episode_ids(
    config: LeRobotSourceConfig,
    *,
    repo_root: Path,
) -> set[int] | None:
    """Read locally available episode identities when metadata is present."""

    repo_path = _local_repo_path(config, repo_root=repo_root)
    if repo_path is None:
        return None
    episodes_path = repo_path / "meta" / "episodes.jsonl"
    if episodes_path.is_file():
        episode_ids: set[int] = set()
        try:
            with episodes_path.open("r", encoding="utf-8") as file_obj:
                for line_number, line in enumerate(file_obj, start=1):
                    text = line.strip()
                    if not text:
                        continue
                    record = json.loads(text)
                    episode_id = _episode_id_from_record(record)
                    if episode_id is None:
                        raise ValueError(f"line {line_number} has no integer episode identity")
                    episode_ids.add(int(episode_id))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise DataPlanError(
                "DATA_PLAN_LOCAL_EPISODES_INVALID",
                f"could not parse local episode metadata for repo {config.repo_id!r}",
                context={"path": str(episodes_path), "repo_id": config.repo_id},
            ) from exc
        return episode_ids

    info_path = repo_path / "meta" / "info.json"
    if not info_path.is_file():
        return None
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataPlanError(
            "DATA_PLAN_LOCAL_INFO_INVALID",
            f"could not parse local info metadata for repo {config.repo_id!r}",
            context={"path": str(info_path), "repo_id": config.repo_id},
        ) from exc
    if not isinstance(info, dict):
        return None
    records = info.get("episodes")
    if isinstance(records, list):
        episode_ids = {
            episode_id
            for record in records
            if (episode_id := _episode_id_from_record(record)) is not None
        }
        if episode_ids:
            return episode_ids
    if isinstance(records, dict):
        episode_ids: set[int] = set()
        for key, record in records.items():
            episode_id = _episode_id_from_record(record)
            if episode_id is None:
                try:
                    episode_id = int(key)
                except (TypeError, ValueError):
                    continue
            episode_ids.add(int(episode_id))
        if episode_ids:
            return episode_ids
    for key in ("total_episodes", "num_episodes"):
        if key in info:
            try:
                total = int(info[key])
            except (TypeError, ValueError):
                continue
            if total >= 0:
                return set(range(total))
    return None


def _resolve_local_episode_ids(
    config: LeRobotSourceConfig,
    *,
    repo_root: Path,
    requested_episode_ids: set[int] | None = None,
) -> set[int] | None:
    episode_ids = _load_local_episode_ids(config, repo_root=repo_root)
    if episode_ids is not None:
        if requested_episode_ids is None:
            return episode_ids
        return episode_ids & {int(value) for value in requested_episode_ids}
    resolver = resolve_lerobot_plugin(config).resolve_local_episode_ids
    if resolver is None:
        return None
    return resolver(config, repo_root, requested_episode_ids)


def _validate_unique_episode_list(
    value: Any,
    *,
    binding_id: str,
    repo_id: str,
    field: str,
) -> list[int]:
    if not isinstance(value, list):
        raise DataPlanError(
            "DATA_PLAN_SPLIT_FIELD_INVALID",
            f"{field} must be a list for repo {repo_id!r}",
            context={"source_id": binding_id, "repo_id": repo_id, "field": field},
        )
    try:
        episode_ids = [int(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise DataPlanError(
            "DATA_PLAN_SPLIT_FIELD_INVALID",
            f"{field} must contain integer episode ids for repo {repo_id!r}",
            context={"source_id": binding_id, "repo_id": repo_id, "field": field},
        ) from exc
    if len(episode_ids) != len(set(episode_ids)):
        raise DataPlanError(
            "DATA_PLAN_SPLIT_DUPLICATE_EPISODE",
            f"{field} contains duplicate episode ids for repo {repo_id!r}",
            context={"source_id": binding_id, "repo_id": repo_id, "field": field},
        )
    return episode_ids


def _load_dataset_plan_split_document(binding: SourceBinding) -> dict[str, Any]:
    if not binding.split.path:
        return {}
    path = Path(binding.split.path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataPlanError(
            "DATA_PLAN_SPLIT_FILE_INVALID",
            f"could not parse split file for source {binding.id!r}",
            context={"source_id": binding.id, "path": str(path)},
        ) from exc
    if not isinstance(document, dict):
        raise DataPlanError(
            "DATA_PLAN_SPLIT_FILE_INVALID",
            f"split file must contain a mapping for source {binding.id!r}",
            context={"source_id": binding.id, "path": str(path)},
        )
    return document


def _canonical_episode_ids_digest(episode_ids: set[int]) -> str:
    encoded = json.dumps(
        sorted(int(value) for value in episode_ids),
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.blake2s(encoded).hexdigest()


def _repo_content_inventory(repo_path: Path, *, exclude_videos: bool = False) -> tuple[list[tuple[str, Path, os.stat_result]], str]:
    """List regular files and return a cheap cache-invalidating tree signature."""

    def stat_file(path):
        try:
            return path.stat()
        except OSError as exc:
            raise DataPlanError(
                "DATA_PLAN_REPO_REVISION_UNREADABLE",
                f"could not stat dataset content under repo {repo_path.name!r}",
                context={"path": str(path)},
            ) from exc

    def stat_files(paths):
        return [(path, stat_file(path)) for path in paths]

    entries: list[tuple[str, Path, os.stat_result]] = []
    signature = hashlib.blake2s()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for current_root, directory_names, file_names in os.walk(repo_path, followlinks=False):
            current_path = Path(current_root)
            if exclude_videos and current_path == repo_path and 'videos' in directory_names:
                directory_names.remove('videos')
            directory_names.sort()
            relative_root = current_path.relative_to(repo_path).as_posix()
            paths = [current_path / name for name in sorted(file_names)]
            chunk_size = max(1, (len(paths) + 7) // 8)
            batches = [paths[start:start + chunk_size] for start in range(0, len(paths), chunk_size)]
            # map preserves serial signature order while bounding shared-filesystem IO.
            for path, stat in chain.from_iterable(pool.map(stat_files, batches)):
                if not S_ISREG(stat.st_mode):
                    continue
                relative_path = path.name if relative_root == "." else f"{relative_root}/{path.name}"
                encoded_path = relative_path.encode("utf-8")
                signature.update(len(encoded_path).to_bytes(4, "big"))
                signature.update(encoded_path)
                signature.update(int(stat.st_size).to_bytes(8, "big", signed=False))
                signature.update(int(stat.st_mtime_ns).to_bytes(16, "big", signed=True))
                signature.update(int(stat.st_ctime_ns).to_bytes(16, "big", signed=True))
                entries.append((relative_path, path, stat))
    entries.sort(key=lambda item: item[0])
    return entries, signature.hexdigest()


def _whole_tree_repo_revision(repo_path: Path, *, repo_id: str, revision_scope: str = "full", inventory=None) -> dict[str, Any]:
    """Identify a portable dataset by its relative file names and sizes."""
    if revision_scope not in {"full", "non_video"}:
        raise ValueError(f"Unknown repository revision scope: {revision_scope}")
    if inventory is None:
        inventory, _ = _repo_content_inventory(repo_path, exclude_videos=revision_scope == "non_video")
    files = [(name, stat.st_size) for name, _, stat in inventory]
    payload = {
        "schema_version": 1,
        "algorithm_version": _REPO_REVISION_ALGORITHM_VERSION,
        "repo_id": str(repo_id),
        "repo_revision": _canonical_payload_digest(files),
        "revision_scope": revision_scope,
        "repo_file_count": len(files),
        "repo_total_bytes": sum(size for _, size in files),
        "metadata_files": {
            name.removeprefix("meta/"): {"bytes": size}
            for name, size in files if name.startswith("meta/")
        },
        "status": "resolved" if files else "unresolved",
    }
    return {**payload, "digest": _canonical_payload_digest(payload)}


class _RepositoryRevisionSnapshot:
    """Share revisions within one Plan build and recheck every tree before publication."""

    def __init__(self):
        self._revisions = {}

    def resolve(self, config, *, repo_root, revision_scope):
        path = _local_repo_path(config, repo_root=repo_root)
        if path is None or not path.is_dir():
            return _local_repo_revision(config, repo_root=repo_root, revision_scope=revision_scope)
        key = (str(path.resolve()), str(config.repo_id), revision_scope)
        if key not in self._revisions:
            entries, signature = _repo_content_inventory(path, exclude_videos=revision_scope == "non_video")
            revision = _whole_tree_repo_revision(
                path, repo_id=config.repo_id, revision_scope=revision_scope, inventory=entries,
            )
            self._revisions[key] = (revision, signature)
        return self._revisions[key][0]

    def validate(self):
        for (path, repo_id, scope), (_, expected) in self._revisions.items():
            _, actual = _repo_content_inventory(Path(path), exclude_videos=scope == 'non_video')
            if actual != expected:
                raise DataPlanError('DATA_PLAN_REPO_REVISION_UNSTABLE',
                    f'dataset content changed during Plan assembly: {repo_id}', context={'repo_id': repo_id})


def _validate_split_provenance(
    *,
    binding: SourceBinding,
    manifest: SourceManifest,
    repo_root: Path,
    split_document: dict[str, Any],
) -> None:
    """Validate optional strict source provenance carried by a split artifact."""

    provenance = split_document.get("source_provenance")
    if provenance is None:
        return
    if not isinstance(provenance, dict):
        raise DataPlanError(
            "DATA_PLAN_SPLIT_REVISION_MISMATCH",
            f"source_provenance must be a mapping for source {binding.id!r}",
            context={"source_id": binding.id},
        )
    if split_document.get("version") != 1 or split_document.get("kind") != "lerobot_episode_split":
        raise DataPlanError(
            "DATA_PLAN_SPLIT_REVISION_MISMATCH",
            f"unsupported provenance-bearing split schema for source {binding.id!r}",
            context={
                "source_id": binding.id,
                "version": split_document.get("version"),
                "kind": split_document.get("kind"),
            },
        )

    repo_id = str(provenance.get("repo_id", "") or "")
    config_by_repo = {str(config.repo_id): config for config in manifest.lerobot_datasets}
    config = config_by_repo.get(repo_id)
    if config is None:
        raise DataPlanError(
            "DATA_PLAN_SPLIT_REVISION_MISMATCH",
            f"split provenance repo does not match source {binding.id!r}",
            context={"source_id": binding.id, "repo_id": repo_id},
        )

    repo_path = _local_repo_path(config, repo_root=repo_root)
    eligible = _load_local_episode_ids(config, repo_root=repo_root)
    if repo_path is None or eligible is None:
        raise DataPlanError(
            "DATA_PLAN_SPLIT_REVISION_MISMATCH",
            f"cannot verify split provenance for repo {repo_id!r}",
            context={"source_id": binding.id, "repo_id": repo_id},
        )

    expected_count = provenance.get("eligible_episode_count")
    if int(expected_count or -1) != len(eligible):
        raise DataPlanError(
            "DATA_PLAN_SPLIT_REVISION_MISMATCH",
            f"eligible episode set changed for repo {repo_id!r}",
            context={
                "source_id": binding.id,
                "repo_id": repo_id,
                "expected_count": expected_count,
                "actual_count": len(eligible),
            },
        )

    configured_root = _resolve_local_root(config.root, repo_root=repo_root)
    provenance_root = provenance.get("root")
    if provenance_root and configured_root is not None:
        recorded_root = _resolve_local_root(str(provenance_root), repo_root=repo_root)
        if recorded_root != configured_root:
            raise DataPlanError(
                "DATA_PLAN_SPLIT_REVISION_MISMATCH",
                f"split root changed for repo {repo_id!r}",
                context={
                    "source_id": binding.id,
                    "repo_id": repo_id,
                    "expected_root": str(recorded_root),
                    "actual_root": str(configured_root),
                },
            )

    expected_file_count = provenance.get("repo_file_count")
    if expected_file_count is not None:
        entries, _ = _repo_content_inventory(repo_path)
        if int(expected_file_count) != len(entries):
            raise DataPlanError(
                "DATA_PLAN_SPLIT_REVISION_MISMATCH",
                f"dataset file membership changed for repo {repo_id!r}",
                context={"source_id": binding.id, "repo_id": repo_id,
                         "expected_file_count": expected_file_count, "actual_file_count": len(entries)},
            )


def _validate_dataset_plan_binding(binding: SourceBinding) -> SourceManifest:
    """Validate one source-scoped manifest/split before constructing adapters."""

    validation_args = VideoActionDataConfig(
        data_path=str(binding.manifest_path),
        data_paths=[str(binding.manifest_path)],
    )
    manifest = WanDatasetBase._load_data_configs(validation_args)
    manifest_split_paths = [
        manifest.selection.split_json,
        *manifest.selection.split_jsons,
    ]
    if any(manifest_split_paths):
        raise DataPlanError(
            "DATA_PLAN_SPLIT_OWNERSHIP_CONFLICT",
            f"DatasetPlan source {binding.id!r} also declares a legacy manifest split",
            context={"source_id": binding.id, "manifest": binding.manifest_logical_path},
        )

    if binding.split.mode == "train_only":
        return manifest
    if binding.split.mode != "file" or not binding.split.path:
        raise DataPlanError(
            "DATA_PLAN_SPLIT_MODE_INVALID",
            f"source {binding.id!r} requires split.mode file or train_only",
            context={"source_id": binding.id, "mode": binding.split.mode},
        )

    split_document = _load_dataset_plan_split_document(binding)
    split_info = _load_and_merge_lerobot_splits([str(binding.split.path)])
    repo_root = _binding_repo_root(binding)
    split_repos = split_info.get("lerobot", {}) or {}
    resolved_configs: list[tuple[Any, str]] = []
    missing_repos: list[str] = []
    used_split_repos: set[str] = set()
    has_eval_episodes = False
    for config in manifest.lerobot_datasets:
        try:
            split_repo_id = _resolve_lerobot_split_repo_id(
                config,
                split_repos,
            )
        except MissingLeRobotSplitRepoError:
            missing_repos.append(str(config.repo_id))
            continue
        resolved_configs.append((config, split_repo_id))
        used_split_repos.add(split_repo_id)
    missing_repos.sort()
    if missing_repos:
        if binding.split.missing_repo_policy == "error":
            raise DataPlanError(
                "DATA_PLAN_SPLIT_MISSING_REPO",
                f"split file does not define every repo for source {binding.id!r}",
                context={"source_id": binding.id, "repo_ids": missing_repos},
            )
        manifest.lerobot_datasets = [
            config for config, _ in resolved_configs
        ]
    unknown_repos = sorted(set(split_repos) - used_split_repos)
    if unknown_repos:
        if binding.split.unknown_repo_policy == "error":
            raise DataPlanError(
                "DATA_PLAN_SPLIT_REPO_UNKNOWN",
                f"split file contains repos outside source {binding.id!r}",
                context={"source_id": binding.id, "repo_ids": unknown_repos},
            )

    split_repo_by_config = {
        id(config): split_repo_id
        for config, split_repo_id in resolved_configs
    }
    if binding.split.missing_repo_policy == "skip":
        manifest.lerobot_datasets = [
            config
            for config in manifest.lerobot_datasets
            if list(
                split_info["lerobot"][
                    split_repo_by_config[id(config)]
                ].get("train_episode_ids")
                or []
            )
        ]
    if not manifest.lerobot_datasets:
        raise DataPlanError(
            "DATA_PLAN_SOURCE_EMPTY_TRAIN",
            f"source {binding.id!r} has no repositories "
            "covered by its split",
            context={"source_id": binding.id},
        )

    for config in manifest.lerobot_datasets:
        repo_id = str(config.repo_id)
        repo_split = split_info["lerobot"][split_repo_by_config[id(config)]]
        train_ids = _validate_unique_episode_list(
            repo_split.get("train_episode_ids"),
            binding_id=binding.id,
            repo_id=repo_id,
            field="train_episode_ids",
        )
        val_ids = _validate_unique_episode_list(
            repo_split.get("val_episode_ids"),
            binding_id=binding.id,
            repo_id=repo_id,
            field="val_episode_ids",
        )
        if not train_ids:
            raise DataPlanError(
                "DATA_PLAN_SOURCE_EMPTY_TRAIN",
                f"repo {repo_id!r} has an empty train split",
                context={"source_id": binding.id, "repo_id": repo_id},
            )
        if (
            binding.split.eval_enabled
            and not val_ids
            and binding.split.episode_coverage_policy == "exact"
        ):
            raise DataPlanError(
                "DATA_PLAN_NO_EVAL_SOURCE",
                f"repo {repo_id!r} has an empty val split",
                context={"source_id": binding.id, "repo_id": repo_id},
            )
        overlap = sorted(set(train_ids) & set(val_ids))
        if overlap:
            raise DataPlanError(
                "DATA_PLAN_SPLIT_OVERLAP",
                f"train and val overlap for repo {repo_id!r}",
                context={"source_id": binding.id, "repo_id": repo_id, "episode_ids": overlap[:32]},
            )

        plugin_resolver = resolve_lerobot_plugin(
            config
        ).resolve_local_episode_ids
        eligible = (
            {int(value) for value in config.selection.episodes}
            if config.selection.episodes is not None
            else _resolve_local_episode_ids(config, repo_root=repo_root)
        )
        if plugin_resolver is None or eligible is None:
            has_eval_episodes = has_eval_episodes or bool(val_ids)
        if eligible is None:
            continue
        if plugin_resolver is not None:
            resolved_train = _resolve_local_episode_ids(
                config,
                repo_root=repo_root,
                requested_episode_ids=set(train_ids),
            )
            resolved_val = _resolve_local_episode_ids(
                config,
                repo_root=repo_root,
                requested_episode_ids=set(val_ids),
            )
            if (
                not resolved_train
                or (
                    binding.split.eval_enabled
                    and not resolved_val
                    and binding.split.episode_coverage_policy == "exact"
                )
            ):
                raise DataPlanError(
                    "DATA_PLAN_SPLIT_EPISODE_UNKNOWN",
                    f"plugin could not resolve split episodes for repo {repo_id!r}",
                    context={"source_id": binding.id, "repo_id": repo_id},
                )
            if not resolved_train <= eligible or not resolved_val <= eligible:
                raise DataPlanError(
                    "DATA_PLAN_SPLIT_REVISION_MISMATCH",
                    f"plugin resolved episodes outside repo {repo_id!r}",
                    context={"source_id": binding.id, "repo_id": repo_id},
                )
            has_eval_episodes = has_eval_episodes or bool(resolved_val)
            continue
        resolved = set(train_ids) | set(val_ids)
        unknown_ids = sorted(resolved - eligible)
        if unknown_ids:
            raise DataPlanError(
                "DATA_PLAN_SPLIT_EPISODE_UNKNOWN",
                f"split references unavailable episodes for repo {repo_id!r}",
                context={"source_id": binding.id, "repo_id": repo_id, "episode_ids": unknown_ids[:32]},
            )
        uncovered = sorted(eligible - resolved)
        if (
            uncovered
            and binding.split.episode_coverage_policy == "exact"
        ):
            raise DataPlanError(
                "DATA_PLAN_SPLIT_COVERAGE_INCOMPLETE",
                f"split does not cover the eligible episode set for repo {repo_id!r}",
                context={"source_id": binding.id, "repo_id": repo_id, "episode_ids": uncovered[:32]},
            )
    if binding.split.eval_enabled and not has_eval_episodes:
        raise DataPlanError(
            "DATA_PLAN_NO_EVAL_SOURCE",
            f"source {binding.id!r} has no val episodes",
            context={"source_id": binding.id},
        )
    _validate_split_provenance(
        binding=binding,
        manifest=manifest,
        repo_root=repo_root,
        split_document=split_document,
    )
    return manifest


def _identity_repo_root(
    config: LeRobotSourceConfig,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Resolve metadata relative to a source manifest without retaining its path."""

    if repo_root is not None:
        return Path(repo_root).resolve()
    source_yaml = getattr(config, "_source_yaml", None)
    if source_yaml:
        source_path = Path(str(source_yaml)).expanduser().resolve()
        for candidate in source_path.parents:
            if _local_repo_path(config, repo_root=candidate) is not None:
                return candidate
    return _PROJECT_REPO_ROOT


@dataclass(frozen=True)
class _BindingEpisodePools:
    source_id: str
    train: frozenset[tuple[str, str, Any]]
    eval: frozenset[tuple[str, str, Any]]
    repositories: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_summary(self) -> dict[str, Any]:
        """Return portable resolved membership metadata for checkpoint artifacts."""

        return {
            "source_id": self.source_id,
            "repositories": [dict(item) for item in self.repositories],
        }


def _canonical_payload_digest(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return "blake2s:" + hashlib.blake2s(encoded).hexdigest()


def _portable_integer_sequence_identity(values: Any) -> dict[str, Any]:
    if isinstance(values, range):
        payload = {
            "kind": "range",
            "start": int(values.start),
            "stop": int(values.stop),
            "step": int(values.step),
        }
        return {
            "count": int(len(values)),
            "digest": _canonical_payload_digest(payload),
            "canonical_payload": payload,
        }

    digest = hashlib.blake2s()
    digest.update(b"lerobot_raw_anchor_sequence_v1:")
    count = 0
    for value in values:
        digest.update(str(int(value)).encode("ascii"))
        digest.update(b",")
        count += 1
    return {
        "count": int(count),
        "digest": "blake2s:" + digest.hexdigest(),
        "canonical_payload": {
            "kind": "sequence_digest",
            "count": int(count),
        },
    }


def _leaf_episode_anchor_identity(
    leaf_dataset: Dataset,
    *,
    repo_id: str,
    runtime_sample_count: int,
) -> dict[str, Any]:
    """Bind compact dataset indices to portable episode/raw-frame anchors."""

    custom_builder = getattr(leaf_dataset, "build_runtime_anchor_identity", None)
    if callable(custom_builder):
        return custom_builder(
            repo_id=str(repo_id),
            runtime_sample_count=int(runtime_sample_count),
        )

    raw_episode_order = getattr(leaf_dataset, "episodes", None)
    episode_order: list[int] = []
    for value in raw_episode_order or []:
        episode_id = _episode_id_from_record(value) if isinstance(value, dict) else None
        if episode_id is None:
            try:
                episode_id = int(value)
            except (TypeError, ValueError):
                continue
        episode_order.append(int(episode_id))
    if not episode_order:
        raise DataPlanError(
            "DATA_PLAN_SAMPLE_ANCHOR_IDENTITY_UNRESOLVED",
            f"cannot resolve runtime episode order for repo {repo_id!r}",
            context={"repo_id": repo_id},
        )

    compact_lengths = dict(getattr(leaf_dataset, "_ep_to_length", {}) or {})
    raw_lengths = dict(getattr(leaf_dataset, "_raw_ep_to_length", {}) or {})
    keep_steps_by_episode = dict(
        getattr(leaf_dataset, "_episode_keep_steps_by_id", {}) or {}
    )
    meta_episodes = getattr(getattr(leaf_dataset, "meta", None), "episodes", None)
    if isinstance(meta_episodes, Mapping):
        meta_records = list(meta_episodes.values())
    elif isinstance(meta_episodes, list):
        meta_records = meta_episodes
    else:
        meta_records = []
    for record in meta_records:
        episode_id = _episode_id_from_record(record)
        if episode_id is None or not isinstance(record, Mapping):
            continue
        length = record.get("length", record.get("num_frames"))
        if length is not None:
            compact_lengths.setdefault(int(episode_id), int(length))

    episodes: list[dict[str, Any]] = []
    resolved_sample_count = 0
    for episode_id in episode_order:
        compact_length = compact_lengths.get(int(episode_id))
        if compact_length is None:
            raise DataPlanError(
                "DATA_PLAN_SAMPLE_ANCHOR_IDENTITY_UNRESOLVED",
                f"cannot resolve compact length for repo {repo_id!r} episode {episode_id}",
                context={"repo_id": repo_id, "episode_id": int(episode_id)},
            )
        compact_length = int(compact_length)
        raw_length = int(raw_lengths.get(int(episode_id), compact_length))
        keep_steps = keep_steps_by_episode.get(int(episode_id))
        raw_anchor_mapping = _portable_integer_sequence_identity(
            range(compact_length) if keep_steps is None else keep_steps
        )
        if int(raw_anchor_mapping["count"]) != compact_length:
            raise DataPlanError(
                "DATA_PLAN_SAMPLE_ANCHOR_IDENTITY_UNRESOLVED",
                f"keep-step mapping length changed for repo {repo_id!r} episode {episode_id}",
                context={
                    "repo_id": repo_id,
                    "episode_id": int(episode_id),
                    "compact_length": compact_length,
                    "mapping_length": raw_anchor_mapping["count"],
                },
            )
        resolved_sample_count += compact_length
        episodes.append(
            {
                "episode_id": int(episode_id),
                "compact_length": compact_length,
                "raw_length": raw_length,
                "raw_anchor_mapping": raw_anchor_mapping,
            }
        )

    if resolved_sample_count != int(runtime_sample_count):
        raise DataPlanError(
            "DATA_PLAN_SAMPLE_ANCHOR_IDENTITY_UNRESOLVED",
            f"runtime sample count does not match episode anchors for repo {repo_id!r}",
            context={
                "repo_id": repo_id,
                "runtime_sample_count": int(runtime_sample_count),
                "episode_sample_count": int(resolved_sample_count),
            },
        )
    payload = {
        "schema_version": 1,
        "algorithm_version": "lerobot_episode_raw_anchor_mapping_v1",
        "repo_id": str(repo_id),
        "runtime_sample_count": int(runtime_sample_count),
        "episodes": episodes,
    }
    return {
        "digest": _canonical_payload_digest(payload),
        "canonical_payload": payload,
    }


def build_lerobot_runtime_sample_membership(
    *,
    source_id: str,
    dataset: Dataset,
    split: str,
    clip_anchor_stride: int,
) -> dict[str, Any]:
    """Resolve exact repo/episode/raw-frame anchors from a built LeRobot source."""

    runtime_dataset = _dataset_runtime_owner(dataset)
    wrapped = getattr(runtime_dataset, "lerobot_dataset", runtime_dataset)
    resolved_stride = max(int(clip_anchor_stride), 1)
    base = wrapped
    if hasattr(wrapped, "stride") and hasattr(wrapped, "dataset"):
        wrapper_stride = max(int(getattr(wrapped, "stride")), 1)
        if wrapper_stride != resolved_stride:
            raise DataPlanError(
                "DATA_PLAN_SAMPLE_ANCHOR_IDENTITY_UNRESOLVED",
                f"clip stride mismatch for source {source_id!r}",
                context={
                    "source_id": source_id,
                    "expected_stride": resolved_stride,
                    "runtime_stride": wrapper_stride,
                },
            )
        base = wrapped.dataset

    leaves = list(getattr(base, "_datasets", []) or [])
    cumulative_sizes = list(getattr(base, "cumulative_sizes", []) or [])
    if not leaves:
        leaves = [base]
        cumulative_sizes = [int(len(base))]
    if len(leaves) != len(cumulative_sizes):
        raise DataPlanError(
            "DATA_PLAN_SAMPLE_ANCHOR_IDENTITY_UNRESOLVED",
            f"repo ranges are inconsistent for source {source_id!r}",
            context={"source_id": source_id},
        )

    final_total = (int(len(base)) + resolved_stride - 1) // resolved_stride
    previous = 0
    repo_memberships: list[dict[str, Any]] = []
    for cumulative, wrapper in zip(cumulative_sizes, leaves, strict=True):
        begin = int(previous)
        end = int(cumulative)
        previous = end
        local_begin = (begin + resolved_stride - 1) // resolved_stride
        local_end = min(
            (end + resolved_stride - 1) // resolved_stride,
            final_total,
        )
        if local_end <= local_begin:
            continue
        leaf = _unwrap_leaf_dataset(wrapper)
        if leaf is None:
            raise DataPlanError(
                "DATA_PLAN_SAMPLE_ANCHOR_IDENTITY_UNRESOLVED",
                f"cannot resolve leaf dataset for source {source_id!r}",
                context={"source_id": source_id},
            )
        repo_id = str(
            getattr(wrapper, "repo_id", getattr(leaf, "repo_id", "")) or ""
        )
        if not repo_id:
            raise DataPlanError(
                "DATA_PLAN_SAMPLE_ANCHOR_IDENTITY_UNRESOLVED",
                f"cannot resolve repo id for source {source_id!r}",
                context={"source_id": source_id},
            )
        repo_memberships.append(
            {
                "repo_id": repo_id,
                "indices": range(local_begin, local_end),
                "anchor_identity": _leaf_episode_anchor_identity(
                    leaf,
                    repo_id=repo_id,
                    runtime_sample_count=end - begin,
                ),
            }
        )
    return build_source_sample_membership(
        source_id=source_id,
        split=split,
        clip_anchor_stride=resolved_stride,
        repo_index_memberships=repo_memberships,
    )


def _portable_file_identity(path_value: str | None, *, repo_root: Path) -> dict[str, Any] | None:
    if not path_value:
        return None
    candidate = Path(os.path.expanduser(str(path_value)))
    if not candidate.is_absolute():
        candidate = repo_root / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        return {"status": "unresolved"}
    return {
        "content_digest": hashlib.blake2s(candidate.read_bytes()).hexdigest(),
        "bytes": int(candidate.stat().st_size),
    }


def _portable_lerobot_source_semantics(
    config: LeRobotSourceConfig,
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Normalize source semantics without machine-specific storage paths.

    DatasetPlan exposure fields are intentionally excluded. The final resolved
    episode member lists own pool membership, while sampling weights own only
    read frequency.
    """

    payload = asdict(config)
    # Preserve source fingerprints from the published manifests.
    payload.update(euler_order="xyz", effector_indices=None)
    payload["selection"].update(sample_stride=1, max_episodes=None)
    payload.pop("root", None)
    if payload.get("action_mask_profile") is None:
        payload.pop("action_mask_profile", None)
    keep_steps_path = payload.pop("keep_steps_path", None)
    selection = dict(payload.get("selection") or {})
    for key in ("weight", "sample_fraction", "sample_seed"):
        selection.pop(key, None)
    if selection.get("episodes") is not None:
        selection["episodes"] = sorted(
            int(value) for value in selection["episodes"]
        )
    payload["selection"] = selection
    if payload.get("tags") is not None:
        payload["tags"] = sorted(str(value) for value in payload["tags"])
    payload["keep_steps_artifact"] = _portable_file_identity(
        keep_steps_path,
        repo_root=repo_root,
    )
    return payload


def _local_repo_revision(
    config: LeRobotSourceConfig,
    *,
    repo_root: Path,
    revision_scope: str = "full",
) -> dict[str, Any]:
    """Describe the local file inventory without recording its mount path."""

    repo_path = _local_repo_path(config, repo_root=repo_root)
    if repo_path is not None and repo_path.is_dir():
        return _whole_tree_repo_revision(
            repo_path,
            repo_id=str(config.repo_id),
            revision_scope=revision_scope,
        )
    payload = {
        "schema_version": 1,
        "algorithm_version": _REPO_REVISION_ALGORITHM_VERSION,
        "repo_id": str(config.repo_id),
        "repo_revision": None,
        "revision_scope": revision_scope,
        "repo_file_count": 0,
        "repo_total_bytes": 0,
        "metadata_files": {},
        "status": "unresolved",
    }
    return {**payload, "digest": _canonical_payload_digest(payload)}


def _portable_lerobot_repo_identity(
    config: LeRobotSourceConfig,
    *,
    dataset_revision: Mapping[str, Any],
) -> dict[str, Any]:
    """Identify underlying storage by repo/revision, never by its mount path."""

    identity = {
        "schema_version": 1,
        "algorithm_version": "lerobot_repo_revision_identity_v1",
        "repo_id": str(config.repo_id),
        "dataset_revision_digest": str(dataset_revision.get("digest", "")),
        "dataset_revision_status": str(dataset_revision.get("status", "unresolved")),
    }
    configured_root = Path(str(config.root or ""))
    if (
        identity["dataset_revision_status"] == "unresolved"
        and str(config.root or "").strip()
        and not configured_root.is_absolute()
    ):
        identity["algorithm_version"] = "lerobot_unresolved_root_identity_v1"
        identity["configured_root_namespace"] = Path(
            os.path.normpath(str(config.root))
        ).as_posix()
    return identity


def _canonical_source_identity_from_resolved(
    *,
    source_semantics: Mapping[str, Any],
    repo_identity: Mapping[str, Any],
) -> str:
    return _canonical_payload_digest(
        {
            "schema_version": 1,
            "algorithm_version": "lerobot_portable_source_identity_v1",
            "repo_identity": dict(repo_identity),
            "source_semantics": dict(source_semantics),
        }
    )


def _canonical_source_identity(
    config: LeRobotSourceConfig,
    *,
    repo_root: Path | None = None,
) -> str:
    resolved_root = _identity_repo_root(config, repo_root=repo_root)
    source_semantics = _portable_lerobot_source_semantics(
        config,
        repo_root=resolved_root,
    )
    dataset_revision = _local_repo_revision(config, repo_root=resolved_root)
    repo_identity = _portable_lerobot_repo_identity(
        config,
        dataset_revision=dataset_revision,
    )
    return _canonical_source_identity_from_resolved(
        source_semantics=source_semantics,
        repo_identity=repo_identity,
    )


def _canonical_storage_identity(
    config: LeRobotSourceConfig,
    *,
    repo_root: Path,
    dataset_revision: Mapping[str, Any] | None = None,
) -> str:
    revision = (
        _local_repo_revision(config, repo_root=repo_root)
        if dataset_revision is None
        else dict(dataset_revision)
    )
    return _canonical_payload_digest(
        _portable_lerobot_repo_identity(
            config,
            dataset_revision=revision,
        )
    )


def _resolve_binding_episode_pools(
    binding: SourceBinding,
    manifest: SourceManifest,
    *,
    revision_scope: str = "full",
    revision_snapshot: _RepositoryRevisionSnapshot | None = None,
) -> _BindingEpisodePools:
    repo_root = _binding_repo_root(binding)
    split_info = (
        _load_and_merge_lerobot_splits([str(binding.split.path)])
        if binding.split.mode == "file"
        else {"lerobot": {}}
    )
    train_identities: set[tuple[str, str, Any]] = set()
    eval_identities: set[tuple[str, str, Any]] = set()
    repositories: list[dict[str, Any]] = []

    for repo_ordinal, config in enumerate(manifest.lerobot_datasets):
        repo_id = str(config.repo_id)
        eligible = (
            {int(value) for value in config.selection.episodes}
            if config.selection.episodes is not None
            else _resolve_local_episode_ids(config, repo_root=repo_root)
        )
        if eligible is None:
            raise DataPlanError(
                "DATA_PLAN_SPLIT_REVISION_MISMATCH",
                f"cannot resolve eligible episodes for repo {repo_id!r}",
                context={"source_id": binding.id, "repo_id": repo_id},
            )

        if binding.split.mode == "file":
            repo_split = split_info["lerobot"][repo_id]
            train_episode_ids = [int(value) for value in repo_split["train_episode_ids"]]
            eval_episode_ids = [int(value) for value in repo_split["val_episode_ids"]]
        else:
            train_episode_ids = sorted(eligible)
            eval_episode_ids = []

        plugin_resolver = resolve_lerobot_plugin(config).resolve_local_episode_ids
        if plugin_resolver is not None and binding.split.mode == "file":
            resolved_train = _resolve_local_episode_ids(
                config,
                repo_root=repo_root,
                requested_episode_ids=set(train_episode_ids),
            )
            resolved_eval = _resolve_local_episode_ids(
                config,
                repo_root=repo_root,
                requested_episode_ids=set(eval_episode_ids),
            )
            if (resolved_train is None or resolved_eval is None
                    or (train_episode_ids and not resolved_train)
                    or (eval_episode_ids and not resolved_eval)):
                raise DataPlanError(
                    "DATA_PLAN_SPLIT_EPISODE_UNKNOWN",
                    f"plugin could not resolve split episodes for repo {repo_id!r}",
                    context={"source_id": binding.id, "repo_id": repo_id},
                )
            train_episode_ids = sorted(resolved_train)
            eval_episode_ids = sorted(resolved_eval)

        source_semantics = _portable_lerobot_source_semantics(
            config,
            repo_root=repo_root,
        )
        dataset_revision = (_local_repo_revision(config, repo_root=repo_root, revision_scope=revision_scope)
            if revision_snapshot is None else revision_snapshot.resolve(
                config, repo_root=repo_root, revision_scope=revision_scope))
        repo_identity = _portable_lerobot_repo_identity(
            config,
            dataset_revision=dataset_revision,
        )
        train_episode_ids = sample_scoped_episode_ids(
            train_episode_ids,
            fraction=float(binding.sampling.episode_fraction),
            seed=int(binding.sampling.episode_seed),
            canonical_source_identity=_canonical_source_identity_from_resolved(
                source_semantics=source_semantics,
                repo_identity=repo_identity,
            ),
            repo_id=repo_id,
        )
        storage_identity = _canonical_storage_identity(
            config,
            repo_root=repo_root,
            dataset_revision=dataset_revision,
        )
        train_identities.update(
            (storage_identity, repo_id, int(episode_id))
            for episode_id in train_episode_ids
        )
        eval_identities.update(
            (storage_identity, repo_id, int(episode_id))
            for episode_id in eval_episode_ids
        )
        repositories.append(
            {
                "source_kind": "lerobot",
                "repo_id": repo_id,
                "repo_ordinal": int(repo_ordinal),
                "source_semantics": source_semantics,
                "source_semantics_digest": _canonical_payload_digest(
                    source_semantics
                ),
                "dataset_revision": dataset_revision,
                "eligible_episode_count": int(len(eligible)),
                "eligible_episode_ids_digest": "blake2s:"
                + _canonical_episode_ids_digest(set(eligible)),
                "train_episode_ids": sorted(int(value) for value in train_episode_ids),
                "eval_episode_ids": sorted(int(value) for value in eval_episode_ids),
            }
        )

    return _BindingEpisodePools(
        source_id=binding.id,
        train=frozenset(train_identities),
        eval=frozenset(eval_identities),
        repositories=tuple(
            sorted(
                repositories,
                key=lambda item: (
                    int(item["repo_ordinal"]),
                    item["source_kind"],
                    item["repo_id"],
                ),
            )
        ),
    )


def _validate_binding_episode_pool_overlap(
    pools: list[_BindingEpisodePools],
) -> None:
    for left_index, left in enumerate(pools):
        for right in pools[left_index + 1 :]:
            comparisons = (
                ("train/train", left.train & right.train),
                ("eval/eval", left.eval & right.eval),
                ("train/eval", left.train & right.eval),
                ("eval/train", left.eval & right.train),
            )
            for overlap_kind, overlap in comparisons:
                if not overlap:
                    continue
                examples = [
                    {
                        "storage": storage,
                        "repo_id": repo_id,
                        "episode_id": episode_id,
                    }
                    for storage, repo_id, episode_id in sorted(overlap)[:8]
                ]
                raise DataPlanError(
                    "DATA_PLAN_SAMPLE_IDENTITY_OVERLAP",
                    f"DatasetPlan sources {left.source_id!r} and {right.source_id!r} "
                    f"overlap in {overlap_kind}",
                    context={
                        "left_source_id": left.source_id,
                        "right_source_id": right.source_id,
                        "overlap_kind": overlap_kind,
                        "examples": examples,
                    },
                )


class _DatasetPlanWanVideoActionDataset(WanVideoActionDataset):
    """Apply binding-scoped episode fraction without changing legacy manifests."""

    @staticmethod
    def _load_data_configs(args: VideoActionDataConfig) -> SourceManifest:
        manifest = WanDatasetBase._load_data_configs(args)
        fraction = float(args.dataset_plan_episode_fraction)
        episode_seed = int(
            args.seed
            if args.dataset_plan_episode_seed is None
            else args.dataset_plan_episode_seed
        )
        for config in manifest.lerobot_datasets:
            # DatasetPlan samplers exclusively own source/repo exposure.  A
            # legacy SourceManifest weight wraps the leaf in random resampling
            # (even when it is exactly 1.0), which would destroy concat_epoch's
            # full-pass guarantee and double-apply weighted_cycle policy.
            config.selection.weight = None
            config.selection.sample_fraction = fraction
            config.selection.sample_seed = episode_seed
            if fraction < 1.0:
                setattr(
                    config.selection,
                    "_dataset_plan_source_identity",
                    _canonical_source_identity(config),
                )
        return manifest


def _clone_args_for_binding(
    args: VideoActionDataConfig,
    binding: SourceBinding,
) -> VideoActionDataConfig:
    cloned = copy.deepcopy(args)
    profile = args.source_runtime_profiles.get(binding.id)
    cloned.dataset_plan = None
    cloned.source_sizes = {}
    cloned.source_runtime_profiles = {}
    cloned.data_path = str(binding.manifest_path)
    cloned.data_paths = [str(binding.manifest_path)]
    cloned.split_json = None
    cloned.split_jsons = []
    cloned.split_apply_tags = []
    cloned.eval_lerobot_tags = []
    cloned.dataset_video_size_map_path = None
    if binding.split.mode == "file":
        cloned.split_jsons = [str(binding.split.path)]
    cloned._dataset_plan_episode_index_manifest_path = (
        binding.split.episode_index_manifest_path
    )
    cloned._dataset_plan_missing_repo_policy = (
        binding.split.missing_repo_policy
    )
    size = args.source_sizes.get(binding.id)
    if size is not None:
        cloned.video_height = int(size.height)
        cloned.video_width = int(size.width)
    if profile is not None:
        from humaniom.data.config.runtime import apply_source_runtime_profile

        apply_source_runtime_profile(cloned, profile)
    cloned.dataset_plan_episode_fraction = float(binding.sampling.episode_fraction)
    cloned.dataset_plan_episode_seed = int(binding.sampling.episode_seed)
    return cloned


def _planned_source_info(
    *,
    source_idx: int,
    binding: SourceBinding,
    dataset: Dataset,
    args: VideoActionDataConfig,
    repo_ids: tuple[str, ...],
) -> PlannedSourceInfo:
    within_source = binding.sampling.within_source
    strategy = str(getattr(within_source, "strategy", "size_temperature") or "size_temperature")
    alpha_raw = getattr(within_source, "alpha", 0.6)
    alpha = 0.6 if alpha_raw is None else float(alpha_raw)
    run_weights = dict(getattr(args.dataset_plan.sampling, "source_weights", {}) or {})
    source_weight = run_weights.get(binding.id, binding.sampling.weight)
    if source_weight is None:
        source_weight = 1.0
    size = args.source_sizes.get(binding.id)
    height = int(size.height) if size is not None else int(args.video_height)
    width = int(size.width) if size is not None else int(args.video_width)
    runtime_profile = args.source_runtime_profiles.get(binding.id)
    action_contract = None
    if runtime_profile is not None:
        action_contract = {
            "schema": "humaniom.source_action_runtime.v1",
            "layout": str(args.action_layout),
            "max_dim": int(args.max_action_dim),
            "target_fps": float(runtime_profile.action.target_fps),
            "future_steps": int(runtime_profile.action.future_steps),
        }
    return PlannedSourceInfo(
        source_idx=int(source_idx),
        source_id=str(binding.id),
        manifest_path=str(binding.manifest_path),
        length=int(len(dataset)),
        dataset=dataset,
        video_height=height,
        video_width=width,
        source_weight=float(source_weight),
        repo_strategy=strategy,
        repo_alpha=alpha,
        expected_repo_ids=repo_ids,
        action_contract=action_contract,
        manifest_repo_path=binding.manifest_repo_path,
    )


def make_dataset_plan_supervised_action_data_module(
    *,
    args: VideoActionDataConfig,
    include_eval: bool = True,
):
    """Build each DatasetPlan binding with independent split and resolution."""

    plan = args.dataset_plan
    if plan is None:
        raise TypeError("make_dataset_plan_supervised_action_data_module requires args.dataset_plan")
    train_sources: list[PlannedSourceInfo] = []
    eval_sources: list[PlannedSourceInfo] = []
    resolved_episode_pools: list[_BindingEpisodePools] = []
    revision_snapshot = _RepositoryRevisionSnapshot()
    data_collator = None

    for binding in plan.enabled_sources:
        manifest = _validate_dataset_plan_binding(binding)
        binding_pools = _resolve_binding_episode_pools(binding, manifest, revision_snapshot=revision_snapshot)
        resolved_episode_pools.append(binding_pools)
        if not bool(manifest.has_action):
            raise DataPlanError(
                "DATA_PLAN_SOURCE_ACTION_REQUIRED",
                f"Wan video-action DatasetPlan source {binding.id!r} has_action=false",
                context={"source_id": binding.id},
            )
        group_args = _clone_args_for_binding(args, binding)
        binding_has_eval = (
            binding.split.mode == "file"
            and bool(binding.split.eval_enabled)
        )
        # `include_eval` controls whether Trainer receives an eval dataset, not
        # whether the source-scoped eval pool exists.  Build file-split eval
        # leaves in both modes so resolved artifacts retain the same exact
        # sample membership and shape-bucket identity during smoke runs.
        group_module = build_supervised_data_module(
            args=group_args,
            dataset_cls=_DatasetPlanWanVideoActionDataset,
            collator_cls=VideoActionDataCollator,
            random_subset_fn=_random_subset,
            norm_builder=maybe_build_or_load_global_norm,
            include_eval=bool(binding_has_eval),
            build_norm=False,
        )
        if data_collator is None:
            data_collator = group_module["data_collator"]
        train_dataset = group_module.get("train_dataset")
        if train_dataset is None or len(train_dataset) <= 0:
            raise DataPlanError(
                "DATA_PLAN_SOURCE_EMPTY_TRAIN",
                f"source {binding.id!r} has no train samples after split and episode_fraction",
                context={"source_id": binding.id},
            )
        train_sources.append(
            _planned_source_info(
                source_idx=len(train_sources),
                binding=binding,
                dataset=train_dataset,
                args=args,
                repo_ids=tuple(str(config.repo_id) for config in manifest.lerobot_datasets),
            )
        )
        eval_dataset = group_module.get("eval_dataset")
        if binding_has_eval and eval_dataset is not None and len(eval_dataset) > 0:
            eval_sources.append(
                _planned_source_info(
                    source_idx=len(eval_sources),
                    binding=binding,
                    dataset=eval_dataset,
                    args=args,
                    repo_ids=tuple(
                        str(repo["repo_id"])
                        for repo in binding_pools.repositories
                        if repo["eval_episode_ids"]
                    ),
                )
            )

    revision_snapshot.validate()
    _validate_binding_episode_pool_overlap(resolved_episode_pools)
    episode_pool_summary = {
        "version": 1,
        "schema": "humaniom.dataset_plan_episode_pools.v1",
        "algorithm_version": "source_scoped_split_fraction_v2",
        "sources": [pool.to_summary() for pool in resolved_episode_pools],
    }
    text_coverage_contract = build_text_coverage_contract(
        args,
        episode_pool_summary,
    )
    train_dataset = DatasetPlanMultiSourceDataset(
        train_sources,
        sampling_plan=plan.sampling,
        dataset_plan_digest=plan.digest(),
        mixed_resolution=bool(args.indexed_multi_source_mixed_source_batch),
    )
    train_sample_memberships = {
        source.source_id: build_lerobot_runtime_sample_membership(
            source_id=source.source_id,
            dataset=source.dataset,
            split="train",
            clip_anchor_stride=int(args.clip_anchor_stride),
        )
        for source in train_sources
    }
    train_dataset.resolved_pool_identity = build_episode_pool_identity(
        episode_pool_summary,
        split="train",
        clip_anchor_stride=int(args.clip_anchor_stride),
        sample_memberships=train_sample_memberships,
    )
    eval_from_train_subset = bool(args.eval_from_train_subset)
    resolved_eval_dataset = None
    if eval_from_train_subset:
        resolved_eval_dataset = DatasetPlanMultiSourceDataset(
            train_sources,
            sampling_plan=plan.sampling,
            dataset_plan_digest=plan.digest(),
            mixed_resolution=bool(args.indexed_multi_source_mixed_source_batch),
        )
        eval_sample_memberships = dict(train_sample_memberships)
        resolved_eval_dataset.resolved_pool_identity = dict(
            train_dataset.resolved_pool_identity
        )
    elif eval_sources:
        resolved_eval_dataset = DatasetPlanMultiSourceDataset(
            eval_sources,
            sampling_plan=plan.sampling,
            dataset_plan_digest=plan.digest(),
            mixed_resolution=bool(args.indexed_multi_source_mixed_source_batch),
        )
        eval_sample_memberships = {
            source.source_id: build_lerobot_runtime_sample_membership(
                source_id=source.source_id,
                dataset=source.dataset,
                split="eval",
                clip_anchor_stride=1,
            )
            for source in eval_sources
        }
        resolved_eval_dataset.resolved_pool_identity = build_episode_pool_identity(
            episode_pool_summary,
            split="eval",
            clip_anchor_stride=1,
            sample_memberships=eval_sample_memberships,
        )
    else:
        eval_sample_memberships = {}
    eval_dataset = resolved_eval_dataset if include_eval else None
    action_norm_resolution = maybe_build_or_load_global_norm(
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    if args.indexed_multi_source_mixed_source_batch:
        from humaniom.data.backends.indexed_multi_source_video_action import ShapeAwareVideoActionCollator

        data_collator = ShapeAwareVideoActionCollator(data_collator or VideoActionDataCollator())
    return {
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator or VideoActionDataCollator(),
        "dataset_plan": plan,
        "sampling_plan": plan.sampling,
        "train_shape_buckets": train_dataset.shape_buckets,
        "eval_shape_buckets": (
            ()
            if resolved_eval_dataset is None
            else resolved_eval_dataset.shape_buckets
        ),
        "sampling_summary": train_dataset.sampling_summary,
        "episode_pool_summary": episode_pool_summary,
        "train_sample_memberships": train_sample_memberships,
        "eval_sample_memberships": eval_sample_memberships,
        "eval_from_train_subset": eval_from_train_subset,
        "text_coverage_contract": text_coverage_contract,
        "action_norm_resolution": action_norm_resolution.to_dict(),
    }
