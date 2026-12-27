from __future__ import annotations

import bisect
import copy
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from humaniom.data.backends.wan_base import WanDatasetBase
from humaniom.data.config.runtime import WanVideoDataConfig
from humaniom.data.config.source import SourceManifest
from humaniom.data.sampling import SampleRoute, ShapeBucket
from humaniom.data.shape_contract import build_shape_bucket_contracts


@dataclass
class PlannedSourceInfo:
    """Resolved DatasetPlan binding plus its concrete source dataset."""

    source_idx: int
    source_id: str
    manifest_path: str
    length: int
    dataset: Dataset
    video_height: int
    video_width: int
    source_weight: float = 1.0
    repo_strategy: str = "size_temperature"
    repo_alpha: float = 0.6
    expected_repo_ids: tuple[str, ...] = ()
    action_contract: dict[str, Any] | None = None
    manifest_repo_path: str | None = None


@dataclass
class _LeafSourceSpec:
    path: str
    label: str
    is_yaml: bool


@dataclass(frozen=True)
class _RepoRange:
    repo_id: str
    tag: str | None
    indices: range
    leaf_dataset: Dataset | None


class DatasetPlanMultiSourceDataset(Dataset):
    """Route DatasetPlan sampler tokens to source datasets and attach metadata."""

    def __init__(
        self,
        sources: list[PlannedSourceInfo],
        *,
        sampling_plan: Any,
        dataset_plan_digest: str,
        mixed_resolution: bool = False,
    ) -> None:
        super().__init__()
        self.sources = list(sources)
        if not self.sources:
            raise ValueError("DATA_PLAN_SOURCE_EMPTY_TRAIN: no enabled source dataset is available")
        self.sampling_plan = sampling_plan
        self.dataset_plan_digest = str(dataset_plan_digest)
        self.cumulative_sizes: list[int] = []
        total = 0
        for source in self.sources:
            total += int(source.length)
            self.cumulative_sizes.append(total)
        self.shape_buckets = tuple(
            bucket
            for source in self.sources
            for bucket in build_shape_buckets_for_source(source)
        )
        if not self.shape_buckets:
            raise ValueError("DATA_PLAN_SOURCE_EMPTY_TRAIN: no non-empty source/repo/shape bucket is available")
        for source in self.sources:
            expected_repo_ids = set(source.expected_repo_ids)
            if not expected_repo_ids:
                continue
            actual_repo_ids = {
                bucket.repo_id
                for bucket in self.shape_buckets
                if int(bucket.source_index) == int(source.source_idx)
                and bucket.sample_count > 0
            }
            missing_repo_ids = sorted(expected_repo_ids - actual_repo_ids)
            if missing_repo_ids:
                raise ValueError(
                    "DATA_PLAN_SOURCE_EMPTY_TRAIN: "
                    f"source_id={source.source_id!r} empty_repo_ids={missing_repo_ids}"
                )
        self._buckets_by_source: dict[int, tuple[ShapeBucket, ...]] = {}
        self.mixed_resolution = bool(mixed_resolution)
        self._fixed_bucket_indices = {bucket.id: i for i, bucket in enumerate(self.shape_buckets)}
        if self.mixed_resolution:
            from humaniom.data.video_action.mixed_resolution import build_mixed_resolution_buckets

            self.mixed_shape_buckets = build_mixed_resolution_buckets(self.shape_buckets)
        for source in self.sources:
            self._buckets_by_source[int(source.source_idx)] = tuple(
                bucket for bucket in self.shape_buckets if int(bucket.source_index) == int(source.source_idx)
            )

    def __len__(self) -> int:
        return int(self.cumulative_sizes[-1]) if self.cumulative_sizes else 0

    def _locate(self, index: int) -> tuple[int, int]:
        if int(index) < 0 or int(index) >= len(self):
            raise IndexError(f"DatasetPlan index {index} is out of bounds for length {len(self)}")
        source_idx = bisect.bisect_right(self.cumulative_sizes, int(index))
        previous = 0 if source_idx == 0 else int(self.cumulative_sizes[source_idx - 1])
        return int(source_idx), int(index) - previous

    def _bucket_for_local_index(self, source_idx: int, local_index: int) -> ShapeBucket:
        for bucket in self._buckets_by_source.get(int(source_idx), ()):
            indices = bucket.indices
            if isinstance(indices, range):
                if int(local_index) in indices:
                    return bucket
            elif int(local_index) in indices:
                return bucket
        raise IndexError(
            "DATA_PLAN_SAMPLE_BUCKET_MISSING: "
            f"source_idx={source_idx} local_index={local_index}"
        )

    def __getitem__(self, index):
        if isinstance(index, SampleRoute):
            route = index
        elif isinstance(index, (tuple, list)) and len(index) >= 2:
            source_idx = int(index[0])
            local_index = int(index[1])
            bucket = self._bucket_for_local_index(source_idx, local_index)
            route = SampleRoute(
                source_index=source_idx,
                local_index=local_index,
                source_id=bucket.source_id,
                repo_id=bucket.repo_id,
                bucket_id=bucket.id,
                sample_valid=bool(index[2]) if len(index) > 2 else True,
            )
        else:
            source_idx, local_index = self._locate(int(index))
            bucket = self._bucket_for_local_index(source_idx, local_index)
            route = SampleRoute(
                source_index=source_idx,
                local_index=local_index,
                source_id=bucket.source_id,
                repo_id=bucket.repo_id,
                bucket_id=bucket.id,
                sample_valid=True,
            )

        source = self.sources[int(route.source_index)]
        item = source.dataset[int(route.local_index)]
        if not isinstance(item, dict):
            raise TypeError(
                "DatasetPlan source datasets must return dict samples; "
                f"source_id={source.source_id!r} got={type(item).__name__}"
            )
        result = dict(item)
        result["source_id"] = str(route.source_id)
        result["shape_bucket_id"] = str(route.bucket_id)
        result["sample_valid"] = torch.as_tensor(bool(route.sample_valid), dtype=torch.bool)
        result.setdefault("repo_id", str(route.repo_id))
        result.setdefault("source_yaml", str(source.manifest_path))
        if self.mixed_resolution:
            # Reuse the same resize wrapper as the indexed backend, before
            # the joint collator constructs Reasoner images and text inputs.
            result['_flat_target_height'] = int(route.target_height or source.video_height)
            result['_flat_target_width'] = int(route.target_width or source.video_width)
            result['_indexed_multi_source_bucket_id'] = (
                int(route.bucket_index) if route.target_height else self._fixed_bucket_indices[route.bucket_id]
            )
            result['_flat_reference_source_index'] = int(route.reference_source_index)
        return result

    def get_action_only(self, index: int):
        source_idx, local_index = self._locate(int(index))
        dataset = self.sources[source_idx].dataset
        if hasattr(dataset, "get_action_only"):
            return dataset.get_action_only(local_index)
        return None

    def get_source_id_for_index(self, index: int) -> str:
        """Return the DatasetPlan source id without materializing the sample."""

        source_idx, _ = self._locate(int(index))
        return str(self.sources[source_idx].source_id)

    def get_action_only_with_meta(self, index: int):
        source_idx, local_index = self._locate(int(index))
        source = self.sources[source_idx]
        dataset = source.dataset
        if hasattr(dataset, "get_action_only_with_meta"):
            value = dataset.get_action_only_with_meta(local_index)
        elif hasattr(dataset, "get_action_only"):
            value = dataset.get_action_only(local_index)
        else:
            value = None
        if not isinstance(value, dict):
            return value
        result = dict(value)
        result.setdefault("source_id", str(source.source_id))
        result["source_manifest"] = str(
            source.manifest_repo_path or source.manifest_path
        )
        result.setdefault("source_yaml", str(source.manifest_path))
        return result

    @property
    def source_stats(self) -> list[PlannedSourceInfo]:
        return list(self.sources)

    @property
    def sampling_summary(self) -> dict[str, Any]:
        source_counts = {source.source_id: int(source.length) for source in self.sources}
        bucket_counts = {bucket.id: int(bucket.sample_count) for bucket in self.shape_buckets}
        return {
            "strategy": str(getattr(self.sampling_plan, "strategy", "concat_epoch")),
            "seed": int(getattr(self.sampling_plan, "seed", 0) or 0),
            "source_counts": source_counts,
            "bucket_counts": bucket_counts,
            "dataset_plan_digest": self.dataset_plan_digest,
        }


def _shape_bucket_id(
    source: PlannedSourceInfo,
    *,
    repo_id: str,
    tag: str | None,
    ordinal: int,
    multiview_layout: str,
    view_signature: str,
    batch_video_shape_signature: str,
    latent_grid_signature: str,
    action_signature: str | None,
) -> str:
    payload = {
        "algorithm_version": (
            "source_repo_shape_action_contract_bucket_v3"
            if action_signature
            else "source_repo_shape_contract_bucket_v2"
        ),
        "source_id": source.source_id,
        "repo_id": str(repo_id),
        "tag": str(tag or ""),
        "height": int(source.video_height),
        "width": int(source.video_width),
        "multiview_layout": str(multiview_layout),
        "view_signature": str(view_signature),
        "batch_video_shape_signature": str(batch_video_shape_signature),
        "latent_grid_signature": str(latent_grid_signature),
        "ordinal": int(ordinal),
    }
    if action_signature:
        payload["action_signature"] = str(action_signature)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.blake2s(encoded.encode("utf-8")).hexdigest()[:16]
    readable_repo = str(repo_id).replace("/", ".").replace(" ", "_")
    return f"{source.source_id}:{readable_repo}:{source.video_height}x{source.video_width}:{digest}"


def _dataset_runtime_owner(dataset: Dataset) -> Dataset:
    current = dataset
    seen: set[int] = set()
    while not hasattr(current, "lerobot_dataset") and hasattr(current, "dataset"):
        marker = id(current)
        if marker in seen:
            break
        seen.add(marker)
        nested = getattr(current, "dataset")
        if nested is current:
            break
        current = nested
    return current


def _unwrap_leaf_dataset(dataset: Dataset | None) -> Dataset | None:
    current = dataset
    seen: set[int] = set()
    while current is not None and hasattr(current, "dataset"):
        marker = id(current)
        if marker in seen:
            break
        seen.add(marker)
        nested = getattr(current, "dataset")
        if nested is current:
            break
        current = nested
    return current


def _lerobot_repo_ranges(dataset: Dataset) -> list[_RepoRange]:
    runtime_dataset = _dataset_runtime_owner(dataset)
    lerobot_dataset = getattr(runtime_dataset, "lerobot_dataset", None)
    if lerobot_dataset is None:
        return []
    stride = 1
    base = lerobot_dataset
    if hasattr(base, "stride") and hasattr(base, "dataset"):
        try:
            stride = max(int(base.stride), 1)
            base = base.dataset
        except Exception:
            stride = 1
    if not (hasattr(base, "cumulative_sizes") and hasattr(base, "_datasets")):
        length = int(len(lerobot_dataset))
        if length <= 0:
            return []
        repo_id = str(getattr(base, "repo_id", "unknown_lerobot") or "unknown_lerobot")
        tag = getattr(base, "_dataset_tag", getattr(base, "tag", None))
        return [
            _RepoRange(
                repo_id=repo_id,
                tag=str(tag) if tag else None,
                indices=range(length),
                leaf_dataset=_unwrap_leaf_dataset(base),
            )
        ]

    ranges: list[_RepoRange] = []
    previous = 0
    total_length = int(len(lerobot_dataset))
    for cumulative, leaf in zip(base.cumulative_sizes, base._datasets, strict=False):
        begin = int(previous)
        end = int(cumulative)
        previous = end
        if stride > 1:
            local_begin = (begin + stride - 1) // stride
            local_end = (end + stride - 1) // stride
        else:
            local_begin = begin
            local_end = end
        local_begin = max(local_begin, 0)
        local_end = min(local_end, total_length)
        if local_end <= local_begin:
            continue
        repo_id = str(getattr(leaf, "repo_id", "unknown_lerobot") or "unknown_lerobot")
        tag = getattr(leaf, "_dataset_tag", getattr(leaf, "tag", None))
        ranges.append(
            _RepoRange(
                repo_id=repo_id,
                tag=str(tag) if tag else None,
                indices=range(local_begin, local_end),
                leaf_dataset=_unwrap_leaf_dataset(leaf),
            )
        )
    return ranges


def _static_camera_keys(leaf_dataset: Dataset | None, *, source_id: str, repo_id: str) -> list[str]:
    values = getattr(leaf_dataset, "select_video_keys", None)
    keys = [str(value) for value in (values or []) if str(value).strip()]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError(
            "DATA_PLAN_SHAPE_CONTRACT_CAMERA_KEYS_UNRESOLVED: "
            f"source_id={source_id!r} repo_id={repo_id!r} requires non-empty unique "
            "select_video_keys before shape buckets are built"
        )
    return keys


def _target_camera_keys(
    leaf_dataset: Dataset | None,
    *,
    context_keys: list[str],
    source_id: str,
    repo_id: str,
) -> list[str]:
    configured = getattr(leaf_dataset, "target_video_keys", None)
    requested = [str(value) for value in (configured or context_keys) if str(value).strip()]
    requested_set = set(requested)
    missing = [key for key in requested if key not in set(context_keys)]
    if missing:
        raise ValueError(
            "DATA_PLAN_SHAPE_CONTRACT_TARGET_KEYS_INVALID: "
            f"source_id={source_id!r} repo_id={repo_id!r} missing={missing}"
        )
    target_keys = [key for key in context_keys if key in requested_set]
    if not target_keys:
        raise ValueError(
            "DATA_PLAN_SHAPE_CONTRACT_TARGET_KEYS_INVALID: "
            f"source_id={source_id!r} repo_id={repo_id!r} resolved no target cameras"
        )
    return target_keys


def _canonical_contract_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {
            str(key): _canonical_contract_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_contract_value(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _canonical_contract_value(value.item())
        except Exception:
            pass
    return str(value)


def _dynamic_view_resolver_contract(leaf_dataset: Dataset | None) -> dict[str, Any]:
    state = {}
    for attribute in ("_view_specs", "_subset_name_to_view_id"):
        value = getattr(leaf_dataset, attribute, None)
        if value is not None:
            state[attribute] = _canonical_contract_value(value)
    if state:
        return {
            "status": "resolved_static_configuration",
            "state": state,
        }
    return {
        "status": "unresolved_runtime_configuration",
        "sentinel": "__episode_dependent_view_id_contract_unresolved__",
    }


def _view_id_contracts(
    runtime_dataset: Dataset,
    leaf_dataset: Dataset | None,
    *,
    camera_keys: list[str],
    source_yaml: str | None,
) -> list[dict[str, Any]]:
    infer = getattr(runtime_dataset, "_infer_view_ids", None)
    if not callable(infer):
        raise ValueError(
            "DATA_PLAN_SHAPE_CONTRACT_VIEW_IDS_UNRESOLVED: dataset has no static view-id resolver"
        )
    fallback_ids = [int(value) for value in infer(camera_keys, source_yaml=source_yaml)]
    if len(fallback_ids) != len(camera_keys):
        raise ValueError(
            "DATA_PLAN_SHAPE_CONTRACT_VIEW_IDS_UNRESOLVED: resolver output does not align with camera keys"
        )
    dynamic_resolver = getattr(leaf_dataset, "get_view_id", None)
    resolver_owner = type(leaf_dataset) if leaf_dataset is not None else None
    resolver_contract = _dynamic_view_resolver_contract(leaf_dataset)
    contracts: list[dict[str, Any]] = []
    for key, fallback_id in zip(camera_keys, fallback_ids, strict=True):
        if callable(dynamic_resolver):
            contracts.append(
                {
                    "camera_key": str(key),
                    "resolver_mode": "episode_dependent_leaf_get_view_id_v1",
                    "resolver_owner": (
                        f"{resolver_owner.__module__}.{resolver_owner.__qualname__}"
                        if resolver_owner is not None
                        else None
                    ),
                    "fallback_view_id": int(fallback_id),
                    "resolver_contract": resolver_contract,
                }
            )
        else:
            contracts.append(
                {
                    "camera_key": str(key),
                    "resolver_mode": "static_outer_infer_view_ids_v1",
                    "view_id": int(fallback_id),
                }
            )
    return contracts


def _contracts_for_repo_range(
    source: PlannedSourceInfo,
    repo_range: _RepoRange,
):
    runtime_dataset = _dataset_runtime_owner(source.dataset)
    leaf_dataset = repo_range.leaf_dataset
    context_keys = _static_camera_keys(
        leaf_dataset,
        source_id=source.source_id,
        repo_id=repo_range.repo_id,
    )
    target_keys = _target_camera_keys(
        leaf_dataset,
        context_keys=context_keys,
        source_id=source.source_id,
        repo_id=repo_range.repo_id,
    )
    source_yaml_value = getattr(leaf_dataset, "_source_yaml", None)
    source_yaml = str(source_yaml_value) if source_yaml_value else str(source.manifest_path)
    context_view_contracts = _view_id_contracts(
        runtime_dataset,
        leaf_dataset,
        camera_keys=context_keys,
        source_yaml=source_yaml,
    )
    contract_by_key = {
        str(contract["camera_key"]): contract
        for contract in context_view_contracts
    }
    target_view_contracts = [contract_by_key[key] for key in target_keys]
    return build_shape_bucket_contracts(
        context_camera_keys=context_keys,
        target_camera_keys=target_keys,
        context_view_id_contracts=context_view_contracts,
        target_view_id_contracts=target_view_contracts,
        height=int(source.video_height),
        width=int(source.video_width),
        multiview_layout=str(
            getattr(runtime_dataset, "multiview_layout", "time") or "time"
        ),
        shuffle_multiview_order=bool(
            getattr(runtime_dataset, "shuffle_multiview_order", False)
        ),
        is_train_split=bool(getattr(runtime_dataset, "is_train_split", False)),
        current_video_num_frames=int(
            getattr(runtime_dataset, "current_video_num_frames", 1) or 0
        ),
        sparse_history_video_num_frames=int(
            getattr(runtime_dataset, "sparse_history_video_num_frames", 0) or 0
        ),
        future_video_num_frames=int(
            getattr(runtime_dataset, "future_video_num_frames", 0) or 0
        ),
    )


def build_shape_buckets_for_source(source: PlannedSourceInfo) -> tuple[ShapeBucket, ...]:
    """Resolve v1 fixed-resolution source/repo buckets without decoding samples."""

    runtime_dataset = _dataset_runtime_owner(source.dataset)
    repo_ranges = _lerobot_repo_ranges(source.dataset)
    lerobot_length = int(len(getattr(runtime_dataset, "lerobot_dataset", [])))
    native_length = max(int(source.length) - lerobot_length, 0)
    if native_length > 0:
        raise ValueError(
            "DATA_PLAN_SHAPE_CONTRACT_CAMERA_KEYS_UNRESOLVED: "
            f"source_id={source.source_id!r} has {native_length} native samples whose "
            "episode-dependent camera contract is not statically bucketed in DatasetPlan v1"
        )
    covered = sum(len(repo_range.indices) for repo_range in repo_ranges)
    if covered != int(source.length):
        raise ValueError(
            "DATA_PLAN_SHAPE_CONTRACT_MEMBERSHIP_UNRESOLVED: "
            f"source_id={source.source_id!r} covered={covered} length={source.length}"
        )

    buckets: list[ShapeBucket] = []
    for ordinal, repo_range in enumerate(repo_ranges):
        if len(repo_range.indices) <= 0:
            continue
        contracts = _contracts_for_repo_range(source, repo_range)
        action_contract = (
            dict(source.action_contract)
            if isinstance(source.action_contract, dict)
            else None
        )
        action_signature = None
        if action_contract is not None:
            encoded = json.dumps(
                action_contract,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            )
            action_signature = hashlib.blake2s(encoded.encode("utf-8")).hexdigest()
        buckets.append(
            ShapeBucket(
                id=_shape_bucket_id(
                    source,
                    repo_id=repo_range.repo_id,
                    tag=repo_range.tag,
                    ordinal=ordinal,
                    multiview_layout=contracts.multiview_layout,
                    view_signature=contracts.view_signature,
                    batch_video_shape_signature=contracts.batch_video_shape_signature,
                    latent_grid_signature=contracts.latent_grid_signature,
                    action_signature=action_signature,
                ),
                source_id=source.source_id,
                repo_id=str(repo_range.repo_id),
                source_index=int(source.source_idx),
                indices=repo_range.indices,
                height=int(source.video_height),
                width=int(source.video_width),
                view_signature=contracts.view_signature,
                source_weight=float(source.source_weight),
                repo_strategy=str(source.repo_strategy),
                repo_alpha=float(source.repo_alpha),
                multiview_layout=contracts.multiview_layout,
                batch_video_shape_signature=contracts.batch_video_shape_signature,
                latent_grid_signature=contracts.latent_grid_signature,
                view_contract=contracts.view_contract,
                batch_video_shape_contract=contracts.batch_video_shape_contract,
                latent_grid_contract=contracts.latent_grid_contract,
                action_signature=(action_signature or "unresolved"),
                action_contract=action_contract,
            )
        )
    return tuple(buckets)


def _resolve_yaml_source(src: str, *, base_dir: str | None = None) -> str:
    src = str(src).strip()
    path_candidate = os.path.expanduser(src)
    if os.path.isabs(path_candidate):
        return os.path.abspath(path_candidate)
    cand_cwd = os.path.abspath(path_candidate)
    if base_dir:
        cand_base = os.path.abspath(os.path.join(base_dir, path_candidate))
        if os.path.exists(cand_base):
            return cand_base
        if os.path.exists(cand_cwd):
            return cand_cwd
        return cand_base
    return cand_cwd


def _label_for_leaf(path: str) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path.cwd()))
    except Exception:
        return str(Path(path).resolve())


def _collect_leaf_data_sources(args: WanVideoDataConfig) -> list[_LeafSourceSpec]:
    if args.dataset_plan is not None:
        planned: list[_LeafSourceSpec] = []
        for binding in args.dataset_plan.enabled_sources:
            manifest = SourceManifest.from_yaml(
                binding.manifest_path,
                variables=args.dataset_plan.variables,
            )
            if manifest.selection.data_paths:
                raise ValueError(
                    "DATA_PLAN_COMPILED_SOURCE_NOT_LEAF: compiled backends "
                    "require each DatasetPlan binding to reference one leaf "
                    f"manifest; source_id={binding.id!r}"
                )
            planned.append(
                _LeafSourceSpec(
                    path=str(binding.manifest_path),
                    label=str(binding.id),
                    is_yaml=True,
                )
            )
        return planned

    roots = WanDatasetBase._get_data_sources(args)
    seen_yaml: set[str] = set()
    out: list[_LeafSourceSpec] = []

    def load_src(src: str, *, base_dir: str | None = None) -> None:
        src = str(src).strip()
        if not src:
            return
        if src.endswith(".yaml"):
            path = _resolve_yaml_source(src, base_dir=base_dir)
            if path in seen_yaml:
                return
            seen_yaml.add(path)
            cfg = SourceManifest.from_yaml(path)
            children = list(cfg.selection.data_paths)
            if children:
                child_base = os.path.dirname(path)
                for child in children:
                    load_src(child, base_dir=child_base)
                return
            out.append(_LeafSourceSpec(path=path, label=_label_for_leaf(path), is_yaml=True))
            return
        out.append(_LeafSourceSpec(path=src, label=src, is_yaml=False))

    for src in roots:
        load_src(src, base_dir=None)
    return out


def _clone_args_for_leaf(
    args: WanVideoDataConfig,
    leaf: _LeafSourceSpec,
) -> WanVideoDataConfig:
    cloned = copy.deepcopy(args)
    cloned.data_paths = [leaf.path]
    cloned.data_path = leaf.path
    if args.dataset_plan is not None:
        matches = [
            binding
            for binding in args.dataset_plan.enabled_sources
            if Path(binding.manifest_path).resolve()
            == Path(leaf.path).resolve()
        ]
        if len(matches) != 1:
            raise ValueError(
                "DATA_PLAN_INDEXED_SOURCE_BINDING_AMBIGUOUS: "
                f"leaf={leaf.path!r} matches={len(matches)}"
            )
        binding = matches[0]
        cloned.clip_anchor_stride = args.training_clip_anchor_stride(binding.id)
        cloned.split_json = None
        cloned.split_jsons = (
            [str(binding.split.path)]
            if binding.split.mode == "file" and binding.split.path
            else []
        )
        cloned.split_apply_tags = []
        cloned.eval_lerobot_tags = []
        cloned._dataset_plan_episode_index_manifest_path = (
            binding.split.episode_index_manifest_path
        )
        cloned._dataset_plan_missing_repo_policy = (
            binding.split.missing_repo_policy
        )
        cloned.dataset_plan_episode_fraction = float(
            binding.sampling.episode_fraction
        )
        cloned.dataset_plan_episode_seed = int(
            binding.sampling.episode_seed
        )
        if cloned.source_runtime_profiles:
            from humaniom.data.config.runtime import apply_source_runtime_profile, source_runtime_override

            profile = source_runtime_override(args, binding.id)
            if profile is not None:
                apply_source_runtime_profile(cloned, profile)
                size = args.source_sizes.get(binding.id)
                if size is not None:
                    cloned.video_height = int(size.height)
                    cloned.video_width = int(size.width)
    return cloned
