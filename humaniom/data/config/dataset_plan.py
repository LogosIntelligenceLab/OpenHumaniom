"""Typed DatasetPlan configuration and strict training-config loader."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import yaml


DATASET_PLAN_VERSION = 1
DATASET_PLAN_KIND = "dataset_plan"
_SOURCE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_VARIABLE_PATTERN = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SAMPLING_STRATEGIES = frozenset({"concat_epoch", "weighted_cycle", "hierarchical_iid"})
_REPO_SAMPLING_STRATEGIES = frozenset({"uniform", "proportional", "size_temperature"})
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


class _FrozenDict(dict):
    """A JSON/pickle-friendly immutable mapping for frozen plan contracts.

    ``types.MappingProxyType`` prevents accidental mutation, but it cannot be
    deep-copied or pickled.  Dataset plans are embedded in runtime dataclasses
    which are cloned for each source binding and serialized by diagnostics, so
    the mapping implementation must support both operations.
    """

    @staticmethod
    def _immutable(*_args: Any, **_kwargs: Any) -> None:
        raise TypeError("DatasetPlan mappings are immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable

    def __deepcopy__(self, _memo: dict[int, Any]) -> "_FrozenDict":
        return self

    def __reduce__(self) -> tuple[type["_FrozenDict"], tuple[dict[str, Any]]]:
        return type(self), (dict(self),)


class DataPlanError(ValueError):
    """Stable DatasetPlan validation error with machine-readable context."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        context: Mapping[str, Any] | None = None,
        hint: str | None = None,
    ) -> None:
        self.code = str(code)
        self.message = str(message)
        self.context = dict(context or {})
        self.hint = None if hint is None else str(hint)
        super().__init__(f"{self.code}: {self.message}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "context": dict(self.context),
            "hint": self.hint,
        }


@dataclass(frozen=True)
class VideoSize:
    """One resolved per-view video size."""

    height: int
    width: int

    def to_dict(self) -> dict[str, int]:
        return {"height": self.height, "width": self.width}


@dataclass(frozen=True)
class RepoSamplingPolicy:
    """Sampling policy among repos inside one source binding."""

    strategy: str = "size_temperature"
    alpha: float | None = 0.6

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"strategy": self.strategy}
        if self.alpha is not None:
            result["alpha"] = self.alpha
        return result


@dataclass(frozen=True)
class SourceSamplingPolicy:
    """Resolved source-level pool and exposure policy."""

    weight: float | None = None
    episode_fraction: float = 1.0
    episode_seed: int = 42
    within_source: RepoSamplingPolicy | None = None
    weight_source: str = "unset"

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "episode_fraction": self.episode_fraction,
            "episode_seed": self.episode_seed,
        }
        if self.weight is not None:
            result["weight"] = self.weight
            result["weight_source"] = self.weight_source
        if self.within_source is not None:
            result["within_source"] = self.within_source.to_dict()
        return result


@dataclass(frozen=True)
class SplitPolicy:
    """Source-scoped train/eval split policy."""

    mode: str
    path: str | None = None
    path_logical: str | None = None
    path_repo_relative: str | None = None
    content_digest: str | None = None
    episode_index_manifest_path: str | None = None
    episode_index_manifest_logical_path: str | None = None
    episode_index_manifest_repo_path: str | None = None
    episode_index_manifest_digest: str | None = None
    eval_enabled: bool = False
    missing_repo_policy: str = "error"
    unknown_repo_policy: str = "error"
    episode_coverage_policy: str = "exact"

    def to_dict(
        self,
        *,
        include_provenance: bool = False,
        include_runtime_paths: bool = False,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {"mode": self.mode}
        result["eval_enabled"] = bool(self.eval_enabled)
        result["missing_repo_policy"] = str(self.missing_repo_policy)
        result["unknown_repo_policy"] = str(self.unknown_repo_policy)
        result["episode_coverage_policy"] = str(self.episode_coverage_policy)
        if self.path is not None:
            result["path"] = self.path_repo_relative or self.path_logical
        if self.episode_index_manifest_path is not None:
            result["episode_index_manifest"] = (
                self.episode_index_manifest_repo_path
                or self.episode_index_manifest_logical_path
            )
        if include_provenance and self.path is not None:
            result["provenance"] = {
                "logical_path": self.path_logical,
                "repo_relative_path": self.path_repo_relative,
                "content_digest": self.content_digest,
            }
            if include_runtime_paths:
                result["provenance"]["runtime_path"] = self.path
        if include_provenance and self.episode_index_manifest_path is not None:
            result["episode_index_manifest_provenance"] = {
                "logical_path": self.episode_index_manifest_logical_path,
                "repo_relative_path": self.episode_index_manifest_repo_path,
                "content_digest": self.episode_index_manifest_digest,
            }
            if include_runtime_paths:
                result["episode_index_manifest_provenance"]["runtime_path"] = (
                    self.episode_index_manifest_path
                )
        return result

    def digest_payload(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "mode": self.mode,
            "eval_enabled": bool(self.eval_enabled),
            "missing_repo_policy": str(self.missing_repo_policy),
            "unknown_repo_policy": str(self.unknown_repo_policy),
            "episode_coverage_policy": str(self.episode_coverage_policy),
        }
        if self.path is not None:
            result["path"] = _semantic_path(
                self.path_repo_relative,
                self.content_digest,
            )
            result["content_digest"] = self.content_digest
        if self.episode_index_manifest_path is not None:
            result["episode_index_manifest"] = _semantic_path(
                self.episode_index_manifest_repo_path,
                self.episode_index_manifest_digest,
            )
            result["episode_index_manifest_digest"] = self.episode_index_manifest_digest
        return result


@dataclass(frozen=True)
class SourceBinding:
    """One stable source identifier bound to a manifest and split."""

    id: str
    manifest_path: str
    manifest_logical_path: str
    manifest_repo_path: str | None
    manifest_digest: str
    enabled: bool
    split: SplitPolicy
    sampling: SourceSamplingPolicy
    source_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_metadata",
            _FrozenDict(self.source_metadata),
        )

    def to_dict(
        self,
        *,
        include_provenance: bool = False,
        include_runtime_paths: bool = False,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.id,
            "manifest": self.manifest_repo_path or self.manifest_logical_path,
            "enabled": self.enabled,
            "split": self.split.to_dict(
                include_provenance=include_provenance,
                include_runtime_paths=include_runtime_paths,
            ),
            "sampling": self.sampling.to_dict(),
        }
        if self.source_metadata:
            result["source_metadata"] = dict(self.source_metadata)
        if include_provenance:
            result["manifest_provenance"] = {
                "logical_path": self.manifest_logical_path,
                "repo_relative_path": self.manifest_repo_path,
                "content_digest": self.manifest_digest,
            }
            if include_runtime_paths:
                result["manifest_provenance"]["runtime_path"] = self.manifest_path
        return result

    def digest_payload(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.id,
            "manifest": _semantic_path(
                self.manifest_repo_path,
                self.manifest_digest,
            ),
            "manifest_digest": self.manifest_digest,
            "enabled": self.enabled,
            "split": self.split.digest_payload(),
            "sampling": self.sampling.to_dict(),
        }
        if self.source_metadata:
            result["source_metadata"] = dict(self.source_metadata)
        return result


@dataclass(frozen=True)
class SamplingPlan:
    """Resolved run-level source scheduling policy."""

    strategy: str = "concat_epoch"
    source_weights: dict[str, float] | None = None
    cycle_microbatches: int | None = None
    seed: int = 42
    target_unit: str = "sample"
    strategy_source: str = "schema_default"

    def __post_init__(self) -> None:
        if self.source_weights is None:
            object.__setattr__(self, "source_weights", {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_unit": self.target_unit,
            "strategy": self.strategy,
            "strategy_source": self.strategy_source,
            "source_weights": dict(self.source_weights or {}),
            "cycle_microbatches": self.cycle_microbatches,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class DatasetPlan:
    """Resolved, typed description of source composition for one run."""

    sources: tuple[SourceBinding, ...]
    sampling: SamplingPlan
    variables: Mapping[str, Any] = field(default_factory=dict)
    version: int = DATASET_PLAN_VERSION
    kind: str = DATASET_PLAN_KIND
    origin: str = "inline"
    plan_path: str | None = None
    plan_logical_path: str | None = None
    plan_repo_path: str | None = None
    plan_digest: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "variables", _FrozenDict(self.variables))

    @property
    def enabled_sources(self) -> tuple[SourceBinding, ...]:
        return tuple(source for source in self.sources if source.enabled)

    @property
    def source_by_id(self) -> dict[str, SourceBinding]:
        return {source.id: source for source in self.sources}

    def to_dict(
        self,
        *,
        include_provenance: bool = False,
        include_runtime_paths: bool = False,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "version": self.version,
            "kind": self.kind,
            "sources": [
                source.to_dict(
                    include_provenance=include_provenance,
                    include_runtime_paths=include_runtime_paths,
                )
                for source in self.sources
            ],
            "sampling": self.sampling.to_dict(),
        }
        if self.variables:
            result["variables"] = dict(self.variables)
        if include_provenance:
            result["provenance"] = {
                "origin": self.origin,
                "logical_path": self.plan_logical_path,
                "repo_relative_path": self.plan_repo_path,
                "content_digest": self.plan_digest,
            }
            if include_runtime_paths:
                result["provenance"]["runtime_path"] = self.plan_path
        return result

    def digest_payload(self) -> dict[str, Any]:
        plan_identity = None
        if self.plan_digest is not None:
            plan_identity = {
                "path": _semantic_path(self.plan_repo_path, self.plan_digest),
                "content_digest": self.plan_digest,
            }
        result: dict[str, Any] = {
            "schema": "humaniom.dataset_plan.v1",
            "canonicalization_version": 1,
            "version": self.version,
            "kind": self.kind,
            "sources": [source.digest_payload() for source in self.sources],
            "sampling": self.sampling.to_dict(),
            "plan_identity": plan_identity,
        }
        if self.variables:
            result["variables"] = dict(self.variables)
        return result

    def digest(self) -> str:
        payload = json.dumps(
            self.digest_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        return "blake2s:" + hashlib.blake2s(payload).hexdigest()


def load_dataset_plan(
    config: Mapping[str, Any],
    *,
    repo_root: str | Path | None = None,
) -> DatasetPlan | None:
    """Resolve inline source bindings or an external DatasetPlan."""

    root = _normalize_repo_root(repo_root)
    data = _optional_mapping(config.get("data"), field="data")
    inline_sources = data.get("sources")
    plan_value = data.get("plan")

    has_inline = inline_sources is not None
    has_external = plan_value is not None and str(plan_value).strip() != ""
    if "source_manifest" in data:
        raise DataPlanError(
            "DATA_PLAN_INPUT_CONFLICT",
            "Unsupported data.source_manifest. Declare a source in data.sources or use data.plan.",
        )
    if has_inline and has_external:
        raise DataPlanError("DATA_PLAN_INPUT_CONFLICT", "data.sources and data.plan are mutually exclusive")
    if not has_inline and not has_external:
        return None

    _validate_source_scoped_fields(data)
    experiment_seed = _experiment_seed(config)
    if has_external:
        raw_plan, plan_provenance = _load_external_plan(plan_value, root)
        origin = "external"
    else:
        if not isinstance(inline_sources, list):
            raise DataPlanError(
                "DATA_PLAN_INVALID_FIELD",
                "data.sources must be list[mapping]",
                context={"field": "data.sources"},
            )
        raw_plan = {
            "version": DATASET_PLAN_VERSION,
            "kind": DATASET_PLAN_KIND,
            "variables": data.get("variables"),
            "sources": inline_sources,
        }
        plan_provenance = None
        origin = "inline"

    _reject_unknown(
        raw_plan,
        {
            "version",
            "kind",
            "variables",
            "sources",
            "sampling",
        },
        context="DatasetPlan",
    )
    version = _strict_int(raw_plan.get("version"), field="version")
    if version != DATASET_PLAN_VERSION:
        raise DataPlanError(
            "DATA_PLAN_SCHEMA_VERSION_UNSUPPORTED",
            f"unsupported DatasetPlan version={version}; expected {DATASET_PLAN_VERSION}",
        )
    if raw_plan.get("kind") != DATASET_PLAN_KIND:
        raise DataPlanError(
            "DATA_PLAN_KIND_INVALID",
            f"kind must be {DATASET_PLAN_KIND!r}",
            context={"kind": raw_plan.get("kind")},
        )

    variables = _optional_mapping(raw_plan.get("variables"), field="variables")

    raw_sources = raw_plan.get("sources")
    if not isinstance(raw_sources, list):
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            "DatasetPlan sources must be list[mapping]",
            context={"field": "sources"},
        )
    if not raw_sources:
        raise DataPlanError(
            "DATA_PLAN_NO_TRAIN_SOURCE",
            "DatasetPlan must contain at least one source binding",
        )
    source_entries = [
        _parse_source_binding(
            value,
            index=index,
            repo_root=root,
            experiment_seed=experiment_seed,
            variables=variables,
        )
        for index, value in enumerate(raw_sources)
    ]
    _validate_source_ids(source_entries)

    raw_sampling = raw_plan.get("sampling")
    external_sampling = _parse_schedule_mapping(
        raw_sampling,
        field="sampling",
        allow_source_weights=False,
    )
    run_sampling = _parse_schedule_mapping(
        data.get("sampling"),
        field="data.sampling",
        allow_source_weights=True,
    )
    source_entries, sampling = _resolve_sampling(
        source_entries,
        external_sampling=external_sampling,
        run_sampling=run_sampling,
        experiment_seed=experiment_seed,
        external_plan=has_external,
    )

    enabled_sources = [source for source in source_entries if source.enabled]
    if not enabled_sources:
        raise DataPlanError(
            "DATA_PLAN_NO_TRAIN_SOURCE",
            "DatasetPlan has no enabled source bindings",
        )

    provenance_values = plan_provenance or (None, None, None, None)
    return DatasetPlan(
        sources=tuple(source_entries),
        sampling=sampling,
        variables=variables,
        origin=origin,
        plan_path=provenance_values[0],
        plan_logical_path=provenance_values[1],
        plan_repo_path=provenance_values[2],
        plan_digest=provenance_values[3],
    )


def resolve_source_sizes(
    config: Mapping[str, Any],
    dataset_plan: DatasetPlan | None,
) -> dict[str, VideoSize]:
    """Resolve global video size plus source-id overrides for enabled sources."""

    data = _optional_mapping(config.get("data"), field="data")
    video = _optional_mapping(data.get("video"), field="data.video")
    raw_overrides = video.get("source_sizes")
    if raw_overrides is None:
        raw_overrides = {}
    if not isinstance(raw_overrides, Mapping):
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            "data.video.source_sizes must be a mapping",
            context={"field": "data.video.source_sizes"},
        )
    if dataset_plan is None:
        if raw_overrides:
            raise DataPlanError(
                "DATA_VIDEO_SOURCE_SIZE_UNKNOWN",
                "data.video.source_sizes requires data.sources or data.plan",
                context={"source_ids": sorted(str(key) for key in raw_overrides)},
            )
        return {}

    default_size = VideoSize(
        height=_positive_int(video.get("height", 224), field="data.video.height"),
        width=_positive_int(video.get("width", 224), field="data.video.width"),
    )
    source_by_id = dataset_plan.source_by_id
    normalized_overrides: dict[str, VideoSize] = {}
    normalized_overrides.update(
        _project_video_size_map(
            data,
            dataset_plan=dataset_plan,
            repo_root=_repo_root_for_source_binding(dataset_plan.enabled_sources[0]),
        )
    )
    for raw_source_id, raw_size in raw_overrides.items():
        source_id = str(raw_source_id)
        source = source_by_id.get(source_id)
        if source is None:
            raise DataPlanError(
                "DATA_VIDEO_SOURCE_SIZE_UNKNOWN",
                f"source_sizes references unknown source id {source_id!r}",
                context={"source_id": source_id},
            )
        if not source.enabled:
            raise DataPlanError(
                "DATA_VIDEO_SOURCE_SIZE_DISABLED",
                f"source_sizes references disabled source id {source_id!r}",
                context={"source_id": source_id},
            )
        if not isinstance(raw_size, Mapping):
            raise DataPlanError(
                "DATA_PLAN_INVALID_FIELD",
                f"source_sizes.{source_id} must be a mapping",
            )
        _reject_unknown(
            raw_size,
            {"height", "width"},
            context=f"data.video.source_sizes.{source_id}",
        )
        if "height" not in raw_size or "width" not in raw_size:
            raise DataPlanError(
                "DATA_VIDEO_SIZE_PARTIAL",
                f"source_sizes.{source_id} must define both height and width",
                context={"source_id": source_id},
            )
        normalized_overrides[source_id] = VideoSize(
            height=_positive_int(
                raw_size["height"],
                field=f"data.video.source_sizes.{source_id}.height",
                error_code="DATA_VIDEO_SIZE_INVALID",
            ),
            width=_positive_int(
                raw_size["width"],
                field=f"data.video.source_sizes.{source_id}.width",
                error_code="DATA_VIDEO_SIZE_INVALID",
            ),
        )

    return {
        source.id: normalized_overrides.get(source.id, default_size)
        for source in dataset_plan.enabled_sources
    }


def _project_video_size_map(
    data: Mapping[str, Any],
    *,
    dataset_plan: DatasetPlan,
    repo_root: Path,
) -> dict[str, VideoSize]:
    """Project the old manifest-keyed size lookup into DatasetPlan source ids.

    The pre-DatasetPlan backend resolved a source by walking its manifest
    ``include`` chain and looking up the first matching path. Keep that lookup
    contract at the typed-config boundary so the backend has one owner for
    resolved source sizes.
    """

    optional_paths = _optional_mapping(
        data.get("optional_paths"),
        field="data.optional_paths",
    )
    map_value = optional_paths.get("video_size_map_path")
    if map_value is None or not str(map_value).strip():
        return {}
    resolved_map = _resolve_existing_file(
        map_value,
        repo_root=repo_root,
        missing_code="DATA_VIDEO_SIZE_MAP_NOT_FOUND",
        field="data.optional_paths.video_size_map_path",
    )
    lookup = _load_video_size_map(
        Path(resolved_map[0]),
        repo_root=repo_root,
    )
    projected: dict[str, VideoSize] = {}
    for source in dataset_plan.enabled_sources:
        for alias in _source_manifest_aliases(
            Path(source.manifest_path),
            repo_root=repo_root,
        ):
            size = lookup.get(alias)
            if size is not None:
                projected[source.id] = size
                break
    return projected


def _load_video_size_map(
    path: Path,
    *,
    repo_root: Path,
    _stack: tuple[Path, ...] = (),
) -> dict[Path, VideoSize]:
    """Load an include-aware manifest-size map with old-repo precedence."""

    resolved_path = path.expanduser().resolve()
    if resolved_path in _stack:
        chain = [candidate.as_posix() for candidate in (*_stack, resolved_path)]
        raise DataPlanError(
            "DATA_VIDEO_SIZE_MAP_INVALID",
            "video size map include cycle",
            context={"include_chain": chain},
        )
    if not resolved_path.is_file():
        raise DataPlanError(
            "DATA_VIDEO_SIZE_MAP_NOT_FOUND",
            f"video size map include does not exist: {resolved_path}",
            context={"path": resolved_path.as_posix()},
        )
    try:
        raw = yaml.safe_load(resolved_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise DataPlanError(
            "DATA_VIDEO_SIZE_MAP_INVALID",
            f"failed to parse video size map: {exc}",
            context={"path": resolved_path.as_posix()},
        ) from exc
    if not isinstance(raw, Mapping):
        raise DataPlanError(
            "DATA_VIDEO_SIZE_MAP_INVALID",
            "video size map must contain a mapping",
            context={"path": resolved_path.as_posix()},
        )

    includes = raw.get("include", raw.get("includes"))
    if includes is None:
        include_values: list[str] = []
    elif isinstance(includes, str):
        include_values = [includes]
    elif isinstance(includes, list) and all(
        isinstance(value, str) for value in includes
    ):
        include_values = list(includes)
    else:
        raise DataPlanError(
            "DATA_VIDEO_SIZE_MAP_INVALID",
            "video size map include must be a string or list[str]",
            context={"path": resolved_path.as_posix()},
        )

    lookup: dict[Path, VideoSize] = {}
    for include_value in include_values:
        include_path = _resolve_map_relative_path(
            include_value,
            base_dir=resolved_path.parent,
            repo_root=repo_root,
        )
        lookup.update(
            _load_video_size_map(
                include_path,
                repo_root=repo_root,
                _stack=(*_stack, resolved_path),
            )
        )

    mapping = raw.get("datasets", raw)
    if not isinstance(mapping, Mapping):
        raise DataPlanError(
            "DATA_VIDEO_SIZE_MAP_INVALID",
            "video size map datasets must be a mapping",
            context={"path": resolved_path.as_posix()},
        )
    for raw_manifest, raw_size in mapping.items():
        if raw_manifest in {"include", "includes"}:
            continue
        if not isinstance(raw_size, Mapping):
            continue
        height = raw_size.get("height", raw_size.get("h"))
        width = raw_size.get("width", raw_size.get("w"))
        if height is None or width is None:
            raise DataPlanError(
                "DATA_VIDEO_SIZE_PARTIAL",
                "video size map entries must define both height and width",
                context={
                    "map": resolved_path.as_posix(),
                    "manifest": str(raw_manifest),
                },
            )
        manifest_path = _resolve_map_relative_path(
            str(raw_manifest),
            base_dir=resolved_path.parent,
            repo_root=repo_root,
        )
        lookup[manifest_path] = VideoSize(
            height=_positive_int(
                height,
                field=f"video_size_map.{raw_manifest}.height",
                error_code="DATA_VIDEO_SIZE_INVALID",
            ),
            width=_positive_int(
                width,
                field=f"video_size_map.{raw_manifest}.width",
                error_code="DATA_VIDEO_SIZE_INVALID",
            ),
        )
    return lookup


def _source_manifest_aliases(
    path: Path,
    *,
    repo_root: Path,
    _seen: frozenset[Path] = frozenset(),
) -> tuple[Path, ...]:
    """Return a source manifest followed by its recursive include aliases."""

    resolved_path = path.expanduser().resolve()
    if resolved_path in _seen:
        return ()
    aliases = [resolved_path]
    if not resolved_path.is_file():
        return tuple(aliases)
    try:
        raw = yaml.safe_load(resolved_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return tuple(aliases)
    if not isinstance(raw, Mapping):
        return tuple(aliases)
    includes = raw.get("include", raw.get("includes"))
    if isinstance(includes, str):
        include_values = [includes]
    elif isinstance(includes, list):
        include_values = [value for value in includes if isinstance(value, str)]
    else:
        include_values = []
    for include_value in include_values:
        include_path = _resolve_map_relative_path(
            include_value,
            base_dir=resolved_path.parent,
            repo_root=repo_root,
        )
        aliases.extend(
            _source_manifest_aliases(
                include_path,
                repo_root=repo_root,
                _seen=_seen | {resolved_path},
            )
        )
    return tuple(dict.fromkeys(aliases))


def _resolve_map_relative_path(
    value: str,
    *,
    base_dir: Path,
    repo_root: Path,
) -> Path:
    """Resolve old config paths: local relative first, then repository root."""

    candidate = Path(str(value)).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    local_candidate = (base_dir / candidate).resolve()
    if local_candidate.exists():
        return local_candidate
    return (repo_root / candidate).resolve()


def _repo_root_for_source_binding(source: SourceBinding) -> Path:
    repo_path = source.manifest_repo_path
    if not repo_path:
        return _DEFAULT_REPO_ROOT
    candidate = Path(source.manifest_path).resolve()
    for _ in Path(repo_path).parts:
        candidate = candidate.parent
    if (candidate / repo_path).resolve() == Path(source.manifest_path).resolve():
        return candidate
    return _DEFAULT_REPO_ROOT


def _parse_source_binding(
    value: Any,
    *,
    index: int,
    repo_root: Path,
    experiment_seed: int,
    variables: Mapping[str, Any],
) -> SourceBinding:
    if not isinstance(value, Mapping):
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            f"sources[{index}] must be a mapping",
        )
    _reject_unknown(
        value,
        {"id", "manifest", "enabled", "split", "sampling", "source_metadata"},
        context=f"sources[{index}]",
    )
    source_id = value.get("id")
    if not isinstance(source_id, str) or not _SOURCE_ID_PATTERN.fullmatch(source_id):
        raise DataPlanError(
            "DATA_PLAN_SOURCE_ID_INVALID",
            f"sources[{index}].id must match {_SOURCE_ID_PATTERN.pattern!r}",
            context={"source_id": source_id},
        )
    manifest_value = value.get("manifest")
    manifest = _resolve_existing_file(
        manifest_value,
        repo_root=repo_root,
        missing_code="DATA_PLAN_MANIFEST_NOT_FOUND",
        field=f"sources[{index}].manifest",
        variables=variables,
    )
    enabled = value.get("enabled", True)
    if not isinstance(enabled, bool):
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            f"sources[{index}].enabled must be bool",
        )
    split = _parse_split(
        value.get("split"),
        source_id=source_id,
        repo_root=repo_root,
    )
    sampling = _parse_source_sampling(
        value.get("sampling"),
        source_id=source_id,
        experiment_seed=experiment_seed,
    )
    source_metadata = _parse_source_metadata(
        value.get("source_metadata"),
        source_id=source_id,
    )
    return SourceBinding(
        id=source_id,
        manifest_path=manifest[0],
        manifest_logical_path=manifest[1],
        manifest_repo_path=manifest[2],
        manifest_digest=manifest[3],
        enabled=enabled,
        split=split,
        sampling=sampling,
        source_metadata=source_metadata,
    )


def _parse_split(
    value: Any,
    *,
    source_id: str,
    repo_root: Path,
) -> SplitPolicy:
    if not isinstance(value, Mapping):
        raise DataPlanError(
            "DATA_PLAN_SPLIT_MODE_INVALID",
            f"source {source_id!r} must define split.mode",
            context={"source_id": source_id},
        )
    _reject_unknown(
        value,
        {
            "mode",
            "path",
            "episode_index_manifest",
            "eval_enabled",
            "missing_repo_policy",
            "unknown_repo_policy",
            "episode_coverage_policy",
        },
        context=f"source {source_id} split",
    )
    mode = value.get("mode")
    if mode not in {"file", "train_only"}:
        raise DataPlanError(
            "DATA_PLAN_SPLIT_MODE_INVALID",
            f"source {source_id!r} has unsupported split mode {mode!r}",
            context={"source_id": source_id, "mode": mode},
        )
    path_value = value.get("path")
    episode_index_manifest_value = value.get("episode_index_manifest")
    eval_enabled = value.get("eval_enabled", mode == "file")
    if not isinstance(eval_enabled, bool):
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            f"source {source_id!r} split.eval_enabled must be bool",
            context={"source_id": source_id},
        )
    missing_repo_policy = str(value.get("missing_repo_policy", "error")).strip()
    if missing_repo_policy not in {"error", "skip"}:
        raise DataPlanError(
            "DATA_PLAN_SPLIT_POLICY_INVALID",
            f"source {source_id!r} has invalid missing_repo_policy",
            context={
                "source_id": source_id,
                "missing_repo_policy": missing_repo_policy,
            },
        )
    unknown_repo_policy = str(value.get("unknown_repo_policy", "error")).strip()
    if unknown_repo_policy not in {"error", "ignore"}:
        raise DataPlanError(
            "DATA_PLAN_SPLIT_POLICY_INVALID",
            f"source {source_id!r} has invalid unknown_repo_policy",
            context={
                "source_id": source_id,
                "unknown_repo_policy": unknown_repo_policy,
            },
        )
    episode_coverage_policy = str(value.get("episode_coverage_policy", "exact")).strip()
    if episode_coverage_policy not in {"exact", "subset"}:
        raise DataPlanError(
            "DATA_PLAN_SPLIT_POLICY_INVALID",
            f"source {source_id!r} has invalid episode_coverage_policy",
            context={
                "source_id": source_id,
                "episode_coverage_policy": episode_coverage_policy,
            },
        )
    if mode == "train_only":
        if path_value is not None and str(path_value).strip() != "":
            raise DataPlanError(
                "DATA_PLAN_SPLIT_PATH_FORBIDDEN",
                f"source {source_id!r} uses train_only and cannot define split.path",
                context={"source_id": source_id},
            )
        if (
            episode_index_manifest_value is not None
            and str(episode_index_manifest_value).strip() != ""
        ):
            raise DataPlanError(
                "DATA_PLAN_SPLIT_PATH_FORBIDDEN",
                f"source {source_id!r} uses train_only and cannot define "
                "split.episode_index_manifest",
                context={"source_id": source_id},
            )
        if eval_enabled:
            raise DataPlanError(
                "DATA_PLAN_SPLIT_POLICY_INVALID",
                f"source {source_id!r} uses train_only and cannot enable eval",
                context={"source_id": source_id},
            )
        if (
            missing_repo_policy != "error"
            or unknown_repo_policy != "error"
            or episode_coverage_policy != "exact"
        ):
            raise DataPlanError(
                "DATA_PLAN_SPLIT_POLICY_INVALID",
                f"source {source_id!r} uses train_only and cannot set repo policies",
                context={"source_id": source_id},
            )
        return SplitPolicy(mode=mode, eval_enabled=False)
    if path_value is None or str(path_value).strip() == "":
        raise DataPlanError(
            "DATA_PLAN_SPLIT_PATH_REQUIRED",
            f"source {source_id!r} uses split.mode=file and requires split.path",
            context={"source_id": source_id},
        )
    resolved = _resolve_existing_file(
        path_value,
        repo_root=repo_root,
        missing_code="DATA_PLAN_SPLIT_FILE_NOT_FOUND",
        field=f"source {source_id} split.path",
    )
    resolved_index_manifest = None
    if (
        episode_index_manifest_value is not None
        and str(episode_index_manifest_value).strip()
    ):
        resolved_index_manifest = _resolve_existing_file(
            episode_index_manifest_value,
            repo_root=repo_root,
            missing_code="DATA_PLAN_MANIFEST_NOT_FOUND",
            field=f"source {source_id} split.episode_index_manifest",
        )
    return SplitPolicy(
        mode=mode,
        path=resolved[0],
        path_logical=resolved[1],
        path_repo_relative=resolved[2],
        content_digest=resolved[3],
        episode_index_manifest_path=(
            resolved_index_manifest[0] if resolved_index_manifest is not None else None
        ),
        episode_index_manifest_logical_path=(
            resolved_index_manifest[1] if resolved_index_manifest is not None else None
        ),
        episode_index_manifest_repo_path=(
            resolved_index_manifest[2] if resolved_index_manifest is not None else None
        ),
        episode_index_manifest_digest=(
            resolved_index_manifest[3] if resolved_index_manifest is not None else None
        ),
        eval_enabled=eval_enabled,
        missing_repo_policy=missing_repo_policy,
        unknown_repo_policy=unknown_repo_policy,
        episode_coverage_policy=episode_coverage_policy,
    )


def _parse_source_sampling(
    value: Any,
    *,
    source_id: str,
    experiment_seed: int,
) -> SourceSamplingPolicy:
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            f"source {source_id!r} sampling must be a mapping",
        )
    _reject_unknown(
        value,
        {"weight", "episode_fraction", "episode_seed", "within_source"},
        context=f"source {source_id} sampling",
    )
    weight = None
    weight_source = "unset"
    if "weight" in value and value.get("weight") is not None:
        weight = _positive_finite_float(
            value["weight"],
            field=f"source {source_id} sampling.weight",
            error_code="DATA_PLAN_WEIGHT_INVALID",
        )
        weight_source = "binding"
    fraction = _finite_float(
        value.get("episode_fraction", 1.0),
        field=f"source {source_id} sampling.episode_fraction",
        error_code="DATA_PLAN_EPISODE_FRACTION_INVALID",
    )
    if fraction <= 0.0 or fraction > 1.0:
        raise DataPlanError(
            "DATA_PLAN_EPISODE_FRACTION_INVALID",
            f"source {source_id!r} episode_fraction must be in (0, 1]",
            context={"source_id": source_id, "value": fraction},
        )
    episode_seed = _inherited_seed(
        value.get("episode_seed"),
        experiment_seed=experiment_seed,
        field=f"source {source_id} sampling.episode_seed",
    )
    within = None
    if value.get("within_source") is not None:
        within = _parse_repo_sampling(value["within_source"], source_id=source_id)
    return SourceSamplingPolicy(
        weight=weight,
        episode_fraction=fraction,
        episode_seed=episode_seed,
        within_source=within,
        weight_source=weight_source,
    )


def _parse_repo_sampling(value: Any, *, source_id: str) -> RepoSamplingPolicy:
    if not isinstance(value, Mapping):
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            f"source {source_id!r} within_source must be a mapping",
        )
    _reject_unknown(
        value,
        {"strategy", "alpha"},
        context=f"source {source_id} within_source",
    )
    strategy = value.get("strategy", "size_temperature")
    if strategy not in _REPO_SAMPLING_STRATEGIES:
        raise DataPlanError(
            "DATA_PLAN_SAMPLING_STRATEGY_INVALID",
            f"source {source_id!r} has unsupported within_source strategy {strategy!r}",
        )
    if strategy == "size_temperature":
        alpha = _positive_finite_float(
            value.get("alpha", 0.6),
            field=f"source {source_id} within_source.alpha",
            error_code="DATA_PLAN_WEIGHT_INVALID",
        )
    else:
        if value.get("alpha") is not None:
            raise DataPlanError(
                "DATA_PLAN_SAMPLING_MODE_CONFLICT",
                f"source {source_id!r} within_source.alpha is only valid for size_temperature",
            )
        alpha = None
    return RepoSamplingPolicy(strategy=strategy, alpha=alpha)


def _parse_schedule_mapping(
    value: Any,
    *,
    field: str,
    allow_source_weights: bool,
) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            f"{field} must be a mapping",
        )
    allowed = {"strategy", "cycle_microbatches", "seed"}
    if allow_source_weights:
        allowed.add("source_weights")
    _reject_unknown(value, allowed, context=field)
    result = dict(value)
    if "source_weights" in result:
        weights = result["source_weights"]
        if weights is None:
            result["source_weights"] = {}
        elif not isinstance(weights, Mapping):
            raise DataPlanError(
                "DATA_PLAN_INVALID_FIELD",
                f"{field}.source_weights must be a mapping",
            )
        else:
            result["source_weights"] = dict(weights)
    return result


def _resolve_sampling(
    sources: list[SourceBinding],
    *,
    external_sampling: Mapping[str, Any],
    run_sampling: Mapping[str, Any],
    experiment_seed: int,
    external_plan: bool,
) -> tuple[list[SourceBinding], SamplingPlan]:
    schedule = dict(external_sampling)
    strategy_source = (
        "external_plan" if schedule.get("strategy") is not None else "schema_default"
    )
    for key in ("strategy", "cycle_microbatches", "seed"):
        if key in run_sampling and run_sampling[key] is not None:
            schedule[key] = run_sampling[key]
            if key == "strategy":
                strategy_source = "training_override"

    overrides = dict(run_sampling.get("source_weights") or {})
    source_by_id = {source.id: source for source in sources}
    normalized_overrides: dict[str, float] = {}
    for raw_source_id, value in overrides.items():
        source_id = str(raw_source_id)
        source = source_by_id.get(source_id)
        if source is None:
            raise DataPlanError(
                "DATA_PLAN_SOURCE_UNKNOWN",
                f"source_weights references unknown source id {source_id!r}",
                context={"source_id": source_id},
            )
        if not source.enabled:
            raise DataPlanError(
                "DATA_PLAN_SOURCE_DISABLED_OVERRIDE",
                f"source_weights references disabled source id {source_id!r}",
                context={"source_id": source_id},
            )
        normalized_overrides[source_id] = _positive_finite_float(
            value,
            field=f"data.sampling.source_weights.{source_id}",
            error_code="DATA_PLAN_WEIGHT_INVALID",
        )

    explicit_binding_policy = any(
        source.sampling.weight is not None or source.sampling.within_source is not None
        for source in sources
    )
    strategy = schedule.get("strategy")
    if strategy is None:
        if normalized_overrides:
            strategy = "weighted_cycle"
            strategy_source = "source_weights"
        elif explicit_binding_policy:
            raise DataPlanError(
                "DATA_PLAN_SAMPLING_MODE_CONFLICT",
                "binding weight/within_source requires explicit strategy=weighted_cycle",
                hint="Set data.sampling.strategy=weighted_cycle or remove the binding policy.",
            )
        else:
            strategy = "concat_epoch"
            strategy_source = "schema_default"
    if strategy not in _SAMPLING_STRATEGIES:
        raise DataPlanError(
            "DATA_PLAN_SAMPLING_STRATEGY_INVALID",
            f"unsupported sampling strategy {strategy!r}",
            context={"strategy": strategy},
        )
    if external_plan and explicit_binding_policy:
        external_strategy = external_sampling.get("strategy")
        if external_strategy != "weighted_cycle":
            raise DataPlanError(
                "DATA_PLAN_SAMPLING_MODE_CONFLICT",
                "external plan binding weights/within_source require plan-level "
                "strategy=weighted_cycle",
            )

    seed = _inherited_seed(
        schedule.get("seed"),
        experiment_seed=experiment_seed,
        field="data.sampling.seed",
    )
    cycle_value = schedule.get("cycle_microbatches")
    if strategy != "weighted_cycle":
        if explicit_binding_policy or normalized_overrides:
            raise DataPlanError(
                "DATA_PLAN_SAMPLING_MODE_CONFLICT",
                f"{strategy} cannot be combined with source weights or within_source policy",
            )
        if cycle_value is not None:
            raise DataPlanError(
                "DATA_PLAN_SAMPLING_MODE_CONFLICT",
                "cycle_microbatches is only valid for weighted_cycle",
            )
        resolved_sources = sources
        source_weights: dict[str, float] = {}
        cycle_microbatches = None
    else:
        cycle_microbatches = _positive_int(
            100 if cycle_value is None else cycle_value,
            field="data.sampling.cycle_microbatches",
        )
        resolved_sources = []
        source_weights = {}
        for source in sources:
            source_sampling = source.sampling
            if source.enabled:
                if source.id in normalized_overrides:
                    weight = normalized_overrides[source.id]
                    weight_source = "run_override"
                elif source_sampling.weight is not None:
                    weight = source_sampling.weight
                    weight_source = "binding"
                else:
                    weight = 1.0
                    weight_source = "schema_default"
                within = source_sampling.within_source or RepoSamplingPolicy()
                source_weights[source.id] = weight
                source_sampling = replace(
                    source_sampling,
                    weight=weight,
                    weight_source=weight_source,
                    within_source=within,
                )
            resolved_sources.append(replace(source, sampling=source_sampling))

    return resolved_sources, SamplingPlan(
        strategy=strategy,
        source_weights=source_weights,
        cycle_microbatches=cycle_microbatches,
        seed=seed,
        strategy_source=strategy_source,
    )


def _validate_source_ids(sources: list[SourceBinding]) -> None:
    seen: set[str] = set()
    duplicates: list[str] = []
    for source in sources:
        if source.id in seen:
            duplicates.append(source.id)
        seen.add(source.id)
    if duplicates:
        raise DataPlanError(
            "DATA_PLAN_DUPLICATE_SOURCE_ID",
            f"DatasetPlan source ids must be unique: {sorted(set(duplicates))}",
            context={"source_ids": sorted(set(duplicates))},
        )


def _validate_source_scoped_fields(data: Mapping[str, Any]) -> None:
    conflicts: list[str] = []
    selection = data.get("selection")
    if isinstance(selection, Mapping):
        for key in (
            "split_json",
            "split_jsons",
            "split_apply_tags",
            "eval_lerobot_tags",
        ):
            value = selection.get(key)
            if value not in (None, [], {}):
                conflicts.append(f"data.selection.{key}")
    optional_paths = data.get("optional_paths")
    if isinstance(optional_paths, Mapping):
        value = optional_paths.get("video_size_map_path")
        if (
            value is not None
            and str(value).strip() != ""
            and str(data.get("backend", "")) != "indexed_multi_source"
        ):
            conflicts.append("data.optional_paths.video_size_map_path")
    if conflicts:
        raise DataPlanError(
            "DATA_PLAN_INPUT_CONFLICT",
            "DatasetPlan cannot be combined with legacy split/video-size fields",
            context={"fields": conflicts},
        )


def _load_external_plan(
    value: Any,
    repo_root: Path,
    *,
    _seen: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], tuple[str, str, str | None, str]]:
    resolved = _resolve_existing_file(
        value,
        repo_root=repo_root,
        missing_code="DATA_PLAN_MANIFEST_NOT_FOUND",
        field="data.plan",
    )
    runtime_path = str(Path(resolved[0]).resolve())
    if runtime_path in _seen:
        raise DataPlanError(
            "DATA_PLAN_INCLUDE_CYCLE",
            "external DatasetPlan extends chain contains a cycle",
            context={"path": resolved[1]},
        )
    try:
        raw = yaml.safe_load(Path(resolved[0]).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            f"failed to parse DatasetPlan YAML: {exc}",
            context={"path": resolved[1]},
        ) from exc
    if not isinstance(raw, dict):
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            "external DatasetPlan must have a mapping top level",
            context={"path": resolved[1]},
        )
    extends = raw.pop("extends", None)
    if extends is not None:
        base, _ = _load_external_plan(
            extends,
            repo_root,
            _seen=_seen | {runtime_path},
        )
        if raw.get("version", base.get("version")) != base.get("version"):
            raise DataPlanError(
                "DATA_PLAN_SCHEMA_VERSION_UNSUPPORTED",
                "extended DatasetPlan must keep the base version",
            )
        if raw.get("kind", base.get("kind")) != base.get("kind"):
            raise DataPlanError(
                "DATA_PLAN_KIND_INVALID",
                "extended DatasetPlan must keep the base kind",
            )
        base_sources = list(base.get("sources") or [])
        child_sources = list(raw.get("sources") or [])
        child_source_ids = [
            str(source.get("id"))
            for source in child_sources
            if isinstance(source, Mapping) and source.get("id") is not None
        ]
        duplicate_child_ids = {
            source_id
            for source_id in child_source_ids
            if child_source_ids.count(source_id) > 1
        }
        base_source_positions = {
            str(source.get("id")): index
            for index, source in enumerate(base_sources)
            if isinstance(source, Mapping) and source.get("id") is not None
        }
        appended_sources: list[Any] = []
        for source in child_sources:
            source_id = (
                str(source.get("id"))
                if isinstance(source, Mapping) and source.get("id") is not None
                else None
            )
            if (
                source_id is not None
                and source_id not in duplicate_child_ids
                and source_id in base_source_positions
            ):
                base_sources[base_source_positions[source_id]] = source
            else:
                appended_sources.append(source)
        raw = {
            "version": raw.get("version", base.get("version")),
            "kind": raw.get("kind", base.get("kind")),
            "variables": {
                **dict(_optional_mapping(base.get("variables"), field="variables")),
                **dict(_optional_mapping(raw.get("variables"), field="variables")),
            },
            "sources": [
                *base_sources,
                *appended_sources,
            ],
            "sampling": raw.get("sampling", base.get("sampling")),
        }
    return raw, resolved


def _resolve_existing_file(
    value: Any,
    *,
    repo_root: Path,
    missing_code: str,
    field: str,
    variables: Mapping[str, Any] | None = None,
) -> tuple[str, str, str | None, str]:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise DataPlanError(
            missing_code,
            f"{field} must name an existing file",
            context={"field": field, "path": value},
        )
    logical_path = _resolve_braced_variables(
        str(value),
        variables=variables,
        field=field,
        error_code="DATA_PLAN_VARIABLE_MISSING",
    )
    candidate = Path(logical_path).expanduser()
    if not candidate.is_absolute():
        candidate = repo_root / candidate
    runtime_path = candidate.resolve()
    if not runtime_path.is_file():
        raise DataPlanError(
            missing_code,
            f"{field} does not exist: {logical_path}",
            context={"field": field, "path": logical_path},
        )
    try:
        repo_path = runtime_path.relative_to(repo_root).as_posix()
    except ValueError:
        repo_path = None
    content_digest = hashlib.blake2s(runtime_path.read_bytes()).hexdigest()
    return str(runtime_path), logical_path, repo_path, content_digest


def _parse_source_metadata(
    value: Any,
    *,
    source_id: str,
) -> Mapping[str, Any]:
    metadata = _optional_mapping(value, field=f"sources[{source_id}].source_metadata")
    if not metadata:
        return {}
    _reject_unknown(
        metadata,
        {"expected_rows", "expected_size_bytes", "expected_row_groups"},
        context=f"sources[{source_id}].source_metadata",
    )
    return {
        key: _positive_int(
            raw_value, field=f"sources[{source_id}].source_metadata.{key}"
        )
        for key, raw_value in metadata.items()
    }


def _resolve_braced_variables(
    value: str,
    *,
    variables: Mapping[str, Any] | None,
    field: str,
    error_code: str,
) -> str:
    if "{" not in value:
        return value

    if variables is None:
        missing = _VARIABLE_PATTERN.search(value)
        if missing is None:
            return value
        name = missing.group(1)
        raise DataPlanError(
            error_code,
            f"{field} references missing variable {name!r}",
            context={"field": field, "path": value, "variable": name},
        )

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            raise DataPlanError(
                error_code,
                f"{field} references missing variable {name!r}",
                context={"field": field, "path": value, "variable": name},
            )
        return str(variables[name])

    return _VARIABLE_PATTERN.sub(replace, value)


def _semantic_path(repo_path: str | None, content_digest: str | None) -> str | None:
    if repo_path is not None:
        return repo_path
    if content_digest is not None:
        return f"external-content:{content_digest}"
    return None


def _normalize_repo_root(value: str | Path | None) -> Path:
    root = _DEFAULT_REPO_ROOT if value is None else Path(value).expanduser()
    return root.resolve()


def _optional_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            f"{field} must be a mapping",
        )
    return value


def _reject_unknown(
    value: Mapping[str, Any],
    allowed: set[str],
    *,
    context: str,
) -> None:
    unknown = sorted(str(key) for key in set(value) - allowed)
    if unknown:
        raise DataPlanError(
            "DATA_PLAN_UNKNOWN_FIELD",
            f"{context} contains unknown fields: {unknown}",
            context={"location": context, "fields": unknown},
        )


def _experiment_seed(config: Mapping[str, Any]) -> int:
    experiment = config.get("experiment")
    if not isinstance(experiment, Mapping):
        return 42
    return _strict_int(experiment.get("seed", 42), field="experiment.seed")


def _inherited_seed(value: Any, *, experiment_seed: int, field: str) -> int:
    if value is None or value == "inherit_experiment_seed":
        return experiment_seed
    return _strict_int(value, field=field)


def _strict_int(value: Any, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DataPlanError(
            "DATA_PLAN_INVALID_FIELD",
            f"{field} must be an integer",
            context={"field": field, "value": value},
        )
    return int(value)


def _positive_int(
    value: Any,
    *,
    field: str,
    error_code: str = "DATA_PLAN_INVALID_FIELD",
) -> int:
    result = _strict_int(value, field=field)
    if result <= 0:
        raise DataPlanError(
            error_code,
            f"{field} must be a positive integer",
            context={"field": field, "value": value},
        )
    return result


def _finite_float(value: Any, *, field: str, error_code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DataPlanError(
            error_code,
            f"{field} must be a finite number",
            context={"field": field, "value": value},
        )
    result = float(value)
    if not math.isfinite(result):
        raise DataPlanError(
            error_code,
            f"{field} must be finite",
            context={"field": field, "value": value},
        )
    return result


def _positive_finite_float(value: Any, *, field: str, error_code: str) -> float:
    result = _finite_float(value, field=field, error_code=error_code)
    if result <= 0.0:
        raise DataPlanError(
            error_code,
            f"{field} must be greater than zero",
            context={"field": field, "value": value},
        )
    return result


__all__ = [
    "DATASET_PLAN_KIND",
    "DATASET_PLAN_VERSION",
    "DataPlanError",
    "DatasetPlan",
    "RepoSamplingPolicy",
    "SamplingPlan",
    "SourceBinding",
    "SourceSamplingPolicy",
    "SplitPolicy",
    "VideoSize",
    "load_dataset_plan",
    "resolve_source_sizes",
]
