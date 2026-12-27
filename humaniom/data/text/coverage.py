"""Static DatasetPlan text-prompt coverage and cache producer identities."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from humaniom.data.config.dataset_plan import DataPlanError, SourceBinding
from humaniom.data.config.runtime import VideoActionDataConfig
from humaniom.data.config.source import LeRobotSourceConfig, SourceManifest
from humaniom.data.sources.lerobot.loaders.registry import resolve_lerobot_plugin
from humaniom.data.text.episode import episode_task, normalize_task_values
from humaniom.data.text.embeddings import (
    build_text_embedding_store,
    detect_text_embedding_store_format,
    normalize_text_key,
)


_SCHEMA_VERSION = 1
_CANONICALIZATION_VERSION = 1
TEXT_COVERAGE_ALGORITHM_VERSION = "resolved_runtime_prompt_keys_v1"
TEXT_EMBEDDING_PRODUCER_ALGORITHM_VERSION = "text_embedding_store_producer_v2"
TEXT_CACHE_ONLY_PRODUCER_ALGORITHM_VERSION = (
    "text_embedding_store_cache_only_producer_v1"
)


def build_text_coverage_contract(
    data_config: VideoActionDataConfig,
    episode_pool_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve every possible static LeRobot prompt and validate cache lookup."""

    plan = data_config.dataset_plan
    if plan is None:
        raise ValueError("DATA_PLAN_TEXT_REQUIRES_DATASET_PLAN")
    if not bool(data_config.use_precomputed_text_embeddings):
        coverage_payload = {
            "schema_version": _SCHEMA_VERSION,
            "canonicalization_version": _CANONICALIZATION_VERSION,
            "algorithm_version": TEXT_COVERAGE_ALGORITHM_VERSION,
            "status": "disabled",
            "normalized_prompt_keys": [],
        }
        return {
            "coverage": {
                "status": "disabled",
                "digest": _canonical_payload_digest(coverage_payload),
                "canonical_payload": coverage_payload,
                "prompt_count": 0,
                "normalized_prompt_count": 0,
                "prompts": [],
                "sources": [],
                "validation": {
                    "status": "disabled",
                    "reason": "use_precomputed_text_embeddings=false",
                    "missing_prompts": [],
                },
            },
            "producer": _disabled_producer(),
        }

    startup_coverage_mode = str(
        data_config.text_prompt_startup_coverage_mode or "strict"
    ).strip().lower()
    if startup_coverage_mode not in {"strict", "cache_only"}:
        raise DataPlanError(
            "DATA_PLAN_TEXT_STARTUP_COVERAGE_MODE_INVALID",
            "text prompt startup coverage mode must be 'strict' or 'cache_only'",
            context={"mode": startup_coverage_mode},
        )
    if startup_coverage_mode == "cache_only":
        return _build_cache_only_contract(data_config)

    pool_by_source = {
        str(item.get("source_id")): dict(item)
        for item in episode_pool_summary.get("sources", []) or []
        if isinstance(item, Mapping) and item.get("source_id") is not None
    }
    source_summaries: list[dict[str, Any]] = []
    prompts: set[str] = set()
    for binding in plan.enabled_sources:
        pool = pool_by_source.get(str(binding.id))
        if pool is None:
            raise DataPlanError(
                "DATA_PLAN_TEXT_SOURCE_POOL_MISSING",
                f"text coverage has no resolved episode pool for source {binding.id!r}",
                context={"source_id": binding.id},
            )
        summary = _collect_binding_prompts(
            binding,
            pool,
            disable_language=bool(data_config.disable_lang),
            fallback_prompt=str(data_config.fallback_text_prompt or "").strip(),
        )
        source_summaries.append(summary)
        prompts.update(str(value) for value in summary["prompts"])

    prompt_records = _prompt_records(prompts, source_summaries)
    coverage_payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": TEXT_COVERAGE_ALGORITHM_VERSION,
        "normalized_prompt_keys": sorted(
            {record["normalized_key"] for record in prompt_records}
        ),
    }
    coverage = {
        "status": "resolved",
        "digest": _canonical_payload_digest(coverage_payload),
        "canonical_payload": coverage_payload,
        "prompt_count": len(prompt_records),
        "normalized_prompt_count": len(coverage_payload["normalized_prompt_keys"]),
        "prompts": prompt_records,
        "sources": source_summaries,
    }

    cache_paths = [
        str(path).strip()
        for path in data_config.text_embedding_cache_paths
        if str(path).strip()
    ]
    if not cache_paths:
        cache_path = str(data_config.text_embedding_cache_path or "").strip()
        if cache_path:
            cache_paths = [cache_path]
    if not cache_paths:
        if bool(data_config.require_text_embeddings):
            raise DataPlanError(
                "DATA_PLAN_TEXT_CACHE_REQUIRED",
                "precomputed text embeddings are required but no cache path is configured",
            )
        coverage["validation"] = {
            "status": "unconfigured_optional",
            "missing_prompts": sorted(prompts),
        }
        return {"coverage": coverage, "producer": _disabled_producer()}

    try:
        producer = _build_composite_text_embedding_producer_identity(
            cache_paths,
            cache_format=data_config.text_embedding_cache_format,
        )
        store = build_text_embedding_store(
            cache_paths,
            cache_format=data_config.text_embedding_cache_format,
            indexed_lru_size=int(data_config.text_embedding_indexed_lru_size),
        )
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
        raise DataPlanError(
            "DATA_PLAN_TEXT_CACHE_INVALID",
            "could not load the configured text embedding cache",
            context={"format": str(data_config.text_embedding_cache_format)},
        ) from exc

    missing_prompts = [
        prompt
        for prompt in sorted(prompts, key=lambda value: (normalize_text_key(value), value))
        if store is None or store.lookup_candidates([prompt]) is None
    ]
    validation_status = "complete" if not missing_prompts else "incomplete_optional"
    coverage["validation"] = {
        "status": validation_status,
        "cache_format": producer["store_format"],
        "cache_entry_count": 0 if store is None else int(len(store)),
        "missing_prompts": missing_prompts,
    }
    if missing_prompts and bool(data_config.require_text_embeddings):
        raise DataPlanError(
            "DATA_PLAN_TEXT_CACHE_MISSING_PROMPT",
            "the text embedding cache does not cover every resolved runtime prompt",
            context={
                "missing_count": len(missing_prompts),
                "missing_prompts": missing_prompts[:32],
                "coverage_digest": coverage["digest"],
            },
            hint="Rebuild the cache from the resolved DatasetPlan prompt inventory.",
        )
    return {"coverage": coverage, "producer": producer}


def _build_cache_only_contract(
    data_config: VideoActionDataConfig,
) -> dict[str, Any]:
    """Validate cache artifacts without enumerating runtime-composed prompts.

    Runtime sample lookup and ``require_text_embeddings`` enforcement remain
    unchanged. This mode skips the eager DatasetPlan prompt inventory.
    """

    cache_paths = [
        str(path).strip()
        for path in data_config.text_embedding_cache_paths
        if str(path).strip()
    ]
    if not cache_paths:
        cache_path = str(data_config.text_embedding_cache_path or "").strip()
        if cache_path:
            cache_paths = [cache_path]
    if not cache_paths:
        if bool(data_config.require_text_embeddings):
            raise DataPlanError(
                "DATA_PLAN_TEXT_CACHE_REQUIRED",
                "precomputed text embeddings are required but no cache path is configured",
            )
        producer = _disabled_producer()
        validation = {
            "status": "unconfigured_optional",
            "runtime_lookup_required": False,
            "missing_prompts": [],
        }
    else:
        try:
            producers = [
                _build_cache_only_producer_identity(
                    path,
                    cache_format=data_config.text_embedding_cache_format,
                )
                for path in cache_paths
            ]
        except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
            raise DataPlanError(
                "DATA_PLAN_TEXT_CACHE_INVALID",
                "could not validate the configured text embedding cache artifacts",
                context={"format": str(data_config.text_embedding_cache_format)},
            ) from exc
        producer = (
            producers[0]
            if len(producers) == 1
            else _composite_cache_only_producer(producers)
        )
        validation = {
            "status": "runtime_lookup",
            "cache_format": producer["store_format"],
            "runtime_lookup_required": bool(data_config.require_text_embeddings),
            "missing_prompts": [],
        }

    coverage_payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": TEXT_COVERAGE_ALGORITHM_VERSION,
        "startup_coverage_mode": "cache_only",
        "normalized_prompt_keys": [],
    }
    return {
        "coverage": {
            "status": "cache_only",
            "digest": _canonical_payload_digest(coverage_payload),
            "canonical_payload": coverage_payload,
            "prompt_count": 0,
            "normalized_prompt_count": 0,
            "prompts": [],
            "sources": [],
            "validation": validation,
        },
        "producer": producer,
    }


def _build_cache_only_producer_identity(
    cache_path: str | os.PathLike[str],
    *,
    cache_format: str,
) -> dict[str, Any]:
    """Build a bounded-cost, path-independent cache identity."""

    resolved_format = detect_text_embedding_store_format(
        str(cache_path),
        cache_format=cache_format,
    )
    path = Path(cache_path).expanduser().resolve()
    if resolved_format == "indexed":
        if not path.is_dir():
            raise FileNotFoundError(path)
        meta_path = path / "meta.json"
        index_path = path / "index.jsonl"
        data_path = path / "data.bin"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("version", 0) or 0) != 1:
            raise ValueError(
                f"unsupported indexed text embedding store version: {path}"
            )
        files = {
            "meta.json": _file_content_record(meta_path),
            "index.jsonl": _sampled_file_content_record(index_path),
            "data.bin": _sampled_file_content_record(data_path),
        }
        content = {
            "kind": "directory",
            "files": files,
            "digest": _canonical_payload_digest(files),
        }
    else:
        raise ValueError(
            f"unsupported text embedding store format: {resolved_format!r}"
        )

    payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": TEXT_CACHE_ONLY_PRODUCER_ALGORITHM_VERSION,
        "store_format": resolved_format,
        "artifact_content_digest": content["digest"],
    }
    return {
        "status": "cache_only",
        "store_format": resolved_format,
        "digest": _canonical_payload_digest(payload),
        "canonical_payload": payload,
        "artifact_content": content,
    }


def _composite_cache_only_producer(
    producers: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    payloads = [dict(producer["canonical_payload"]) for producer in producers]
    content_records = [
        dict(producer["artifact_content"]) for producer in producers
    ]
    content = {
        "kind": "composite",
        "stores": content_records,
        "digest": _canonical_payload_digest(content_records),
    }
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": (
            f"{TEXT_CACHE_ONLY_PRODUCER_ALGORITHM_VERSION}_composite_v1"
        ),
        "store_format": "composite",
        "stores": payloads,
        "artifact_content_digest": content["digest"],
    }
    return {
        "status": "cache_only",
        "store_format": "composite",
        "digest": _canonical_payload_digest(payload),
        "canonical_payload": payload,
        "artifact_content": content,
    }


def _build_composite_text_embedding_producer_identity(
    cache_paths: Sequence[str],
    *,
    cache_format: str,
) -> dict[str, Any]:
    stores = [
        build_text_embedding_producer_identity(
            path,
            cache_format=cache_format,
        )
        for path in cache_paths
    ]
    if len(stores) == 1:
        return stores[0]

    store_payloads = [store["canonical_payload"] for store in stores]
    content_records = [store["artifact_content"] for store in stores]
    metadata_status = (
        "declared"
        if all(store["status"] == "declared" for store in stores)
        else "unspecified"
    )
    content = {
        "kind": "composite",
        "stores": content_records,
        "digest": _canonical_payload_digest(content_records),
    }
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": (
            f"{TEXT_EMBEDDING_PRODUCER_ALGORITHM_VERSION}_composite_v1"
        ),
        "store_format": "composite",
        "producer_metadata_status": metadata_status,
        "stores": store_payloads,
        "artifact_content_digest": content["digest"],
    }
    return {
        "status": metadata_status,
        "store_format": "composite",
        "digest": _canonical_payload_digest(payload),
        "canonical_payload": payload,
        "artifact_content": content,
    }


def build_text_embedding_producer_identity(
    cache_path: str | os.PathLike[str],
    *,
    cache_format: str = "auto",
) -> dict[str, Any]:
    """Return a path-independent cache content and producer identity."""

    resolved_format = detect_text_embedding_store_format(
        str(cache_path),
        cache_format=cache_format,
    )
    path = Path(cache_path).expanduser().resolve()
    if resolved_format == "indexed":
        if not path.is_dir():
            raise FileNotFoundError(path)
        files = {
            "meta.json": _file_content_record(path / "meta.json"),
            "index.jsonl": _file_content_record(path / "index.jsonl"),
            # Multi-terabyte indexed stores cannot rehash their full payload
            # on every training startup. The index remains fully hashed while
            # the payload uses a deterministic, path-independent sample.
            "data.bin": _sampled_file_content_record(path / "data.bin"),
        }
        content = {
            "kind": "directory",
            "files": files,
            "digest": _canonical_payload_digest(files),
        }
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        raw_producer = (
            meta.get("producer_identity")
            if isinstance(meta, Mapping)
            else None
        )
        producer_metadata = (
            dict(raw_producer) if isinstance(raw_producer, Mapping) else None
        )
    else:
        raise ValueError(f"unsupported text embedding store format: {resolved_format!r}")

    metadata_status = "declared" if producer_metadata is not None else "unspecified"
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": TEXT_EMBEDDING_PRODUCER_ALGORITHM_VERSION,
        "store_format": resolved_format,
        "producer_metadata_status": metadata_status,
        "producer_metadata": producer_metadata,
        "artifact_content_digest": content["digest"],
    }
    return {
        "status": metadata_status,
        "store_format": resolved_format,
        "digest": _canonical_payload_digest(payload),
        "canonical_payload": payload,
        "artifact_content": content,
    }


def _collect_binding_prompts(
    binding: SourceBinding,
    pool: Mapping[str, Any],
    *,
    disable_language: bool,
    fallback_prompt: str,
) -> dict[str, Any]:
    manifest = _load_static_prompt_manifest(binding)
    if any(
        isinstance(rule, Mapping) and bool(rule.get("select_tasks"))
        for rule in manifest.selection.lerobot_policies
    ):
        raise DataPlanError(
            "DATA_PLAN_TEXT_PROMPT_DISCOVERY_UNSUPPORTED",
            f"source {binding.id!r} uses a source-selecting LeRobot policy",
            context={"source_id": binding.id},
        )
    configs = [copy.deepcopy(config) for config in manifest.lerobot_datasets]
    config_ordinals_by_repo: dict[str, list[int]] = {}
    for config_ordinal, config in enumerate(configs):
        config_ordinals_by_repo.setdefault(str(config.repo_id), []).append(
            int(config_ordinal)
        )

    repo_root = _binding_repo_root(binding)
    repositories: list[dict[str, Any]] = []
    binding_prompts: set[str] = set()
    for raw_repo in pool.get("repositories", []) or []:
        if not isinstance(raw_repo, Mapping):
            continue
        repo_id = str(raw_repo.get("repo_id", ""))
        raw_ordinal = raw_repo.get("repo_ordinal")
        if raw_ordinal is not None:
            try:
                repo_ordinal = int(raw_ordinal)
                config = configs[repo_ordinal]
            except (TypeError, ValueError, IndexError) as exc:
                raise DataPlanError(
                    "DATA_PLAN_TEXT_REPO_ORDINAL_INVALID",
                    f"resolved pool repo ordinal is invalid for source {binding.id!r}",
                    context={"source_id": binding.id, "repo_ordinal": raw_ordinal},
                ) from exc
            if str(config.repo_id) != repo_id:
                raise DataPlanError(
                    "DATA_PLAN_TEXT_REPO_ORDINAL_INVALID",
                    f"resolved pool repo ordinal does not match repo {repo_id!r}",
                    context={
                        "source_id": binding.id,
                        "repo_id": repo_id,
                        "repo_ordinal": repo_ordinal,
                    },
                )
        else:
            matching_ordinals = config_ordinals_by_repo.get(repo_id, [])
            if len(matching_ordinals) > 1:
                raise DataPlanError(
                    "DATA_PLAN_TEXT_REPO_AMBIGUOUS",
                    f"source {binding.id!r} defines repo {repo_id!r} more than once",
                    context={"source_id": binding.id, "repo_id": repo_id},
                )
            repo_ordinal = matching_ordinals[0] if matching_ordinals else -1
            config = configs[repo_ordinal] if repo_ordinal >= 0 else None
        if config is None:
            raise DataPlanError(
                "DATA_PLAN_TEXT_REPO_MISSING",
                f"resolved pool repo {repo_id!r} is absent from source {binding.id!r}",
                context={"source_id": binding.id, "repo_id": repo_id},
            )
        train_ids = sorted(
            {int(value) for value in raw_repo.get("train_episode_ids", []) or []}
        )
        eval_ids = sorted(
            {int(value) for value in raw_repo.get("eval_episode_ids", []) or []}
        )
        plugin_prompt_resolver = resolve_lerobot_plugin(config).resolve_static_prompts
        if plugin_prompt_resolver is not None and not disable_language:
            train_prompts = plugin_prompt_resolver(
                config, repo_root, set(train_ids), "train"
            )
            eval_prompts = plugin_prompt_resolver(
                config, repo_root, set(eval_ids), "eval"
            )
        else:
            train_prompts = None
            eval_prompts = None
        if train_prompts is not None and eval_prompts is not None:
            train_mode = f"plugin:{resolve_lerobot_plugin(config).name}"
            eval_mode = train_mode
        else:
            dataset_dir = _resolve_dataset_dir(config, repo_root=repo_root)
            train_prompts, train_mode = _collect_repo_split_prompts(
                config,
                dataset_dir=dataset_dir,
                episode_ids=train_ids,
                split="train",
                disable_language=disable_language,
                fallback_prompt=fallback_prompt,
            )
            eval_prompts, eval_mode = _collect_repo_split_prompts(
                config,
                dataset_dir=dataset_dir,
                episode_ids=eval_ids,
                split="eval",
                disable_language=disable_language,
                fallback_prompt=fallback_prompt,
            )
        binding_prompts.update(train_prompts)
        binding_prompts.update(eval_prompts)
        repositories.append(
            {
                "repo_id": repo_id,
                "repo_ordinal": repo_ordinal,
                "train_episode_count": len(train_ids),
                "eval_episode_count": len(eval_ids),
                "train_discovery_mode": train_mode,
                "eval_discovery_mode": eval_mode,
                "train_prompts": sorted(train_prompts),
                "eval_prompts": sorted(eval_prompts),
            }
        )
    return {
        "source_id": str(binding.id),
        "prompt_count": len(binding_prompts),
        "prompts": sorted(binding_prompts),
        "repositories": sorted(
            repositories,
            key=lambda item: (item["repo_ordinal"], item["repo_id"]),
        ),
    }


def _load_static_prompt_manifest(binding: SourceBinding) -> SourceManifest:
    """Load the deterministic manifest view used by the runtime dataset."""

    # Keep backend initialization out of this low-level module's import path.
    from humaniom.data.backends.wan_base import WanDatasetBase

    args = VideoActionDataConfig(
        data_path=str(binding.manifest_path),
        data_paths=[str(binding.manifest_path)],
    )
    manifest = WanDatasetBase._load_data_configs(args)
    WanDatasetBase._apply_lerobot_overrides(manifest)
    if not any(
        isinstance(rule, Mapping) and bool(rule.get("select_tasks"))
        for rule in manifest.selection.lerobot_policies
    ):
        WanDatasetBase._apply_lerobot_policies(manifest, split=None)
    return manifest


def _collect_repo_split_prompts(
    config: LeRobotSourceConfig,
    *,
    dataset_dir: Path,
    episode_ids: Sequence[int],
    split: str,
    disable_language: bool,
    fallback_prompt: str,
) -> tuple[set[str], str]:
    if not episode_ids:
        return set(), "empty_split"
    if disable_language:
        if not fallback_prompt:
            raise DataPlanError(
                "DATA_PLAN_TEXT_PROMPT_EMPTY",
                "language is disabled but required text lookup has no fallback prompt",
                context={"repo_id": config.repo_id, "split": split},
            )
        return {fallback_prompt}, "fallback_prompt"

    episode_rows = _load_episode_rows(dataset_dir)
    missing_episode_ids = sorted(set(int(value) for value in episode_ids) - set(episode_rows))
    if missing_episode_ids:
        raise DataPlanError(
            "DATA_PLAN_TEXT_EPISODE_METADATA_MISSING",
            f"episode metadata is incomplete for repo {config.repo_id!r}",
            context={
                "repo_id": config.repo_id,
                "split": split,
                "episode_ids": missing_episode_ids[:32],
            },
        )
    task_index = _load_task_index(dataset_dir)
    multi_text = (
        _load_episode_multi_text(dataset_dir)
        if bool(config.multi_text_training)
        else {}
    )
    override = str(config.task_override or "").strip()
    prompts: set[str] = set()
    for episode_id in episode_ids:
        row = episode_rows[int(episode_id)]
        if override:
            global_tasks = [override]
        else:
            multi_tasks = multi_text.get(int(episode_id), [])
            if multi_tasks:
                global_tasks = multi_tasks if split == "train" else multi_tasks[:1]
            else:
                task = episode_task(row, task_index)
                global_tasks = [task] if task else []
        if not global_tasks:
            global_tasks = [fallback_prompt] if fallback_prompt else []
        if not global_tasks:
            raise DataPlanError(
                "DATA_PLAN_TEXT_PROMPT_EMPTY",
                f"repo {config.repo_id!r} episode {episode_id} resolves to an empty prompt",
                context={
                    "repo_id": config.repo_id,
                    "episode_id": int(episode_id),
                    "split": split,
                },
            )
        for global_task in global_tasks:
            prompt = global_task.strip()
            prompt = prompt or fallback_prompt
            if not prompt:
                raise DataPlanError(
                    "DATA_PLAN_TEXT_PROMPT_EMPTY",
                    f"repo {config.repo_id!r} episode {episode_id} resolves to an empty prompt",
                    context={"repo_id": config.repo_id, "episode_id": int(episode_id)},
                )
            prompts.add(prompt)
    if override:
        discovery_mode = "task_override"
    elif bool(config.multi_text_training) and multi_text:
        discovery_mode = "multi_text"
    else:
        discovery_mode = "episode_tasks"
    return prompts, discovery_mode


def _prompt_records(
    prompts: set[str],
    source_summaries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    source_ids_by_prompt: dict[str, set[str]] = {}
    for summary in source_summaries:
        source_id = str(summary.get("source_id", ""))
        for prompt in summary.get("prompts", []) or []:
            source_ids_by_prompt.setdefault(str(prompt), set()).add(source_id)
    return [
        {
            "prompt": prompt,
            "normalized_key": normalize_text_key(prompt),
            "source_ids": sorted(source_ids_by_prompt.get(prompt, set())),
        }
        for prompt in sorted(prompts, key=lambda value: (normalize_text_key(value), value))
    ]


def _binding_repo_root(binding: SourceBinding) -> Path:
    relative_manifest = binding.manifest_repo_path
    manifest_path = Path(binding.manifest_path).expanduser().resolve()
    if relative_manifest:
        candidate = manifest_path
        for _ in Path(relative_manifest).parts:
            candidate = candidate.parent
        if (candidate / relative_manifest).resolve() == manifest_path:
            return candidate
    return Path.cwd().resolve()


def _resolve_dataset_dir(config: LeRobotSourceConfig, *, repo_root: Path) -> Path:
    if not config.root:
        raise DataPlanError(
            "DATA_PLAN_TEXT_DATASET_ROOT_REQUIRED",
            f"repo {config.repo_id!r} has no local root for prompt metadata",
            context={"repo_id": config.repo_id},
        )
    root = Path(os.path.expanduser(str(config.root)))
    if not root.is_absolute():
        root = repo_root / root
    root = root.resolve()
    dataset_dir = root / str(config.repo_id)
    if not (dataset_dir / "meta").is_dir() and (root / "meta").is_dir():
        dataset_dir = root
    if not (dataset_dir / "meta").is_dir():
        raise DataPlanError(
            "DATA_PLAN_TEXT_METADATA_MISSING",
            f"text metadata directory is missing for repo {config.repo_id!r}",
            context={"repo_id": config.repo_id},
        )
    return dataset_dir.resolve()


def _load_episode_rows(dataset_dir: Path) -> dict[int, dict[str, Any]]:
    path = dataset_dir / "meta" / "episodes.jsonl"
    rows = _read_jsonl(path)
    result: dict[int, dict[str, Any]] = {}
    for row in rows:
        try:
            episode_id = int(row["episode_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DataPlanError(
                "DATA_PLAN_TEXT_METADATA_INVALID",
                "episodes.jsonl contains a row without an integer episode_index",
            ) from exc
        result[episode_id] = row
    return result


def _load_task_index(dataset_dir: Path) -> dict[int, str]:
    path = dataset_dir / "meta" / "tasks.jsonl"
    if not path.is_file():
        return {}
    result: dict[int, str] = {}
    for row in _read_jsonl(path):
        text = str(row.get("task", "") or "").strip()
        if not text:
            values = normalize_task_values(row.get("tasks"), {})
            text = values[0] if values else ""
        try:
            task_index = int(row.get("task_index", len(result)))
        except (TypeError, ValueError):
            continue
        if text:
            result[task_index] = text
    return result


def _load_episode_multi_text(dataset_dir: Path) -> dict[int, list[str]]:
    path = dataset_dir / "meta" / "episodes_multi_text.jsonl"
    if not path.is_file():
        return {}
    result: dict[int, list[str]] = {}
    for row in _read_jsonl(path):
        try:
            episode_id = int(row.get("episode_index"))
        except (TypeError, ValueError):
            continue
        texts = normalize_task_values(row.get("tasks"), {})
        if texts:
            result[episode_id] = texts
    return result


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise DataPlanError(
            "DATA_PLAN_TEXT_METADATA_MISSING",
            f"required text metadata file is missing: {path.name}",
        )
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as file_obj:
            for line_number, line in enumerate(file_obj, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"line {line_number} is not a mapping")
                rows.append(row)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise DataPlanError(
            "DATA_PLAN_TEXT_METADATA_INVALID",
            f"could not parse text metadata file {path.name!r}",
        ) from exc
    return rows


def _file_content_record(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.blake2s()
    with path.open("rb") as file_obj:
        while True:
            chunk = file_obj.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return {
        "kind": "file",
        "bytes": int(path.stat().st_size),
        "digest": "blake2s:" + digest.hexdigest(),
    }


def _sampled_file_content_record(
    path: Path,
    *,
    full_hash_limit: int = 64 * 1024 * 1024,
    sample_count: int = 64,
    sample_size: int = 1024 * 1024,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    size = int(path.stat().st_size)
    if size <= int(full_hash_limit):
        return _file_content_record(path)

    chunk_size = min(int(sample_size), size)
    max_offset = size - chunk_size
    offsets = [
        (max_offset * index) // max(1, int(sample_count) - 1)
        for index in range(int(sample_count))
    ]
    digest = hashlib.blake2s()
    with path.open("rb") as file_obj:
        for offset in offsets:
            file_obj.seek(offset)
            payload = file_obj.read(chunk_size)
            if len(payload) != chunk_size:
                raise OSError(
                    f"could not read sampled text embedding payload at offset {offset}"
                )
            digest.update(int(offset).to_bytes(8, byteorder="little", signed=False))
            digest.update(payload)
    value = digest.hexdigest()
    return {
        "kind": "sampled_file",
        "bytes": size,
        "sample_algorithm": "evenly_spaced_64x1mib_v1",
        "digest": "sampled-blake2s:" + value,
    }


def _disabled_producer() -> dict[str, Any]:
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "canonicalization_version": _CANONICALIZATION_VERSION,
        "algorithm_version": TEXT_EMBEDDING_PRODUCER_ALGORITHM_VERSION,
        "status": "disabled",
    }
    return {
        "status": "disabled",
        "store_format": "none",
        "digest": _canonical_payload_digest(payload),
        "canonical_payload": payload,
        "artifact_content": None,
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


__all__ = [
    "TEXT_COVERAGE_ALGORITHM_VERSION",
    "TEXT_EMBEDDING_PRODUCER_ALGORITHM_VERSION",
    "build_text_coverage_contract",
    "build_text_embedding_producer_identity",
]
