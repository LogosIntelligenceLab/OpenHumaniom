"""Dataset Vocab helpers for Wan video-action training launch."""

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from humaniom.data.config.source import SourceManifest


def _iter_dataset_leaves(dataset):
    if dataset is None:
        return
    try:
        if len(dataset) == 0:
            return
    except Exception:
        pass
    source_infos = getattr(dataset, "source_stats", None)
    if source_infos is None:
        source_infos = getattr(dataset, "sources", None)
    if source_infos:
        for source in source_infos:
            yield from _iter_dataset_leaves(getattr(source, "dataset", source))
        return
    if hasattr(dataset, "dataset") and (hasattr(dataset, "indices") or hasattr(dataset, "stride")):
        yield from _iter_dataset_leaves(dataset.dataset)
        return
    if hasattr(dataset, "datasets"):
        for child in getattr(dataset, "datasets", []) or []:
            yield from _iter_dataset_leaves(child)
        return
    loaded_configs = getattr(dataset, "_loaded_data_configs", None)
    if loaded_configs:
        for config in loaded_configs:
            yield config
        return
    if hasattr(dataset, "_datasets"):
        for child in getattr(dataset, "_datasets", []) or []:
            yield from _iter_dataset_leaves(child)
        return
    if hasattr(dataset, "lerobot_dataset"):
        yield from _iter_dataset_leaves(dataset.lerobot_dataset)
        return
    yield dataset


def _dataset_mlp_name_from_leaf(leaf) -> str | None:
    config = getattr(leaf, "config", None)
    value = getattr(config, "dataset_mlp_name", None)
    if value is None:
        value = getattr(leaf, "dataset_mlp_name", None)
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _describe_dataset_leaf(leaf) -> str:
    config = getattr(leaf, "config", None)
    fields = {
        "type": type(leaf).__name__,
        "repo_id": getattr(leaf, "repo_id", None),
        "root": getattr(leaf, "root", None),
        "source_yaml": getattr(leaf, "_source_yaml", None),
        "config_repo_id": getattr(config, "repo_id", None),
        "config_name": getattr(config, "name", None),
        "config_tag": getattr(config, "tag", None),
    }
    parts = [f"{key}={value}" for key, value in fields.items() if value not in (None, "")]
    return ", ".join(parts) if parts else repr(leaf)


@lru_cache(maxsize=1024)
def _source_yaml_has_action(source_yaml: str) -> bool | None:
    path = str(source_yaml or "").strip()
    if not path or not path.endswith(".yaml"):
        return None
    try:
        cfg = SourceManifest.from_yaml(path)
    except Exception:
        return None
    return bool(getattr(cfg, "has_action", True))


def _leaf_has_action(leaf) -> bool:
    config = getattr(leaf, "config", None)
    video_only = getattr(leaf, "video_only", None)
    if video_only is not None:
        return not bool(video_only)
    modality = str(getattr(leaf, "modality", "") or "").strip().lower()
    if modality:
        return modality != "video_only"
    action_source = getattr(config, "action_source", None)
    if action_source is not None:
        return bool(str(action_source).strip())

    leaf_type = type(leaf).__name__
    if leaf_type == "NativeWanVideoActionDataset":
        return True
    if leaf_type == "NativeWanVideoDataset":
        return False

    config_has_action = getattr(config, "has_action", None)
    if config_has_action is not None:
        return bool(config_has_action)

    source_yaml = getattr(leaf, "_source_yaml", None) or getattr(config, "_source_yaml", None)
    yaml_has_action = _source_yaml_has_action(str(source_yaml)) if source_yaml else None
    if yaml_has_action is not None:
        return bool(yaml_has_action)
    return True


def _collect_dataset_mlp_vocab(
    data_module: Mapping[str, Any],
    training_args,
    checkpoint_vocab: list[str] | None = None,
) -> list[str]:
    if not bool(getattr(training_args, "dataset_specific_mlp_enabled", False)):
        return []
    names: set[str] = set()
    missing: list[str] = []
    for key in ("train_dataset", "eval_dataset"):
        for leaf in _iter_dataset_leaves(data_module.get(key)):
            if not _leaf_has_action(leaf):
                continue
            name = _dataset_mlp_name_from_leaf(leaf)
            if name is None:
                missing.append(f"{key}: {_describe_dataset_leaf(leaf)}")
                continue
            names.add(name)
    if missing:
        preview = "; ".join(missing[:8])
        suffix = "" if len(missing) <= 8 else f"; ... +{len(missing) - 8} more"
        raise ValueError(
            "dataset_specific_mlp_enabled=True requires every dataset leaf to define dataset_mlp_name; "
            f"missing leaves={len(missing)} [{preview}{suffix}]"
        )
    current_vocab = sorted(names)
    if not current_vocab:
        raise ValueError("dataset_specific_mlp_enabled=True but no dataset_mlp_name was found in train/eval datasets.")
    if not checkpoint_vocab:
        return current_vocab
    checkpoint_vocab = [str(name) for name in checkpoint_vocab]
    extra = [name for name in current_vocab if name not in checkpoint_vocab]
    if extra:
        raise ValueError(f"Dataset identities missing from the fixed checkpoint dataset_mlp_vocab: {extra}")
    return checkpoint_vocab


def _validate_dataset_mlp_checkpoint_mode(
    training_args,
    checkpoint_vocab: list[str] | None,
    *,
    checkpoint_selected: bool | None = None,
    checkpoint_dataset_specific_mlp_enabled: bool | str | None = None,
) -> None:
    enabled = bool(getattr(training_args, "dataset_specific_mlp_enabled", False))
    checkpoint_vocab = [str(name) for name in (checkpoint_vocab or [])]
    if checkpoint_selected is None:
        checkpoint_selected = bool(checkpoint_vocab)
    else:
        checkpoint_selected = bool(checkpoint_selected)
    if checkpoint_dataset_specific_mlp_enabled is None:
        checkpoint_enabled = bool(checkpoint_vocab)
    elif isinstance(checkpoint_dataset_specific_mlp_enabled, str):
        checkpoint_enabled = (
            checkpoint_dataset_specific_mlp_enabled.strip().lower()
            in {"1", "true", "yes", "y", "on"}
        )
    else:
        checkpoint_enabled = bool(checkpoint_dataset_specific_mlp_enabled)
    if not checkpoint_selected:
        return

    if checkpoint_enabled and not checkpoint_vocab:
        raise ValueError(
            "Checkpoint config has dataset_specific_mlp_enabled=True but an empty "
            "dataset_mlp_vocab."
        )
    if len(set(checkpoint_vocab)) != len(checkpoint_vocab):
        raise ValueError("Checkpoint dataset_mlp_vocab contains duplicate rows")
    if not checkpoint_enabled and checkpoint_vocab:
        raise ValueError(
            "Checkpoint config has dataset_specific_mlp_enabled=False but a non-empty "
            "dataset_mlp_vocab."
        )

    if enabled != checkpoint_enabled and not getattr(training_args, "reset_action_state_projections", False):
        raise ValueError("Changing dataset-specific MLP structure requires explicit projection reset")
