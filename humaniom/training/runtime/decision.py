"""Immutable checkpoint selection for rank-aware training startup."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from humaniom.config.structured import ConfigError, REPO_ROOT, get_path


_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
_CHECKPOINT_MODES = frozenset({"pretrain", "scratch"})


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON-compatible data for stable cross-rank hashing."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def canonical_digest(value: Any) -> str:
    return hashlib.blake2s(canonical_json_bytes(value)).hexdigest()


@dataclass(frozen=True)
class RuntimeDecision:
    """The single rank-0 checkpoint decision consumed by every worker."""

    checkpoint_mode: str
    selected_checkpoint_path: str | None
    pretrained_model_path: str | None
    selection_reason: str
    pretrain_candidates: tuple[str, ...]
    output_dir: str
    config_digest: str
    attempt_id: str
    generation: int

    def __post_init__(self) -> None:
        if self.checkpoint_mode not in _CHECKPOINT_MODES:
            raise ValueError(f"unsupported checkpoint_mode={self.checkpoint_mode!r}")
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        if self.checkpoint_mode == "pretrain" and not self.pretrained_model_path:
            raise ValueError("pretrain mode requires pretrained_model_path")
        if self.checkpoint_mode == "scratch" and self.pretrained_model_path is not None:
            raise ValueError("scratch mode cannot carry checkpoint paths")
        if self.selected_checkpoint_path != self.pretrained_model_path:
            raise ValueError(
                "selected_checkpoint_path must match the mode-specific checkpoint path"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "humaniom.runtime_decision.v1",
            "checkpoint_mode": self.checkpoint_mode,
            "selected_checkpoint_path": self.selected_checkpoint_path,
            "pretrained_model_path": self.pretrained_model_path,
            "selection_reason": self.selection_reason,
            "candidates": {
                "pretrain": list(self.pretrain_candidates),
            },
            "output_dir": self.output_dir,
            "config_digest": self.config_digest,
            "attempt_id": self.attempt_id,
            "generation": self.generation,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RuntimeDecision":
        schema = value.get("schema")
        if schema != "humaniom.runtime_decision.v1":
            raise ValueError(f"unsupported RuntimeDecision schema: {schema!r}")
        candidates = value.get("candidates") or {}
        return cls(
            checkpoint_mode=str(value["checkpoint_mode"]),
            selected_checkpoint_path=_optional_string(
                value.get("selected_checkpoint_path")
            ),
            pretrained_model_path=_optional_string(
                value.get("pretrained_model_path")
            ),
            selection_reason=str(value["selection_reason"]),
            pretrain_candidates=tuple(
                str(item) for item in (candidates.get("pretrain") or [])
            ),
            output_dir=str(value["output_dir"]),
            config_digest=str(value["config_digest"]),
            attempt_id=str(value["attempt_id"]),
            generation=int(value["generation"]),
        )

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_dict())


def select_runtime_decision(
    config: Mapping[str, Any],
    *,
    config_digest: str,
    attempt_id: str,
    generation: int,
) -> RuntimeDecision:
    """Select the initial model once for all workers."""

    output_dir = str(get_path(config, "experiment.output_dir"))
    root = Path(output_dir)
    if root.is_dir() and any(_CHECKPOINT_RE.fullmatch(path.name) for path in root.iterdir()):
        raise ConfigError("Output already contains checkpoints. Select a new experiment.output_dir.")

    pretrain_enabled = bool(get_path(config, "model.initialization.enabled", False))
    configured_pretrain = _optional_string(get_path(config, "model.initialization.path"))
    pretrain_selector = get_path(config, "model.initialization.ckpt", "auto")
    pretrain_candidates: tuple[str, ...] = ()

    if pretrain_enabled and configured_pretrain:
        pretrain, pretrain_candidates = _resolve_pretrain_checkpoint(
            configured_pretrain,
            selector=pretrain_selector,
        )
        mode = "pretrain"
        reason = (
            "model.initialization.enabled selected pretrained initialization "
            f"with model.initialization.ckpt={pretrain_selector}"
        )
    else:
        mode = "scratch"
        pretrain = None
        reason = "no pretrained model selected"

    return RuntimeDecision(
        checkpoint_mode=mode,
        selected_checkpoint_path=pretrain,
        pretrained_model_path=pretrain,
        selection_reason=reason,
        pretrain_candidates=pretrain_candidates,
        output_dir=output_dir,
        config_digest=config_digest,
        attempt_id=attempt_id,
        generation=int(generation),
    )


def _pretrain_checkpoint_candidates(value: str) -> list[str]:
    candidate = Path(value)
    real_candidate = candidate if candidate.is_absolute() else REPO_ROOT / candidate
    if not real_candidate.is_dir():
        return []
    checkpoints: list[tuple[int, Path]] = []
    for path in real_candidate.iterdir():
        match = _CHECKPOINT_RE.fullmatch(path.name)
        if path.is_dir() and match and (path / "config.json").is_file():
            checkpoints.append((int(match.group(1)), path))
    return [
        _preserve_input_root(path, input_path=candidate)
        for _, path in sorted(checkpoints)
    ]


def _resolve_pretrain_checkpoint(
    value: str,
    *,
    selector: str | int,
) -> tuple[str, tuple[str, ...]]:
    candidate = Path(value)
    real_candidate = candidate if candidate.is_absolute() else REPO_ROOT / candidate
    if (real_candidate / "config.json").is_file():
        match = _CHECKPOINT_RE.fullmatch(candidate.name)
        if selector == "auto" or (match and int(match.group(1)) == int(selector)):
            selected = str(candidate)
            return selected, (selected,)
        raise ConfigError(
            "model.initialization.path points to a checkpoint directory, but "
            f"model.initialization.ckpt={selector} requests a different step: {value}"
        )

    if not real_candidate.is_dir():
        raise ConfigError(
            f"model.initialization.path does not exist or is not a directory: {value}"
        )

    candidates = tuple(_pretrain_checkpoint_candidates(value))
    if selector == "auto":
        if not candidates:
            raise ConfigError(
                "model.initialization.ckpt=auto found no valid checkpoint-* directory "
                f"containing config.json under: {value}"
            )
        return candidates[-1], candidates

    requested = candidate / f"checkpoint-{int(selector)}"
    real_requested = real_candidate / f"checkpoint-{int(selector)}"
    if not real_requested.is_dir() or not (
        real_requested / "config.json"
    ).is_file():
        raise ConfigError(
            f"model.initialization.ckpt={selector} requires a valid checkpoint directory: {requested}"
        )
    return str(requested), candidates


def _preserve_input_root(path: Path, *, input_path: Path) -> str:
    if input_path.is_absolute():
        return str(path)
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
