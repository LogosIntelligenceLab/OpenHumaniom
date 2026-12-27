"""Filesystem primitives for checkpoint artifacts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from humaniom.config.structured import REPO_ROOT


def resolve_repo_path(path: str) -> Path:
    """Resolve a repo-relative path while preserving absolute paths."""

    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate

def display_path(path: Path | str, *, base: Path | None = None) -> str:
    """Return a stable display path relative to `base` or the repo root when possible."""

    candidate = Path(path)
    if base is not None:
        try:
            return candidate.relative_to(base).as_posix()
        except ValueError:
            pass
    try:
        return candidate.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(candidate)

def _read_artifact_status(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None

def _copy_artifact_file(
    source_root: Path,
    target_root: Path,
    relative_path: str,
    key: str,
    artifact_paths: dict[str, str],
    written: list[str],
    missing: list[str],
    warnings: list[str],
    *,
    target_relative_path: str | None = None,
) -> None:
    source = source_root / relative_path
    target_name = target_relative_path or relative_path
    target = target_root / target_name
    if not source.is_file():
        missing.append(relative_path)
        return
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        artifact_paths[key] = target_name
        written.append(target_name)
    except OSError as exc:
        missing.append(f"copy_failed:{relative_path}")
        warnings.append(f"could not copy {relative_path}: {exc}")

def _copy_artifact_dir(
    source_root: Path,
    target_root: Path,
    relative_path: str,
    key: str,
    artifact_paths: dict[str, str],
    written: list[str],
    missing: list[str],
    warnings: list[str],
) -> None:
    source = source_root / relative_path
    target = target_root / relative_path
    if not source.is_dir():
        missing.append(relative_path)
        return
    try:
        if source.resolve() != target.resolve():
            shutil.copytree(source, target, dirs_exist_ok=True)
        artifact_paths[key] = relative_path
        written.append(relative_path)
    except OSError as exc:
        missing.append(f"copy_failed:{relative_path}")
        warnings.append(f"could not copy {relative_path}: {exc}")
