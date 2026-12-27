"""Atomic checkpoint publication and configuration-driven retention."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import tempfile


COMPLETION_FILE = "checkpoint_complete.json"
_MODEL_DIRECTORIES = {"reasoner_processor"}


def prune_checkpoints(root, latest, *, pattern=r"checkpoint-(\d+)",
                      limit=None, protected=(), preserve_every=None) -> None:
    """Apply configured retention only after a replacement checkpoint exists."""
    root, latest = Path(root).resolve(), Path(latest)
    if latest.is_symlink() or latest.parent.resolve() != root or not latest.is_dir():
        raise ValueError(f"Checkpoint publication escaped the output directory: {latest}")
    matcher = re.compile(pattern)
    current = matcher.fullmatch(latest.name)
    if current is None:
        raise ValueError(f"Invalid checkpoint name: {latest.name}")
    if limit is None or int(limit) <= 0:
        return
    if int(limit) != limit:
        raise ValueError("Checkpoint retention limit must be an integer")
    keep = {Path(path).resolve() for path in protected if path is not None}
    keep.add(latest.resolve())
    candidates = []
    for candidate in root.iterdir():
        match = matcher.fullmatch(candidate.name)
        if (match and candidate.is_dir()
                and not candidate.is_symlink() and int(match[1]) <= int(current[1])):
            candidates.append((int(match[1]), candidate))
    candidates.sort(key=lambda row: row[0], reverse=True)
    retained = {candidate.resolve() for _, candidate in candidates} & keep
    for step, candidate in candidates:
        if len(retained) >= int(limit):
            break
        retained.add(candidate.resolve())
    keep.update(retained)
    for step, candidate in candidates:
        if candidate.resolve() in keep or (preserve_every and step % int(preserve_every) == 0):
            continue
        shutil.rmtree(candidate)


def publish_checkpoint(staged, target, *, step: int, pattern=r"checkpoint-(\d+)",
                       prune=True, limit=None, protected=(), preserve_every=None) -> None:
    """Publish a completed directory before removing the previous checkpoint."""
    staged, target = Path(staged), Path(target)
    root = target.parent.resolve()
    if staged.is_symlink() or not staged.resolve().is_relative_to(root):
        raise ValueError(f"Unsafe checkpoint staging directory: {staged}")
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing to overwrite a published checkpoint: {target}")
    marker = staged / COMPLETION_FILE
    with marker.open("w", encoding="utf-8") as stream:
        json.dump({"global_step": int(step)}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    staged.rename(target)
    if prune:
        prune_checkpoints(root, target, pattern=pattern, limit=limit,
                          protected=protected, preserve_every=preserve_every)


def detach_checkpoint_metadata(root: Path) -> None:
    """Isolate writable run metadata from previously published checkpoint links."""
    for path in root.iterdir():
        if not path.is_symlink():
            continue
        if path.readlink() != Path(".checkpoint-latest") / path.name:
            continue
        if path.name in _MODEL_DIRECTORIES:
            # A later native save must not write into the published checkpoint.
            path.unlink()
            continue
        if path.suffix not in {".json", ".yaml", ".txt", ".py"}:
            continue
        if not path.exists():
            # Rotation may have pruned the previous target before a run was interrupted.
            path.unlink()
            continue
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copy2(path, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def link_final_artifacts(root, checkpoint) -> None:
    """Expose final checkpoint files, model code and tokenizer through one pointer."""
    root, checkpoint = Path(root).resolve(), Path(checkpoint).resolve()
    if checkpoint.parent != root or not (checkpoint / COMPLETION_FILE).is_file():
        raise ValueError("Final artifacts require a published local checkpoint")
    for source in checkpoint.iterdir():
        model_dir = source.name in _MODEL_DIRECTORIES and source.is_dir() and not source.is_symlink()
        if source.name.startswith(".") or not (source.is_file() or model_dir):
            continue
        target = root / source.name
        if target.is_dir() and not target.is_symlink():
            raise IsADirectoryError(target)
        temporary = root / ("." + source.name + ".link-pending")
        if temporary.is_symlink():
            temporary.unlink()
        elif temporary.exists():
            raise FileExistsError(temporary)
        temporary.symlink_to(Path(".checkpoint-latest") / source.name, target_is_directory=model_dir)
        temporary.replace(target)
    pointer = root / ".checkpoint-latest-pending"
    if pointer.is_symlink():
        pointer.unlink()
    elif pointer.exists():
        raise FileExistsError(pointer)
    pointer.symlink_to(checkpoint.name, target_is_directory=True)
    pointer.replace(root / ".checkpoint-latest")
