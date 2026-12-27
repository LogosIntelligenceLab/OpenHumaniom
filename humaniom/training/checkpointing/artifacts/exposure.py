"""Write DatasetPlan runtime source-exposure evidence."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from humaniom.checkpointing.artifacts import _read_artifact_status


SOURCE_EXPOSURE_RELATIVE_PATH = "artifacts/data/source_exposure.json"


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=False, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def write_source_exposure_artifact(
    output_dir: Path | str,
    payload: Mapping[str, Any],
) -> str:
    """Write exposure evidence and register it in artifact status when present."""

    output_path = Path(output_dir)
    relative_path = SOURCE_EXPOSURE_RELATIVE_PATH
    _write_json_atomic(output_path / relative_path, payload)

    status_path = output_path / "artifact_status.json"
    status = _read_artifact_status(status_path)
    if status is None:
        return relative_path

    artifacts = dict(status.get("artifacts", {}) or {})
    artifacts["source_exposure"] = relative_path
    status["artifacts"] = artifacts
    status["written"] = sorted(set(status.get("written", ()) or ()).union({relative_path}))
    notes = list(status.get("notes", ()) or ())
    note = "DatasetPlan runtime source exposure records successful backward and optimizer-step participation."
    if note not in notes:
        notes.append(note)
    status["notes"] = notes
    _write_json_atomic(status_path, status)
    return relative_path


__all__ = ["SOURCE_EXPOSURE_RELATIVE_PATH", "write_source_exposure_artifact"]
