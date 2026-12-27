"""Architecture ownership manifests for self-describing training runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from humaniom.config.structured import get_path
from humaniom.models.registry import get_model_provider
from humaniom.tasks.registry import get_task_plugin


def write_model_training_assembly_artifact(
    output_dir: Path | str,
    *,
    family: str,
    payload: Mapping[str, Any],
) -> str:
    """Atomically record family finalization evidence under the run artifacts."""

    relative = f"artifacts/model/{family}/training_assembly.json"
    path = Path(output_dir) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return relative


def write_architecture_manifests(
    config: dict[str, Any],
    output_dir: Path,
) -> dict[str, str]:
    """Write model, task, and training ownership records."""

    family = str(get_path(config, "model.family"))
    variant = str(get_path(config, "model.variant"))
    task_name = str(get_path(config, "task.name"))
    descriptor = get_model_provider(family).descriptor(variant)
    task_plugin = get_task_plugin(task_name)
    model_manifest = {
        "version": 1,
        "schema": "humaniom.model_manifest.v1",
        "family": descriptor.family,
        "variant": descriptor.variant,
        "capabilities": [
            {
                "name": capability.name,
                "version": capability.version,
                "properties": dict(capability.properties),
            }
            for capability in descriptor.capabilities
        ],
        "hf_config": "config.json",
        "parameter_owner": "model_family",
        "source_checkpoint": {
            "path": get_path(config, "model.initialization.path"),
            "revision": get_path(config, "model.initialization.revision"),
        },
        "adapter": get_path(config, "model.adapter"),
    }
    task_manifest = {
        "version": 1,
        "schema": "humaniom.task_manifest.v1",
        "name": task_name,
        "execution_profile": get_path(
            config,
            "task.execution.profile",
        ),
        **task_plugin.architecture_manifest(config),
    }
    training_manifest = {
        "version": 1,
        "schema": "humaniom.training_manifest.v1",
        "entrypoint": "humaniom.training.entrypoint",
        "recipe_phase": get_path(config, "recipe.phase"),
        "recipe_name": get_path(config, "experiment.recipe_name"),
        "data_execution": {
            "kind": get_path(config, "data.execution.kind"),
            "manifest": "artifacts/data/data_manifest.json",
            "batch_schema": "artifacts/data/batch_schema.json",
        },
    }
    payloads = {
        "model_manifest.json": model_manifest,
        "task_manifest.json": task_manifest,
        "training_manifest.json": training_manifest,
    }
    for filename, payload in payloads.items():
        (output_dir / filename).write_text(
            json.dumps(payload, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
    return {
        "model_manifest": "model_manifest.json",
        "task_manifest": "task_manifest.json",
        "training_manifest": "training_manifest.json",
    }
