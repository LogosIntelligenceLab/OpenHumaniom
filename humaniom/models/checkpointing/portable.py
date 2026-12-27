"""Build the self-contained Transformers layer of a new checkpoint."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from humaniom.contracts.artifacts import MODEL_CODE_MANIFEST, MODEL_CODE_SCHEMA, MODEL_CODE_STATUS, SERVING_MANIFEST_SCHEMA
from humaniom.contracts.video_action import reasoner_image_keys
from humaniom.models.capabilities.video_action import validate_checkpoint_fields, validate_processor_config
from humaniom.models.checkpointing.spec import PortablePackageSpec
from humaniom.models.registry import get_model_provider_for_config


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _active_indices_from_compact(value: Any, *, action_dim: int) -> list[int]:
    indices: list[int] = []
    for item in str(value or "").split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            start_text, stop_text = item.split(":", 1)
            start, stop = int(start_text), int(stop_text)
            if stop <= start:
                raise ValueError(
                    "Processor action mask ranges must have stop > start"
                )
            indices.extend(range(start, stop))
        else:
            indices.append(int(item))
    if not indices:
        raise ValueError("Processor action mask must select at least one dimension")
    if len(indices) != len(set(indices)):
        raise ValueError("Processor action mask contains duplicate dimensions")
    if any(index < 0 or index >= int(action_dim) for index in indices):
        raise ValueError("Processor action mask is outside the checkpoint action dim")
    return indices


def _processor_config(
    checkpoint: Path,
    model_config: dict[str, Any],
    spec: PortablePackageSpec,
) -> dict[str, Any]:
    if spec.processor_profile == "checkpoint_native":
        path = checkpoint / "processor_config.json"
        config = _read_json(path) if path.is_file() else {}
        validate_processor_config(config)
        if "reasoner" in config:
            reasoner_image_keys(config["reasoner"])
        return config
    if spec.processor_profile not in {
        "video_action_v1",
        "unified_video_action_v1",
    }:
        raise ValueError(
            "Unsupported portable Processor profile: "
            f"{spec.processor_profile}"
        )
    if spec.processor_profile == "unified_video_action_v1":
        generator_config = model_config.get("generator_config")
        if not isinstance(generator_config, dict):
            raise ValueError("Unified portable generator_config must be a mapping")
        model_config = generator_config
    manifest_path = checkpoint / "serving_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("serving_manifest.json is required for a portable checkpoint")
    manifest = _read_json(manifest_path)
    if manifest.get("schema") != SERVING_MANIFEST_SCHEMA:
        raise ValueError("Unsupported serving manifest schema")
    defaults = manifest.get("inference", {}).get("defaults", {})
    unknown = defaults.keys() - {"image", "video", "reasoner", "policy", "artifacts", "performance", "runtime"}
    if unknown:
        raise ValueError(f"Unsupported inference settings: {sorted(unknown)}")
    # Older processor manifests also carry the image history length.
    validate_checkpoint_fields({k: v for k, v in model_config.items() if k != "sparse_history_video_num_frames"},
                               generator=True)
    interface = manifest.get("interface", {})
    action = interface.get("action", {})
    state = interface.get("state", {})
    image = defaults.get("image", {})
    video = defaults.get("video", {})
    policy = defaults.get("policy", {})
    reasoner = defaults.get("reasoner", {})
    artifacts = manifest.get("artifacts", {})
    norm = artifacts.get("norm", {})
    action_layout = str(action.get("layout") or model_config.get("action_layout"))
    action_dim = int(action.get("dim") or model_config.get("action_dim"))
    compact_action_mask = dict(policy.get("action_mask", {}) or {}).get(
        "resolved_active_dimensions_compact"
    )
    if compact_action_mask:
        active_indices = _active_indices_from_compact(
            compact_action_mask,
            action_dim=action_dim,
        )
    else:
        active_indices = list(range(action_dim))
    output_layout = str(policy.get("action_output_layout") or action_layout)
    if output_layout not in {action_layout, "checkpoint", "acone_raw30_quat_wxyz_absolute"}:
        raise ValueError(f"Unsupported Processor action output layout: {output_layout}")
    output_dim = int(policy.get("action_dim") or action_dim)
    robot_name = policy.get("robot_name")
    processor_config = {
        "image": {
            "mapping": image.get("mapping", {}),
            "order": image.get("order", []),
        },
        "video": {
            "height": int(video.get("height")),
            "width": int(video.get("width")),
            "history_frames": int(
                model_config.get("sparse_history_video_num_frames", 0)
            ),
            "future_frames": int(model_config.get("future_video_num_frames", 1)),
        },
        "action": {
            "layout": action_layout,
            "dim": action_dim,
            "steps": int(
                action.get("future_steps")
                or model_config.get("future_action_steps")
            ),
            "active_indices": active_indices,
            "output_layout": output_layout,
            "output_dim": output_dim,
        },
        "state": {
            "enabled": bool(state.get("enabled", False)),
            "required": bool(state.get("required", False)),
            "dim": int(model_config.get("state_dim", 1)),
            "horizon": int(model_config.get("state_horizon", 1)),
        },
        "identity": {
            "robot_name": robot_name,
            "dataset_mlp_name": policy.get("dataset_mlp_name"),
        },
        "policy": {
            "frame_type": policy.get("frame_type", "absolute"),
            "model_rot_repr": policy.get("model_rot_repr", "rotvec"),
            "client_rot_repr": policy.get("client_rot_repr", "euler"),
            "bi_arm": bool(policy.get("bi_arm", True)),
        },
        "artifacts": {
            "action_norm": norm.get("action"),
            "state_norm": norm.get("state"),
            "text_embeddings": artifacts.get("text_embeddings", {}).get("path"),
        },
    }
    if spec.processor_profile == "unified_video_action_v1":
        reasoner_config = {"image_keys": list(reasoner_image_keys(reasoner))}
        if reasoner.get("image") is not None:
            if not isinstance(reasoner["image"], dict):
                raise ValueError("reasoner.image must be a mapping")
            reasoner_config["image"] = dict(reasoner["image"])
        processor_config.update(
            {
                "text": {"enabled": False},
                "reasoner": {
                    **reasoner_config,
                    "state_scope": "request",
                    "use_cache": False,
                },
            }
        )
    return processor_config


def _validate_portable_artifacts(
    checkpoint: Path,
    processor_config: dict[str, Any],
    *,
    spec: PortablePackageSpec,
) -> None:
    required = set(spec.required_artifacts)
    text_path = processor_config.get("artifacts", {}).get("text_embeddings")
    if text_path:
        directory = checkpoint / text_path
        if not directory.is_dir() or not all(
            (directory / name).is_file() for name in ("meta.json", "index.jsonl", "data.bin")
        ):
            raise ValueError("Expected an indexed text embedding directory in the checkpoint")
    if spec.processor_profile == "checkpoint_native":
        missing = sorted(
            relative
            for relative in required
            if not (checkpoint / relative).exists()
        )
        if missing:
            raise FileNotFoundError(
                "Portable checkpoint artifacts are missing: "
                + ", ".join(missing)
            )
        return
    processor_artifacts = processor_config.get("artifacts", {})
    artifact_keys = ["action_norm"]
    if spec.processor_profile == "video_action_v1":
        artifact_keys.append("text_embeddings")
    for key in artifact_keys:
        value = processor_artifacts.get(key)
        if not value:
            raise ValueError(f"Portable checkpoint is missing Processor artifact: {key}")
        required.add(str(value))
    missing = sorted(
        relative
        for relative in required
        if not (checkpoint / relative).exists()
    )
    if missing:
        raise FileNotFoundError(
            "Portable checkpoint artifacts are missing: " + ", ".join(missing)
        )
    image = processor_config.get("image", {})
    if not image.get("order") or not image.get("mapping"):
        raise ValueError("Portable Processor requires a non-empty image contract")


def _audit_imports(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and (node.module or "").partition(".")[0] == "humaniom":
                raise ValueError(f"Portable code retains project import: {path.name}")
        elif isinstance(node, ast.Import):
            if any(alias.name.partition(".")[0] == "humaniom" for alias in node.names):
                raise ValueError(f"Portable code retains project import: {path.name}")


def check_model_code_targets(checkpoint: Path, names: list[str]) -> None:
    """Do not write through links to a published checkpoint."""
    for name in names:
        path = checkpoint / name
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
            raise ValueError(f"Refusing to overwrite linked checkpoint file: {path}")


def write_model_code(checkpoint: Path, model_config: dict, spec: PortablePackageSpec) -> list[str]:
    """Write the same standalone modules for a direct save and a Trainer checkpoint."""
    sources = spec.source_builder()
    written = [f"{module}.py" for module in sources]
    check_model_code_targets(checkpoint, [*written, "config.json"])
    for module, source in sources.items():
        target = checkpoint / f"{module}.py"
        compile(source, target.name, "exec")
        target.write_text(source, encoding="utf-8")
        _audit_imports(target)
    model_config["auto_map"] = {
        "AutoConfig": f"{spec.config_module}.{spec.config_class}",
        "AutoModel": f"{spec.model_module}.{spec.model_class}",
        "AutoProcessor": f"{spec.processor_module}.{spec.processor_class}",
    }
    model_config.update(spec.config_overrides)
    (checkpoint / "config.json").write_text(json.dumps(model_config, indent=2) + "\n", encoding="utf-8")
    # HF also copies the original defining modules. Remove only exact copies.
    for source_path in spec.original_modules:
        original = checkpoint / source_path.name
        if original.is_file() and not original.is_symlink() and original.read_bytes() == source_path.read_bytes():
            original.unlink()
    return written


def write_portable_checkpoint_layer(
    checkpoint_dir: str | Path,
    *,
    finetune_base: bool = False,
) -> dict[str, Any]:
    """Write and audit the AutoModel/AutoProcessor layer of a new checkpoint."""

    checkpoint = Path(checkpoint_dir)
    config_path = checkpoint / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing model config: {config_path}")
    model_config = _read_json(config_path)
    provider = get_model_provider_for_config(model_config)
    spec = provider.portable_package_spec(model_config, finetune_base=finetune_base)
    config_files = spec.prepare_config(checkpoint, model_config) if spec.prepare_config else ()
    projection_path = checkpoint / "training_projection.json"
    projection_values = (
        dict(_read_json(projection_path).get("values") or {})
        if not finetune_base and projection_path.is_file()
        else {}
    )
    for field in (
        "share_video_action_timestep",
        "conditioning_strategy",
        "conditioning_on_first_frame",
    ):
        if field in projection_values:
            model_config[field] = projection_values[field]
    if "eval_video_denoised_steps" in projection_values:
        model_config["inference_num_steps"] = int(
            projection_values["eval_video_denoised_steps"]
        )
    processor_config = {} if finetune_base else _processor_config(checkpoint, model_config, spec)
    _validate_portable_artifacts(
        checkpoint,
        processor_config,
        spec=spec,
    )
    if finetune_base:
        check_model_code_targets(checkpoint, [projection_path.name])
    check_model_code_targets(
        checkpoint, ["processor_config.json", MODEL_CODE_STATUS, MODEL_CODE_MANIFEST],
    )
    written = write_model_code(checkpoint, model_config, spec)
    auto_map = model_config["auto_map"]
    processor_config.update(
        processor_class=spec.processor_class,
        auto_map={"AutoProcessor": auto_map["AutoProcessor"]},
    )
    processor_path = checkpoint / "processor_config.json"
    processor_path.write_text(
        json.dumps(processor_config, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    written.extend(["config.json", "processor_config.json"])

    if finetune_base:
        # The public base contains model inputs only. Trainer saves retain their run metadata.
        projection_path.unlink(missing_ok=True)
        return {"status": "complete", "written": sorted(written)}

    code_entries = []
    for relative in sorted(set(written).union(config_files)):
        path = checkpoint / relative
        code_entries.append(
            {
                "path": relative,
                "bytes": int(path.stat().st_size),
            }
        )
    manifest = {
        "version": 1,
        "schema": MODEL_CODE_SCHEMA,
        "family": spec.family,
        "variant": spec.variant,
        "transformers_auto_map": auto_map,
        "files": code_entries,
        "audit": {
            "project_imports": "absent",
            "compiled": True,
        },
    }
    manifest_path = checkpoint / MODEL_CODE_MANIFEST
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    status = {
        "version": 1,
        "status": "complete",
        "scope": "portable_transformers_checkpoint_v1",
        "artifacts": {
            "processor_config": "processor_config.json",
            "code_manifest": MODEL_CODE_MANIFEST,
        },
        "written": sorted(set(written + [MODEL_CODE_MANIFEST])),
        "missing": [],
        "warnings": [],
        "notes": [
            "Generated from the Humaniom model implementation.",
            "Load only reviewed checkpoints with trust_remote_code=True.",
        ],
    }
    (checkpoint / MODEL_CODE_STATUS).write_text(
        json.dumps(status, indent=2) + "\n", encoding="utf-8",
    )
    return status
