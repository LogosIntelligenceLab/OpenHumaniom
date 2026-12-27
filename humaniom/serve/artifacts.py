"""Checkpoint package discovery and self-describing artifact access."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from humaniom.contracts.video_action import reasoner_image_keys
from humaniom.contracts.artifacts import (
    MODEL_CODE_MANIFEST, MODEL_CODE_SCHEMA, MODEL_CODE_STATUS, NORM_MANIFEST_SCHEMA,
    SERVING_MANIFEST_SCHEMA, TEXT_EMBEDDINGS_MANIFEST_SCHEMA,
)

_CHECKPOINT_RE = re.compile(r"^(checkpoint(?:-final)?)-(\d+)$")


class CheckpointPackageError(ValueError):
    """Raised when a model package cannot be resolved or validated."""


def indexed_text_embedding_files(path: Path) -> Iterator[tuple[str, Path]]:
    """Yield the required, contained files of an indexed text cache."""
    root = path.resolve()
    for name in ("meta.json", "index.jsonl", "data.bin"):
        candidate = (root / name).resolve()
        if not candidate.is_relative_to(root):
            raise CheckpointPackageError(
                f"Indexed text embedding file escapes artifact root: {name}"
            )
        if not candidate.is_file():
            raise CheckpointPackageError(
                f"Indexed text embedding artifact is missing {name}: {path}"
            )
        yield name, candidate


def resolve_checkpoint_dir(model_path: str | Path, checkpoint: str = "auto") -> Path:
    """Resolve a HuggingFace model directory or a checkpoint under a run root."""

    root = Path(model_path).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Model path not found: {model_path}")
    root = root.resolve()
    selector = str(checkpoint or "auto").strip().lower()
    if _has_model_weights(root):
        if selector == "auto" or _CHECKPOINT_RE.match(root.name):
            return root
        try:
            return _select_checkpoint_dir(root, selector)
        except FileNotFoundError:
            if selector in {"latest", "final"}:
                return root
            raise
    return _select_checkpoint_dir(root, selector)


def _select_checkpoint_dir(run_dir: Path, checkpoint: str) -> Path:
    parsed: list[tuple[int, bool, Path]] = []
    for candidate in run_dir.iterdir():
        if not candidate.is_dir():
            continue
        match = _CHECKPOINT_RE.match(candidate.name)
        if match is None or not _has_model_weights(candidate):
            continue
        parsed.append((int(match.group(2)), match.group(1) == "checkpoint-final", candidate))
    if not parsed:
        raise FileNotFoundError(f"No loadable checkpoint-* directories found under: {run_dir}")

    selector = str(checkpoint or "auto").strip().lower()
    if selector.isdigit():
        step = int(selector)
        matches = [item for item in parsed if item[0] == step]
        if matches:
            return max(matches, key=lambda item: item[1])[2]
        raise FileNotFoundError(f"Checkpoint step {step} not found under: {run_dir}")
    if selector.startswith("checkpoint-"):
        candidate = run_dir / selector
        if _has_model_weights(candidate):
            return candidate.resolve()
        raise FileNotFoundError(f"Checkpoint directory is not loadable: {candidate}")
    if selector not in {"auto", "final", "latest"}:
        raise CheckpointPackageError(
            "checkpoint must be auto, final, latest, a step number, or checkpoint-<step>"
        )
    if selector in {"auto", "final"}:
        finals = [item for item in parsed if item[1]]
        if finals:
            return max(finals, key=lambda item: item[0])[2].resolve()
        if selector == "final":
            raise FileNotFoundError(f"No checkpoint-final-* directory found under: {run_dir}")
    return max(parsed, key=lambda item: item[0])[2].resolve()


def _has_model_weights(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    fixed_names = (
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
    )
    return any((path / name).is_file() for name in fixed_names) or any(path.glob("model-*.safetensors"))


def _read_json(path: Path, *, required: bool = False) -> dict[str, Any]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointPackageError(f"Invalid JSON artifact: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CheckpointPackageError(f"JSON artifact root must be an object: {path}")
    return value


@dataclass
class CheckpointPackage:
    """Resolved checkpoint plus its optional self-describing artifacts."""

    root: Path
    model_config: dict[str, Any]
    serving_manifest: dict[str, Any]
    artifact_status: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        checkpoint: str = "auto",
    ) -> "CheckpointPackage":
        root = resolve_checkpoint_dir(model_path, checkpoint)
        model_config = _read_json(root / "config.json", required=True)
        serving_manifest = _read_json(root / "serving_manifest.json")
        artifact_status = _read_json(root / "artifact_status.json")
        warnings: list[str] = []
        if serving_manifest and serving_manifest.get("schema") != SERVING_MANIFEST_SCHEMA:
            raise CheckpointPackageError(f"Unsupported serving manifest schema: {serving_manifest.get('schema')!r}")
        if "runtimes" in serving_manifest:
            raise CheckpointPackageError("External engine manifests are not supported by Humaniom")
        for name, key in (("loader", "key"), ("adapter", "key"), ("inference", "defaults"), ("server", "defaults")):
            if name not in serving_manifest:
                continue
            block = serving_manifest[name]
            if not isinstance(block, dict) or set(block) != {key}:
                raise CheckpointPackageError(f"Expected serving manifest {name}.{key}")
            if key == "defaults" and not isinstance(block[key], dict):
                raise CheckpointPackageError(f"Expected a mapping for {name}.defaults")
            if key == "key" and (not isinstance(block[key], str) or not block[key].strip()):
                raise CheckpointPackageError(f"Invalid {name}.key")
        model = serving_manifest.get("model", {})
        if not isinstance(model, dict) or {"loader", "reasoner_image_key"}.intersection(model):
            raise CheckpointPackageError("Invalid serving manifest model metadata")
        defaults = serving_manifest.get("inference", {}).get("defaults", {})
        if "reasoner" in defaults:
            try:
                reasoner_image_keys(defaults["reasoner"])
            except ValueError as exc:
                raise CheckpointPackageError(str(exc)) from exc
        if not serving_manifest:
            warnings.append(
                "serving_manifest.json is missing; deployment defaults are unavailable"
            )
        if artifact_status and artifact_status.get("status") != "complete":
            missing = artifact_status.get("missing") or []
            warnings.append(f"checkpoint artifact_status is incomplete; missing={missing}")
        return cls(
            root=root,
            model_config=model_config,
            serving_manifest=serving_manifest,
            artifact_status=artifact_status,
            warnings=warnings,
        )

    @property
    def is_self_describing(self) -> bool:
        return bool(self.serving_manifest)

    def validate_portable_code(self) -> None:
        """Verify the exported Transformers interface and its file inventory."""

        status = _read_json(self.root / MODEL_CODE_STATUS, required=True)
        if status.get("status") != "complete":
            raise CheckpointPackageError(f"transformers_auto requires {MODEL_CODE_STATUS} status=complete")
        manifest = _read_json(self.root / MODEL_CODE_MANIFEST, required=True)
        if manifest.get("schema") != MODEL_CODE_SCHEMA:
            raise CheckpointPackageError(
                "Unsupported portable code manifest schema: "
                f"{manifest.get('schema')!r}"
            )
        auto_map = self.model_config.get("auto_map")
        if (not isinstance(auto_map, dict) or set(auto_map) != {"AutoConfig", "AutoModel", "AutoProcessor"}
                or auto_map != manifest.get("transformers_auto_map")):
            raise CheckpointPackageError("Transformers auto_map differs from the reviewed model manifest")
        files = list(manifest.get("files") or [])
        if not files:
            raise CheckpointPackageError("Portable code manifest has no files")
        root = self.root.resolve()
        for entry in files:
            relative = Path(str(entry.get("path", "")))
            if not str(relative) or relative.is_absolute() or ".." in relative.parts:
                raise CheckpointPackageError(
                    f"Invalid portable code manifest path: {relative}"
                )
            path = (root / relative).resolve()
            if path.parent != root and root not in path.parents:
                raise CheckpointPackageError(
                    f"Portable code manifest path escapes checkpoint: {relative}"
                )
            if not path.is_file():
                raise FileNotFoundError(path)
            expected_bytes = int(entry.get("bytes", -1))
            if path.stat().st_size != expected_bytes:
                raise CheckpointPackageError(
                    f"Portable file size mismatch: {relative}"
                )

    @property
    def loader_key(self) -> str | None:
        return self.serving_manifest.get("loader", {}).get("key")

    @property
    def model_family(self) -> str | None:
        model = self.serving_manifest.get("model")
        if not isinstance(model, dict):
            return None
        value = model.get("family")
        return str(value) if value else None

    @property
    def capabilities(self) -> tuple[str, ...]:
        model = self.serving_manifest.get("model")
        if not isinstance(model, dict):
            return ()
        values = model.get("capabilities") or ()
        return tuple(str(value) for value in values)

    def require_capability(self, name: str, min_version: int = 1) -> None:
        versions = {}
        for value in self.capabilities:
            capability, separator, version = value.partition("@")
            if not separator or not capability:
                raise CheckpointPackageError(f"Invalid capability entry {value!r}")
            try:
                versions[capability] = int(version)
            except ValueError as exc:
                raise CheckpointPackageError(
                    f"Invalid capability entry {value!r}"
                ) from exc
        actual = versions.get(str(name))
        if actual is None or actual < int(min_version):
            raise CheckpointPackageError(
                "Checkpoint capability mismatch: "
                f"required={name}@>={min_version}, "
                f"available={sorted(self.capabilities)}"
            )

    @property
    def adapter_key(self) -> str | None:
        return self.serving_manifest.get("adapter", {}).get("key")

    def inference_defaults(self) -> dict[str, Any]:
        return dict(self.serving_manifest.get("inference", {}).get("defaults", {}))

    def server_defaults(self) -> dict[str, Any]:
        return dict(self.serving_manifest.get("server", {}).get("defaults", {}))

    def validate_interface(self) -> None:
        """Validate resolved model interface copies across package artifacts."""

        if not self.serving_manifest:
            return
        interface = self.serving_manifest.get("interface")
        action_interface = interface.get("action") if isinstance(interface, dict) else None
        if isinstance(action_interface, dict):
            norm_manifest = self._load_artifact_manifest(
                "norm",
                "artifacts/norm/manifest.json",
            )
            norm_interface = (
                norm_manifest.get("interface")
                if isinstance(norm_manifest, dict)
                else None
            )
            norm_interface = (
                norm_interface if isinstance(norm_interface, dict) else {}
            )
            comparisons = {
                "action_layout": (
                    action_interface.get("layout"),
                    self.model_config.get("action_layout"),
                    norm_interface.get("action_layout"),
                ),
                "action_dim": (
                    action_interface.get("dim"),
                    self.model_config.get("action_dim"),
                    norm_interface.get("action_dim"),
                ),
                "future_action_steps": (
                    action_interface.get("future_steps"),
                    self.model_config.get("future_action_steps"),
                    norm_interface.get("future_action_steps"),
                ),
            }
            conflicts: list[str] = []
            for name, values in comparisons.items():
                present = [
                    _normalize_interface_value(value)
                    for value in values
                    if value is not None
                ]
                if present and any(value != present[0] for value in present[1:]):
                    conflicts.append(f"{name}={list(values)}")
            if conflicts:
                raise CheckpointPackageError(
                    "Checkpoint action interface copies disagree: "
                    + ", ".join(conflicts)
                )

        video_interface = (
            interface.get("video") if isinstance(interface, dict) else None
        )
        inference_video = self.inference_defaults().get("video")
        if isinstance(video_interface, dict) and isinstance(inference_video, dict):
            conflicts = []
            for name in ("height", "width"):
                values = (
                    video_interface.get(name),
                    inference_video.get(name),
                )
                present = [
                    _normalize_interface_value(value)
                    for value in values
                    if value is not None
                ]
                if present and any(value != present[0] for value in present[1:]):
                    conflicts.append(f"{name}={list(values)}")
            if conflicts:
                raise CheckpointPackageError(
                    "Checkpoint video interface copies disagree: "
                    + ", ".join(conflicts)
                )

    def action_norm_path(self) -> Path | None:
        ref = self._artifact_ref("norm", "action")
        candidate = self._resolve_optional_ref(ref, "artifacts/norm/action_norm.json")
        if candidate is None:
            return None
        return candidate

    def state_norm_path(self) -> Path | None:
        ref = self._artifact_ref("norm", "state")
        candidate = self._resolve_optional_ref(ref, "artifacts/norm/state_norm.json")
        if candidate is None:
            return None
        return candidate

    def text_embeddings_path(self) -> Path | None:
        ref = self._artifact_ref("text_embeddings", "path")
        candidate = self._resolve_optional_ref(
            ref,
            "artifacts/inference/text_embeddings.indexed",
            allow_directory=True,
        )
        if candidate is None:
            return None
        text_manifest = self._load_artifact_manifest(
            "text_embeddings",
            "artifacts/inference/text_embeddings_manifest.json",
        )
        if not candidate.is_dir():
            raise CheckpointPackageError("Expected an indexed text embedding directory")
        self._verify_indexed_text_embeddings(candidate, text_manifest)
        return candidate

    def batch_schema_path(self) -> Path | None:
        ref = self._artifact_ref("data", "batch_schema")
        return self._resolve_optional_ref(ref, "artifacts/data/batch_schema.json")

    def data_manifest_path(self) -> Path | None:
        ref = self._artifact_ref("data", "manifest")
        return self._resolve_optional_ref(ref, "artifacts/data/data_manifest.json")

    def action_format_path(self) -> Path | None:
        """Return the checkpoint-local action-format contract when available."""

        ref = self._artifact_ref("data", "action_format")
        return self._resolve_optional_ref(
            ref,
            "artifacts/data/action_format.json",
        )

    def resolve_action_mask_contract(
        self,
        *,
        source_id: str,
        profile: str | None = None,
    ) -> dict[str, Any]:
        """Resolve one inference mask from the packaged per-source contracts."""

        path = self.action_format_path()
        if path is None:
            raise CheckpointPackageError(
                "Checkpoint does not package artifacts/data/action_format.json"
            )
        artifact = _read_json(path, required=True)
        _validate_action_format_artifact(
            artifact,
            model_config=self.model_config,
        )

        selected_source = str(source_id or "").strip()
        if not selected_source:
            raise CheckpointPackageError(
                "policy.action_mask.source_id must be non-empty"
            )
        sources = [
            source
            for source in artifact.get("sources") or []
            if isinstance(source, dict)
            and str(source.get("source_id") or "").strip() == selected_source
        ]
        if len(sources) != 1:
            available = sorted(
                str(source.get("source_id"))
                for source in artifact.get("sources") or []
                if isinstance(source, dict) and source.get("source_id")
            )
            raise CheckpointPackageError(
                f"Action-mask source {selected_source!r} was not uniquely found; "
                f"available={available}"
            )

        requested_profile = str(profile or "").strip().lower() or None
        contracts = [
            contract
            for contract in sources[0].get("contracts") or []
            if isinstance(contract, dict)
        ]
        if requested_profile is not None:
            contracts = [
                contract
                for contract in contracts
                if str(contract.get("action_mask_profile") or "").strip().lower()
                == requested_profile
            ]
        if len(contracts) != 1:
            available_profiles = sorted(
                str(contract.get("action_mask_profile") or "source-native")
                for contract in sources[0].get("contracts") or []
                if isinstance(contract, dict)
            )
            raise CheckpointPackageError(
                f"Action-mask source {selected_source!r} does not resolve to one "
                f"contract for profile={requested_profile!r}; "
                f"available_profiles={available_profiles}"
            )

        contract = dict(contracts[0])
        if contract.get("mask_kind") != "configured_profile":
            raise CheckpointPackageError(
                f"Action-mask source {selected_source!r} is source-native and "
                "does not provide a deterministic inference mask"
            )
        active_dimensions = contract.get("active_dimensions")
        if not isinstance(active_dimensions, list) or not active_dimensions:
            raise CheckpointPackageError(
                f"Action-mask source {selected_source!r} has no active dimensions"
            )
        contract["source_id"] = selected_source
        contract["artifact_path"] = str(path)
        contract["layout"] = dict(artifact.get("layout") or {})
        return contract

    def validate_robot_identity(self) -> None:
        """Validate the identity and tensor before loading the model."""
        from humaniom.models.checkpointing.inspection import checkpoint_robot_identity

        try:
            checkpoint_robot_identity(self.root)
        except (ValueError, OSError) as exc:
            raise CheckpointPackageError(f"Invalid robot embedding: {exc}") from exc

    def _artifact_ref(self, group: str, name: str) -> Any:
        artifacts = self.serving_manifest.get("artifacts")
        if not isinstance(artifacts, dict):
            return None
        grouped = artifacts.get(group)
        return grouped.get(name) if isinstance(grouped, dict) else None

    def _load_artifact_manifest(self, group: str, default: str) -> dict[str, Any]:
        ref = self._artifact_ref(group, "manifest")
        path = self._resolve_optional_ref(ref, default)
        manifest = _read_json(path) if path is not None else {}
        expected = {"norm": NORM_MANIFEST_SCHEMA, "text_embeddings": TEXT_EMBEDDINGS_MANIFEST_SCHEMA}
        if manifest and manifest.get("schema") != expected[group]:
            raise CheckpointPackageError(f"Unsupported {group} manifest schema: {manifest.get('schema')!r}")
        return manifest

    def _requires_v2_artifacts(self) -> bool:
        return self.serving_manifest.get("schema") == SERVING_MANIFEST_SCHEMA

    def _resolve_optional_ref(
        self,
        ref: Any,
        default: str | None = None,
        *,
        allow_directory: bool = False,
    ) -> Path | None:
        value = ref
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise CheckpointPackageError("Expected a non-empty checkpoint-relative artifact path")
        if value is None and default is not None:
            candidate = self.root / default
            if candidate.is_file() or (allow_directory and candidate.is_dir()):
                value = default
        if not value:
            return None
        relative = Path(str(value))
        if relative.is_absolute():
            raise CheckpointPackageError(
                f"Checkpoint manifest artifact paths must be relative: {relative}"
            )
        artifact_root = self.root.resolve()
        candidate = (artifact_root / relative).resolve()
        try:
            candidate.relative_to(artifact_root)
        except ValueError as exc:
            raise CheckpointPackageError(
                f"Checkpoint manifest artifact escapes model root: {relative}"
            ) from exc
        if not candidate.is_file() and not (
            allow_directory and candidate.is_dir()
        ):
            raise CheckpointPackageError(
                f"Checkpoint manifest references a missing artifact: {relative}"
            )
        return candidate

    def _verify_indexed_text_embeddings(
        self,
        path: Path,
        manifest: dict[str, Any],
    ) -> None:
        files = manifest.get("files")
        if self._requires_v2_artifacts() and not isinstance(files, dict):
            raise CheckpointPackageError(
                "serving_manifest.v2 requires an indexed text "
                "embedding manifest"
            )
        files = files if isinstance(files, dict) else {}
        for name, candidate in indexed_text_embedding_files(path):
            record = files.get(name)
            if self._requires_v2_artifacts() and (
                not isinstance(record, dict)
                or record.get("bytes") is None
            ):
                raise CheckpointPackageError(
                    "serving_manifest.v2 requires indexed text embedding "
                    f"size metadata for {name}"
                )
            if isinstance(record, dict) and record.get("bytes") is not None:
                try:
                    expected_bytes = int(record["bytes"])
                except (TypeError, ValueError) as exc:
                    raise CheckpointPackageError(
                        f"Invalid indexed text embedding size for {name}"
                    ) from exc
                if candidate.stat().st_size != expected_bytes:
                    raise CheckpointPackageError(
                        "Indexed text embedding size mismatch: "
                        f"path={candidate} expected={expected_bytes} "
                        f"actual={candidate.stat().st_size}"
                    )


def _normalize_interface_value(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _validate_action_format_artifact(
    artifact: dict[str, Any],
    *,
    model_config: dict[str, Any],
) -> None:
    if artifact.get("schema") != "humaniom.action_format.v1":
        raise CheckpointPackageError(
            f"Unsupported action-format schema={artifact.get('schema')!r}"
        )
    layout = artifact.get("layout")
    if not isinstance(layout, dict):
        raise CheckpointPackageError("Action-format layout must be an object")
    try:
        dimension = int(layout.get("dimension") or 0)
    except (TypeError, ValueError) as exc:
        raise CheckpointPackageError(
            f"Invalid action-format dimension={layout.get('dimension')!r}"
        ) from exc
    if dimension <= 0:
        raise CheckpointPackageError(
            f"Action-format dimension must be positive, got {dimension}"
        )
    model_dimension = model_config.get("action_dim")
    if model_dimension is not None and int(model_dimension) != dimension:
        raise CheckpointPackageError(
            "Action-format dimension disagrees with checkpoint config: "
            f"artifact={dimension} config={model_dimension}"
        )

    for source in artifact.get("sources") or []:
        if not isinstance(source, dict):
            raise CheckpointPackageError(
                "Action-format sources must contain objects"
            )
        for contract in source.get("contracts") or []:
            if not isinstance(contract, dict):
                raise CheckpointPackageError(
                    "Action-format contracts must contain objects"
                )
            previous_stop = 0
            active_count = 0
            for item in contract.get("active_dimensions") or []:
                if not isinstance(item, dict):
                    raise CheckpointPackageError(
                        "Action-format active dimensions must contain objects"
                    )
                try:
                    start = int(item.get("start"))
                    stop = int(item.get("stop"))
                except (TypeError, ValueError) as exc:
                    raise CheckpointPackageError(
                        "Invalid action-format active range values: "
                        f"source={source.get('source_id')!r} item={item!r}"
                    ) from exc
                if start < previous_stop or stop <= start or stop > dimension:
                    raise CheckpointPackageError(
                        "Invalid action-format active range: "
                        f"source={source.get('source_id')!r} range={start}:{stop} "
                        f"dimension={dimension}"
                    )
                active_count += stop - start
                previous_stop = stop
            if contract.get("active_dimension_count", active_count) != active_count:
                raise CheckpointPackageError("Action-format active dimension count mismatch")
