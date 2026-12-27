"""Source-manifest onboarding and diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import MISSING, asdict, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from humaniom.contracts.action import resolve_action_layout_dim
from humaniom.data.config.source import (
    LeRobotSourceConfig,
    ManifestSelectionConfig,
    SourceManifest,
    SourceSelectionConfig,
)
from humaniom.data.sources.lerobot.loaders.registry import (
    resolve_lerobot_plugin,
    select_loader_rule,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
_PLUGIN_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class SourceCliError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        context: dict[str, Any] | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.context = context or {}
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": {
                "code": self.code,
                "message": str(self),
                "context": self.context,
                "hint": self.hint,
            },
        }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.data source",
        description=__doc__,
    )
    subparsers = parser.add_subparsers(dest="source_command", required=True)

    schema = subparsers.add_parser(
        "schema",
        help="Print the canonical source-manifest field ownership summary.",
    )
    _add_format(schema)

    init = subparsers.add_parser("init", help="Create a canonical source manifest.")
    init.add_argument("--output", required=True, type=Path)
    init.add_argument("--plugin", required=True)
    init.add_argument("--repo-id", required=True)
    init.add_argument("--root", required=True)
    init.add_argument("--tag")
    init.add_argument("--robot-name")
    init.add_argument("--dataset-mlp-name")
    init.add_argument("--video-key", action="append", default=[])
    init.add_argument("--action-key", action="append", default=[])
    init.add_argument("--state-key", action="append", default=[])
    init.add_argument("--force", action="store_true")
    _add_format(init)

    for name, help_text in (
        ("validate", "Validate schema, ownership, and plugin selection."),
        ("inspect", "Print resolved source and plugin metadata."),
        ("doctor", "Check local files and raw feature keys."),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--manifest", required=True, type=Path)
        command.add_argument(
            "--allow-default",
            action="store_true",
            help="Allow an implicit generic default plugin.",
        )
        if name == "doctor":
            command.add_argument(
                "--offline",
                action="store_true",
                help="Never attempt network access; currently always enforced.",
            )
        _add_format(command)

    build_norm = subparsers.add_parser(
        "build-norm",
        help="Build or print the canonical action-norm command.",
    )
    build_norm.add_argument("--manifest", required=True, type=Path)
    build_norm.add_argument("--split-json", required=True, type=Path)
    build_norm.add_argument("--output", required=True, type=Path)
    build_norm.add_argument("--action-layout", required=True)
    build_norm.add_argument("--action-dim", required=True, type=int)
    build_norm.add_argument("--future-steps", required=True, type=int)
    build_norm.add_argument("--target-action-fps", required=True, type=float)
    build_norm.add_argument("--split-apply-tag", action="append", default=[])
    build_norm.add_argument("--execute", action="store_true")
    _add_format(build_norm)

    return parser


def _add_format(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        dest="output_format",
    )


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        payload = _dispatch(args)
    except SourceCliError as exc:
        _emit(exc.to_dict(), args.output_format)
        return 2
    except Exception as exc:
        message = str(exc)
        code = message.split(":", 1)[0]
        if not re.fullmatch(r"[A-Z][A-Z0-9_]+", code):
            code = "SOURCE_INTERNAL_ERROR"
        error = SourceCliError(
            code,
            message,
            context={"exception": type(exc).__name__},
        )
        _emit(error.to_dict(), args.output_format)
        return 2

    _emit({"ok": True, **payload}, args.output_format)
    return 0


def _dispatch(args: argparse.Namespace) -> dict[str, Any]:
    if args.source_command == "schema":
        return _schema_summary()
    if args.source_command == "init":
        return _init_manifest(args)
    if args.source_command in {"validate", "inspect", "doctor"}:
        manifest = _load_manifest(args.manifest)
        resolved = _resolve_manifest_plugins(
            manifest,
            allow_default=bool(args.allow_default),
        )
        if args.source_command == "validate":
            return {
                "command": "validate",
                "manifest": str(args.manifest),
                "sources": resolved,
            }
        if args.source_command == "inspect":
            return {
                "command": "inspect",
                "manifest": str(args.manifest),
                "manifest_selection": asdict(manifest.selection),
                "sources": resolved,
            }
        diagnostics = _doctor_sources(manifest, resolved)
        if any(item.get("errors") for item in diagnostics):
            raise SourceCliError(
                "SOURCE_DOCTOR_FAILED",
                "One or more source diagnostics failed.",
                context={"sources": diagnostics},
                hint="Fix the reported local paths or raw feature keys.",
            )
        return {
            "command": "doctor",
            "manifest": str(args.manifest),
            "offline": True,
            "sources": diagnostics,
        }
    if args.source_command == "build-norm":
        return _build_norm(args)
    raise AssertionError(f"Unhandled source command: {args.source_command}")


def _schema_summary() -> dict[str, Any]:
    return {
        "command": "schema",
        "schema_version": 1,
        "owners": {
            "manifest": _dataclass_schema(SourceManifest),
            "manifest_selection": _dataclass_schema(ManifestSelectionConfig),
            "source_selection": _dataclass_schema(SourceSelectionConfig),
            "lerobot_source": _dataclass_schema(LeRobotSourceConfig),
        },
    }


def _dataclass_schema(config_type) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for item in fields(config_type):
        if item.default is not MISSING:
            default = item.default
            required = False
        elif item.default_factory is not MISSING:
            default = item.default_factory()
            required = False
        else:
            default = None
            required = True
        if is_dataclass(default):
            default = asdict(default)
        summary.append(
            {
                "name": item.name,
                "type": str(item.type),
                "required": required,
                "default": default,
            }
        )
    return summary


def _load_manifest(path: Path) -> SourceManifest:
    if not path.is_file():
        raise SourceCliError(
            "SOURCE_MANIFEST_NOT_FOUND",
            f"Source manifest does not exist: {path}",
            hint="Create one with python -m tools.data source init.",
        )
    return SourceManifest.from_yaml(path)


def _resolve_manifest_plugins(
    manifest: SourceManifest,
    *,
    allow_default: bool,
) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for config in manifest.lerobot_datasets:
        rule = select_loader_rule(config)
        if rule.name == "default" and not config.plugin and not allow_default:
            raise SourceCliError(
                "SOURCE_PLUGIN_REQUIRED",
                "Source does not match a registered plugin and has no explicit plugin.",
                context={"repo_id": config.repo_id, "tag": config.tag},
                hint="Set plugin: default only when the raw schema is already canonical.",
            )
        plugin = resolve_lerobot_plugin(config)
        resolved.append(plugin.inspect(config))
    return resolved


def _init_manifest(args: argparse.Namespace) -> dict[str, Any]:
    if not _PLUGIN_NAME.fullmatch(args.plugin):
        raise SourceCliError(
            "SOURCE_PLUGIN_NAME_INVALID",
            f"Invalid plugin name: {args.plugin!r}",
            hint="Use lowercase snake_case.",
        )
    output = args.output.expanduser()
    if output.exists() and not args.force:
        raise SourceCliError(
            "SOURCE_OUTPUT_EXISTS",
            f"Refusing to overwrite existing file: {output}",
            hint="Pass --force only after reviewing the existing manifest.",
        )

    source = {
        "repo_id": args.repo_id,
        "plugin": args.plugin,
        "root": args.root,
        "tag": args.tag or args.plugin,
        "robot_name": args.robot_name,
        "dataset_mlp_name": args.dataset_mlp_name,
        "select_video_keys": list(args.video_key),
        "select_action_keys": list(args.action_key),
        "select_state_keys": list(args.state_key),
        "selection": {
            "sample_fraction": 1.0,
            "sample_seed": 42,
        },
    }
    source = {key: value for key, value in source.items() if value is not None}
    payload = {
        "lerobot_datasets": [source],
        "selection": {
            "split_json": None,
            "split_jsons": [],
            "split_apply_tags": [],
            "eval_lerobot_tags": [],
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )
    SourceManifest.from_yaml(output)
    return {
        "command": "init",
        "manifest": str(output),
        "plugin": args.plugin,
        "repo_id": args.repo_id,
    }


def _doctor_sources(
    manifest: SourceManifest,
    resolved: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    lerobot_resolved = resolved[: len(manifest.lerobot_datasets)]
    for config, resolved_item in zip(
        manifest.lerobot_datasets,
        lerobot_resolved,
        strict=True,
    ):
        root = Path(
            config.root
            or os.environ.get("HF_LEROBOT_HOME", "")
            or "~/.cache/huggingface/lerobot"
        ).expanduser()
        if not root.is_absolute():
            root = REPO_ROOT / root
        plugin = resolve_lerobot_plugin(config)
        metadata_glob = plugin.local_metadata_glob.format(repo_id=config.repo_id)
        info_paths = sorted(root.glob(metadata_glob)) if root.exists() else []
        direct_info_path = root / "meta" / "info.json"
        if not info_paths and direct_info_path.is_file():
            info_paths = [direct_info_path]
        repo_path = (
            root
            if metadata_glob.startswith("*") or direct_info_path in info_paths
            else root / config.repo_id
        )
        item = dict(resolved_item)
        item.update(
            {
                "repo_path": str(repo_path),
                "repo_exists": repo_path.exists(),
                "info_path": str(info_paths[0]) if info_paths else None,
                "info_exists": bool(info_paths),
                "metadata_count": len(info_paths),
                "errors": [],
                "warnings": [],
            }
        )
        if not repo_path.exists():
            item["errors"].append(
                {
                    "code": "SOURCE_REPO_NOT_FOUND",
                    "message": f"Dataset repo path does not exist: {repo_path}",
                }
            )
        elif not info_paths:
            item["errors"].append(
                {
                    "code": "SOURCE_INFO_NOT_FOUND",
                    "message": (
                        "Missing LeRobot metadata matching "
                        f"{root / metadata_glob}"
                    ),
                }
            )
        else:
            required_keys = {
                "video": list(config.select_video_keys or []),
                "action": list(config.select_action_keys or []),
                "state": list(config.select_state_keys or []),
            }
            virtual_groups = set(plugin.virtual_feature_groups)
            first_info: dict[str, Any] | None = None
            for info_path in info_paths:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                if first_info is None:
                    first_info = info
                features = info.get("features") or {}
                for kind, keys in required_keys.items():
                    if kind in virtual_groups:
                        continue
                    missing = [key for key in keys if key not in features]
                    if missing:
                        item["errors"].append(
                            {
                                "code": "SOURCE_RAW_KEY_MISSING",
                                "message": (
                                    f"Missing {kind} feature keys in {info_path}: "
                                    f"{missing}"
                                ),
                            }
                        )
            if first_info is not None:
                item["fps"] = first_info.get("fps")
                item["robot_type"] = first_info.get("robot_type")
                item["feature_count"] = len(first_info.get("features") or {})
        diagnostics.append(item)

    return diagnostics


def _build_norm(args: argparse.Namespace) -> dict[str, Any]:
    _load_manifest(args.manifest)
    _, resolved_dim = resolve_action_layout_dim(
        args.action_dim,
        args.action_layout,
    )
    if int(args.future_steps) <= 0 or float(args.target_action_fps) <= 0:
        raise SourceCliError(
            "SOURCE_NORM_ARGUMENT_INVALID",
            "future-steps and target-action-fps must be positive.",
        )

    command = [
        sys.executable,
        str(REPO_ROOT / "tools" / "data" / "norm" / "compute_norm_from_manifest.py"),
        "--manifest",
        str(args.manifest),
        "--split-json",
        str(args.split_json),
        "--chunk-size",
        str(args.future_steps),
        "--target-action-fps",
        str(args.target_action_fps),
        "--action-layout",
        args.action_layout,
        "--action-dim",
        str(resolved_dim),
        "--lazy",
        "--out",
        str(args.output),
    ]
    for tag in args.split_apply_tag:
        command.extend(["--split-apply-tags", tag])
    if args.execute:
        result = subprocess.run(command, cwd=REPO_ROOT, check=False)
        if result.returncode != 0:
            raise SourceCliError(
                "SOURCE_NORM_BUILD_FAILED",
                f"Norm command failed with exit code {result.returncode}.",
                context={"command": command},
            )
    return {
        "command": "build-norm",
        "executed": bool(args.execute),
        "argv": command,
        "output": str(args.output),
    }


def _emit(payload: dict[str, Any], output_format: str) -> None:
    if output_format == "json":
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if payload.get("ok"):
        print("ok")
        for key, value in payload.items():
            if key == "ok":
                continue
            if isinstance(value, (dict, list)):
                print(f"{key}={json.dumps(value, sort_keys=True)}")
            else:
                print(f"{key}={value}")
        return
    error = payload["error"]
    print(f"{error['code']}: {error['message']}", file=sys.stderr)
    if error.get("context"):
        print(
            "context=" + json.dumps(error["context"], sort_keys=True),
            file=sys.stderr,
        )
    if error.get("hint"):
        print(f"hint={error['hint']}", file=sys.stderr)
