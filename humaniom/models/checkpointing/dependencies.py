"""Model-construction, environment, package, and source dependency artifacts."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from humaniom.config.structured import REPO_ROOT, get_path, safe_dump_yaml


def write_model_dependency_artifacts(
    config: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Package family-owned files needed to reconstruct a checkpoint."""

    from humaniom.models.registry import get_model_provider

    provider = get_model_provider(str(get_path(config, "model.family")))
    return provider.write_model_dependency_artifacts(config, output_dir)


def write_dependency_artifacts(config: dict[str, Any], output_dir: Path) -> tuple[dict[str, str], list[str]]:
    """Write portable runtime, package, and code-version dependency artifacts."""

    dependency_dir = output_dir / "artifacts" / "dependencies"
    dependency_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dependency_dir / "manifest.json"
    environment_path = dependency_dir / "environment.yaml"
    packages_path = dependency_dir / "python_packages.txt"
    code_manifest_path = dependency_dir / "code_manifest.json"
    package_names = [
        "torch",
        "transformers",
        "accelerate",
        "deepspeed",
        "diffusers",
        "lerobot",
    ]
    from humaniom.models.registry import get_model_provider

    provider = get_model_provider(str(get_path(config, "model.family")))
    dependency_package_names = getattr(provider, "dependency_package_names", None)
    if dependency_package_names is not None:
        package_names.extend(dependency_package_names(config))
    package_names = list(dict.fromkeys(package_names))
    selected_packages = {name: _package_version(name) for name in package_names}
    environment = {
        "version": 1,
        "schema": "humaniom.environment_manifest.v1",
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "runtime_env": {
            str(key): str(value)
            for key, value in (get_path(config, "runtime.worker_env", {}) or {}).items()
            if value is not None
        },
        "deepspeed_config": get_path(config, "deepspeed.config"),
    }
    environment_path.write_text(safe_dump_yaml(environment), encoding="utf-8")

    installed_packages = _installed_python_packages()
    packages_path.write_text(
        "".join(f"{name}=={version}\n" for name, version in installed_packages),
        encoding="utf-8",
    )
    untracked_source_files = _git_untracked_source_files()
    code_manifest = {
        "version": 1,
        "schema": "humaniom.code_manifest.v1",
        "repository": {
            "commit": _git_output("rev-parse", "HEAD"),
            "branch": _git_output("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": _git_dirty(untracked_source_files),
            "untracked_source_files": untracked_source_files,
        },
        "entrypoint": get_path(config, "launcher.entrypoint"),
        "model_family": get_path(config, "model.family"),
    }
    code_manifest_path.write_text(
        json.dumps(code_manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "version": 1,
        "schema": "humaniom.dependency_manifest.v1",
        "minimum_runtime_version": {
            "python": "3.10",
        },
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "packages": selected_packages,
        "runtime_env_keys": sorted(
            str(key)
            for key in (get_path(config, "runtime.worker_env", {}) or {}).keys()
        ),
        "deepspeed_config": get_path(config, "deepspeed.config"),
        "artifacts": {
            "environment": "artifacts/dependencies/environment.yaml",
            "python_packages": "artifacts/dependencies/python_packages.txt",
            "code_manifest": "artifacts/dependencies/code_manifest.json",
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    artifacts = {
        "dependency_manifest": "artifacts/dependencies/manifest.json",
        "dependency_environment": "artifacts/dependencies/environment.yaml",
        "dependency_python_packages": "artifacts/dependencies/python_packages.txt",
        "dependency_code_manifest": "artifacts/dependencies/code_manifest.json",
    }
    return artifacts, list(artifacts.values())

def _package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None

def _installed_python_packages() -> list[tuple[str, str]]:
    packages: dict[str, str] = {}
    for distribution in importlib_metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            packages[str(name)] = str(distribution.version)
    return sorted(packages.items(), key=lambda item: item[0].lower())

def _git_output(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    value = result.stdout.strip()
    return value or None

def _git_dirty(untracked_source_files: list[str] | None = None) -> bool | None:
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(result.stdout.strip()) or bool(untracked_source_files)

def _git_untracked_source_files() -> list[str]:
    try:
        result = subprocess.run(
            [
                "git",
                "ls-files",
                "--others",
                "--exclude-standard",
                "--",
                "humaniom",
                "configs",
                "tools",
                "deployment",
                "dataset",
            ],
            cwd=REPO_ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    return sorted(line for line in result.stdout.splitlines() if line)
