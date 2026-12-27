"""Internal command construction used by canonical training bootstrap."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from humaniom.config.structured import ConfigError, REPO_ROOT, get_path


def build_application_command(
    config_path: Path,
    overrides: list[str] | tuple[str, ...],
) -> list[str]:
    """Return the canonical application argv stored with run artifacts."""

    command = [
        sys.executable,
        "-m",
        "humaniom.training.entrypoint",
        "--config",
        _display_path(config_path),
    ]
    for override in overrides:
        command.extend(["--set", str(override)])
    return command


def run_local_workers(args, *, env, log_dir: Path) -> int:
    """Use the canonical worker command for a locally managed torchrun group."""
    command = build_application_command(Path(args.config), [*args.set_overrides, *args.overrides])
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone",
         f"--nproc-per-node={env['GPUS_PER_NODE']}", "--log-dir", str(log_dir), "--tee", "3",
         *command[1:]],
        env=env, cwd=REPO_ROOT, check=True,
    )
    return 0


def validate_text_cache_settings(config: Mapping[str, Any]) -> None:
    """Reject retired cache requests before training starts."""
    if get_path(config, "data.text_embeddings.auto_build", False):
        raise ConfigError(
            "data.text_embeddings.auto_build is unsupported. Supply a prepared cache "
            "if required and set data.text_embeddings.auto_build=false."
        )


def _display_path(path: str | Path) -> str:
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(candidate)
