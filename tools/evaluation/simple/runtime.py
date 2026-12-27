"""Identify the local SIMPLE checkout used by one evaluation."""

from pathlib import Path
import subprocess


def simulator_source(root: Path, module: str) -> dict:
    """Record the selected evaluator and source without modifying the checkout."""
    root = root.resolve()
    src = root / "src"
    evaluator = src.joinpath(*module.split(".")).with_suffix(".py")
    if not evaluator.is_file():
        raise FileNotFoundError(f"Missing SIMPLE evaluator at {evaluator}. Check --simple-root.")
    revision = None
    if (root / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    # Track the selected checkout, including local edits outside the evaluator module.
    files = {}
    for path in sorted(src.rglob("*")):
        if path.suffix in {".py", ".yaml", ".yml", ".json", ".toml"} and path.is_file():
            stat = path.stat()
            files[path.relative_to(src).as_posix()] = [stat.st_size, stat.st_mtime_ns]
    return dict(simple_root=str(root), simple_revision=revision, simple_files=files)
