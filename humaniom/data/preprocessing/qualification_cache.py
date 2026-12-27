"""Single-flight full integrity audits for unchanged node-local compact data."""
import hashlib
import json
import os
from pathlib import Path
import socket


def _tree_state(root):
    root = Path(root).resolve(strict=True)
    rows = []
    for path in sorted(root.rglob("*")):
        if any(part in {".cache", "__pycache__"} for part in path.relative_to(root).parts):
            continue
        if path.is_file():
            stat = path.stat()
            digest = hashlib.blake2s()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            rows.append([str(path.relative_to(root)), str(path.resolve()), stat.st_dev,
                         stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                         digest.hexdigest()])
    return [str(root), rows]


def _digest(value):
    return hashlib.blake2s(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def singleflight_audit(cache_root, dependencies, code_identity, audit):
    """Reuse a successful audit only while every dependency's file fence matches."""
    import fcntl

    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    identity = _digest([socket.gethostname(), code_identity,
                        [str(Path(p).resolve()) for p in dependencies]])
    with (cache_root / (identity + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = [_tree_state(root) for root in dependencies]
        path = cache_root / (identity + ".json")
        if path.is_file():
            saved = json.loads(path.read_text())
            if saved.get("dependency_state") == before:
                return saved["result"]
        result = audit()
        after = [_tree_state(root) for root in dependencies]
        if before != after:
            raise ValueError("Dataset changed during full integrity audit")
        temporary = path.with_suffix(f".{os.getpid()}.pending")
        temporary.write_text(json.dumps({"dependency_state": after, "result": result}))
        temporary.replace(path)
        return result
