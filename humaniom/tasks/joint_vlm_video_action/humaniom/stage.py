import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from humaniom.utils.env import require_project_env


def recorded_files(root, data):
    from .recorded import RecordedFrames

    cache = RecordedFrames(root, data)
    files = {}
    for episode in json.loads((root / data["files"]["views"]).read_bytes()):
        for view in episode["views"]:
            row = cache.entry(view)
            for name in ("file", "index_file"):
                relative = "arrays/" + row[name]
                files[relative] = cache.root / relative, relative
    return list(files.values())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Staging requires validation")
    root = Path(require_project_env("DATA_ROOT"))
    data = json.loads(require_project_env("RECIPE"))["data"]
    M = data["task"]
    local = Path(require_project_env("LOCAL")).resolve()
    assert local.is_relative_to(Path("/tmp")) and local.name.startswith("humaniom-native-")

    def read(f):
        return json.loads(f.read_bytes())

    def copy(row):
        src, relative = row
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError(f"Invalid cache path: {relative}")
        dst = local / relative
        assert dst.resolve().is_relative_to(local)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise FileExistsError(dst)
        tmp = dst.with_name(dst.name + ".partial")
        with src.open("rb") as r, tmp.open("xb") as w:
            while b := r.read(8 << 20):
                w.write(b)
        assert src.stat().st_size == tmp.stat().st_size
        tmp.chmod(0o444)
        tmp.rename(dst)
        return dst.stat().st_size

    if data["reader"] == "indexed":
        manifest = root / "cache_manifest.json"
        rows = [(root / "frozen" / r["name"], r["name"]) for r in read(manifest)]
    else:
        rows = recorded_files(root, data)
    cap = sum(s.stat().st_size for s, _ in rows)
    print("stage", M, len(rows), cap)
    if shutil.disk_usage(local).free < cap + (64 << 30):
        print("insufficient scratch; use shared")
        sys.exit(0)
    start = time.monotonic()
    total = 0
    with ThreadPoolExecutor(10) as e:
        for i, n in enumerate(e.map(copy, rows)):
            total += n
            if i % 250 == 0:
                print("stage", i, total, round(time.monotonic() - start, 2))
    assert total == cap
    print("STAGED", total, time.monotonic() - start)
