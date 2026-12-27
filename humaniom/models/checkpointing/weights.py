"""Validate HuggingFace weight files without importing a tensor runtime."""

import json
from contextlib import contextmanager, ExitStack
from pathlib import Path


def checkpoint_weight_files(checkpoint: Path) -> tuple[Path, ...]:
    """Return a complete unsharded or indexed HF weight set."""
    root = Path(checkpoint).resolve()
    for filename in ("model.safetensors", "model.safetensors.index.json",
                     "pytorch_model.bin", "pytorch_model.bin.index.json"):
        selected = root / filename
        if not selected.is_file():
            continue
        if not filename.endswith(".index.json"):
            return (selected,)
        index = json.loads(selected.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Missing weight_map in {selected}")
        names = list(weight_map.values())
        for name in names:
            if not isinstance(name, str) or not name or Path(name).is_absolute():
                raise ValueError(f"Invalid shard name in {selected}: {name!r}")
        shards = []
        for name in sorted(set(names)):
            shard = (root / name).resolve()
            if not shard.is_relative_to(root):
                raise ValueError(f"Shard escapes checkpoint: {name}")
            if not shard.is_file():
                raise FileNotFoundError(shard)
            shards.append(shard)
        return (selected, *shards)
    raise FileNotFoundError(f"No HuggingFace model weights in {root}")


@contextmanager
def open_safetensors_checkpoint(checkpoint: Path):
    """Map tensor names to open single-file/sharded readers without copying weights."""
    from safetensors import safe_open

    files = checkpoint_weight_files(Path(checkpoint))
    index = None
    if files[0].name.endswith('.index.json'):
        index = json.loads(files[0].read_text(encoding='utf-8'))['weight_map']
        files = files[1:]
    if any(path.suffix != '.safetensors' for path in files):
        raise ValueError('Component transfer requires safetensors checkpoint weights')
    with ExitStack() as stack:
        readers, owners = {}, {}
        for path in files:
            reader = stack.enter_context(safe_open(str(path), framework='pt', device='cpu'))
            for name in reader.keys():
                if name in readers:
                    raise ValueError(f'Duplicate checkpoint tensor: {name}')
                readers[name], owners[name] = reader, path
        if index is not None:
            root = Path(checkpoint).resolve()
            if set(index) != set(readers) or any(
                (root / filename).resolve() != owners[name]
                for name, filename in index.items()
            ):
                raise ValueError('Checkpoint index tensor ownership differs from shard contents')
        yield readers
