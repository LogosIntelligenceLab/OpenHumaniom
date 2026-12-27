"""Archive completed-epoch inference weights independently of checkpoint rotation."""

import json
import math
import os
from pathlib import Path
import re
import shutil

from humaniom.training.checkpointing.policy import COMPLETION_FILE


def completed_epoch(value):
    """Return a completed integer epoch, never a fractional early-stop budget."""
    if value is None or not math.isfinite(float(value)):
        return None
    epoch = round(float(value))
    return epoch if epoch >= 1 and math.isclose(float(value), epoch, abs_tol=1e-7) else None


def archive_epoch_weights(root, checkpoint, *, epoch, step):
    """Atomically retain immutable model artifacts, excluding training state."""
    root, checkpoint = Path(root).resolve(), Path(checkpoint)
    if (checkpoint.is_symlink() or checkpoint.parent.resolve() != root
            or not (checkpoint / COMPLETION_FILE).is_file()):
        raise ValueError("Epoch weights require a published checkpoint in the run root")
    marker = json.loads((checkpoint / COMPLETION_FILE).read_text())
    if int(marker["global_step"]) != int(step) or int(epoch) < 1:
        raise ValueError("Epoch archive does not match the published optimizer step")
    target = root / f"epoch-{int(epoch)}"
    receipt = target / "epoch_weight_archive.json"
    if target.exists():
        if target.is_symlink() or not receipt.is_file():
            raise ValueError("Existing epoch archive is not an accepted local directory")
        old = json.loads(receipt.read_text())
        if old["global_step"] != int(step) or old["epoch"] != int(epoch):
            raise ValueError("Existing epoch weights belong to a different training boundary")
        for row in old["files"]:
            path = target / row["path"]
            if not path.is_file() or path.stat().st_size != row["bytes"]:
                raise ValueError("Existing epoch archive is incomplete")
        return target
    pending = root / f".epoch-{int(epoch)}.pending"
    if pending.is_symlink():
        raise ValueError("Epoch staging path must not be a symlink")
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir()
    excluded = {COMPLETION_FILE, "trainer_state.json", "sampler_state.json",
                "optimizer.pt", "optimizer.bin", "scheduler.pt", "scaler.pt"}
    rows = []
    for base, dirs, files in os.walk(checkpoint, followlinks=False):
        dirs[:] = [name for name in dirs if not re.fullmatch(r"global_step\d+", name)]
        for name in files:
            if name in excluded or name.startswith("rng_state"):
                continue
            source = Path(base) / name
            if source.is_symlink():
                raise ValueError("Epoch archive must not capture external symlink dependencies")
            relative = source.relative_to(checkpoint)
            dest = pending / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, dest)
            except OSError:
                shutil.copy2(source, dest)
            rows.append({"path": relative.as_posix(), "bytes": dest.stat().st_size})
    if not any(row["path"].endswith((".safetensors", "pytorch_model.bin")) for row in rows):
        raise ValueError("Epoch checkpoint contains no inference model weights")
    record = {"schema": "humaniom.epoch_weights.v1", "epoch": int(epoch),
              "global_step": int(step), "files": rows}
    with (pending / receipt.name).open("w") as stream:
        json.dump(record, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    pending.rename(target)
    return target


def install_epoch_save_callback(trainer):
    """Request an extra complete checkpoint only at actual epoch boundaries."""
    from transformers import TrainerCallback

    class SaveEpochWeights(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kwargs):
            if completed_epoch(state.epoch) is not None:
                control.should_save = True
            return control

    trainer.add_callback(SaveEpochWeights())
