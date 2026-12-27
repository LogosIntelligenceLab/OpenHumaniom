"""Process-local runtime setup performed before model and Trainer construction."""

from __future__ import annotations

import os

import torch
from transformers.trainer_utils import IntervalStrategy, SaveStrategy


def _bind_cuda_device_for_distributed(*, require_cuda: bool = False) -> None:
    """Bind each torchrun worker before precision validation or collectives."""

    world_size = int(os.environ.get("WORLD_SIZE", "1") or 1)
    rank = int(os.environ.get("RANK", "0") or 0)
    local_rank = int(os.environ.get("LOCAL_RANK", "0") or 0)
    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    if not cuda_available:
        if not require_cuda:
            return
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
        nvidia_visible = os.environ.get("NVIDIA_VISIBLE_DEVICES", "<unset>")
        raise RuntimeError(
            "CUDA is unavailable before TrainingArguments precision validation: "
            f"rank={rank} local_rank={local_rank} world_size={world_size} "
            f"CUDA_VISIBLE_DEVICES={cuda_visible!r} "
            f"NVIDIA_VISIBLE_DEVICES={nvidia_visible!r} "
            f"torch={torch.__version__} torch_cuda={torch.version.cuda!r}"
        )

    if device_count <= 0:
        if require_cuda:
            raise RuntimeError(
                "CUDA reported available but exposed no devices before "
                f"TrainingArguments precision validation: rank={rank} "
                f"local_rank={local_rank} world_size={world_size}"
            )
        return

    if local_rank < 0 or local_rank >= device_count:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} is out of range for {device_count} "
            "visible CUDA devices before TrainingArguments precision validation; "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')!r}"
        )

    torch.cuda.set_device(local_rank)
    if rank == 0:
        print(
            "[dist-init] "
            f"local_rank={local_rank} world_size={world_size} "
            f"visible_devices={device_count} current_device={torch.cuda.current_device()} "
            f"device_name={torch.cuda.get_device_name(local_rank)!r} "
            f"bf16_supported={torch.cuda.is_bf16_supported()}",
            flush=True,
        )


def _configure_smoke_test(training_args) -> None:
    if not bool(getattr(training_args, "smoke_test", False)):
        return
    steps = max(int(getattr(training_args, "smoke_test_steps", 1) or 1), 1)
    training_args.max_steps = steps
    training_args.num_train_epochs = 1
    training_args.logging_steps = 1
    training_args.eval_strategy = IntervalStrategy.NO
    training_args.save_strategy = SaveStrategy.NO
    training_args.eval_steps = 0
    training_args.save_steps = 0
    training_args.skip_eval_dataset = True
    print(
        f"[training] smoke_test enabled: run {steps} train steps without periodic eval/checkpoint save",
        flush=True,
    )
