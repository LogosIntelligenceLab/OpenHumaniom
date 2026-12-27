"""Dataset assembly helpers for Wan video-action training."""

from __future__ import annotations

import torch
from torch.utils.data import Subset


def random_subset(dataset, count: int, *, seed: int) -> Subset | None:
    total = int(len(dataset))
    keep = min(int(count), total)
    if keep <= 0:
        return None
    if keep >= total:
        return Subset(dataset, list(range(total)))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    indices = torch.randperm(total, generator=generator)[:keep].tolist()
    indices.sort()
    return Subset(dataset, indices)


def dataset_mlp_name_from_config(config) -> str | None:
    value = getattr(config, "dataset_mlp_name", None)
    if value is None:
        return None
    value = str(value).strip()
    return value or None
