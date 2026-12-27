"""One-window Qwen visual patch projection without a general Conv3d kernel."""

import torch
from torch.nn import functional as F


def single_patch_projection(projection, *, accumulation_dtype="float32"):
    """Use live weights with explicit FP32 or the caller's native dtype policy."""
    if accumulation_dtype not in ("float32", "native"):
        raise ValueError("Patch projection accumulation_dtype must be float32 or native")
    kernel = tuple(projection.kernel_size)
    if (projection.groups != 1 or tuple(projection.stride) != kernel
            or tuple(projection.padding) != (0, 0, 0)
            or tuple(projection.dilation) != (1, 1, 1)):
        raise ValueError("Expected the native non-overlapping Qwen patch projection")

    def forward(values):
        if values.ndim != 5 or tuple(values.shape[2:]) != kernel:
            raise ValueError("Qwen projection requires one convolution window per patch")
        # Read parameters at call time: DeepSpeed moves/casts them after assembly,
        # and checkpoint restoration must never leave a stale detached copy.
        if accumulation_dtype == "native":
            output = F.linear(values.flatten(1), projection.weight.flatten(1), projection.bias)
            return output[:, :, None, None, None]
        with torch.autocast(device_type=values.device.type, enabled=False):
            weight = projection.weight.flatten(1).float()
            bias = projection.bias.float() if projection.bias is not None else None
            output = F.linear(values.flatten(1).float(), weight, bias)
        return output.to(values.dtype)[:, :, None, None, None]

    return forward
