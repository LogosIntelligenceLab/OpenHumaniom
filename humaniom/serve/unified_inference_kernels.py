"""Inference-only rotary and Euler fusion with explicit FP32 rounding."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotary_kernel(X, C, S, Y, N: tl.constexpr, D: tl.constexpr,
                   R: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + index, index < N, 0).to(tl.float32)
    pair = tl.load(X + (index ^ 1), index < N, 0).to(tl.float32)
    rotated = tl.where((index % D) % 2 == 0, -pair, pair)
    cosine = tl.load(C + index % R, index < N, 0).to(tl.float32)
    sine = tl.load(S + index % R, index < N, 0).to(tl.float32)
    left, right = (values * cosine).to(tl.float32), (rotated * sine).to(tl.float32)
    result = tl.inline_asm_elementwise(
        'add.rn.f32 $0, $1, $2;', constraints='=f,f,f', args=[left, right],
        dtype=tl.float32, is_pure=True, pack=1)
    tl.store(Y + index, result, index < N)


def rotary(values, embedding, original):
    cosine, sine = embedding
    if not (values.is_cuda and values.is_contiguous() and cosine.is_contiguous()
            and sine.is_contiguous() and cosine.dtype != torch.float64
            and sine.dtype != torch.float64 and cosine.numel() == sine.numel()
            and values.numel() % cosine.numel() == 0 and values.shape[-1] % 2 == 0):
        return original(values, embedding)
    result = torch.empty_like(values)
    _rotary_kernel[(triton.cdiv(values.numel(), 256),)](
        values, cosine, sine, result, values.numel(), values.shape[-1],
        cosine.numel(), 256, enable_fp_fusion=False)
    return result


@triton.jit
def _euler_kernel(X, F, S, Y, N: tl.constexpr, INDEX: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + index, index < N, 0).to(tl.float32)
    flow = tl.load(F + index, index < N, 0).to(tl.float32)
    sigma, following = tl.load(S + INDEX).to(tl.float32), tl.load(S + INDEX + 1).to(tl.float32)
    delta = (following - sigma).to(tl.float32)
    update = (delta * flow).to(tl.float32)
    tl.store(Y + index, values + update, index < N)


def euler(sample, flow, sigmas, index):
    if not (sample.is_cuda and sample.is_contiguous() and flow.is_contiguous()):
        return sample.float() + (sigmas[index + 1] - sigmas[index]) * flow.float()
    result = torch.empty_like(sample, dtype=torch.float32)
    _euler_kernel[(triton.cdiv(sample.numel(), 256),)](
        sample, flow, sigmas, result, sample.numel(), index, 256, enable_fp_fusion=False)
    return result
