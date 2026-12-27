"""Explicit LTX SDPA or FlashAttention2 dispatch with key-padding support."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def require_flash_attention2():
    """Fail before model construction when the requested backend is unavailable."""
    import flash_attn
    import flash_attn_2_cuda  # noqa: F401

    if str(flash_attn.__version__).split(".")[0] != "2":
        raise ImportError("LTX flash_attention_2 requires the FlashAttention2 package")
    return flash_attn.flash_attn_func, flash_attn.flash_attn_varlen_func


def scaled_attention(query, key, value, *, attention_mask=None, backend="sdpa"):
    """Attend [B,H,Q,D] to [B,H,K,D], preserving prefix key-padding gradients."""
    if backend == "sdpa":
        return F.scaled_dot_product_attention(query, key, value,
            attn_mask=attention_mask, dropout_p=0.0, is_causal=False)
    if backend != "flash_attention_2":
        raise ValueError(f"Unsupported LTX attention backend: {backend}")
    if query.device.type != "cuda" or query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("LTX FlashAttention2 requires CUDA fp16 or bf16 tensors")
    flash, varlen = require_flash_attention2()
    q, k, v = [tensor.transpose(1, 2).contiguous() for tensor in (query, key, value)]
    if attention_mask is None:
        return flash(q, k, v, dropout_p=0.0, causal=False).transpose(1, 2)
    mask = attention_mask
    if mask.ndim != 4 or mask.shape[-2] != 1 or mask.shape[-1] != k.shape[1]:
        raise ValueError("LTX FlashAttention2 supports key-padding masks, not query-specific visibility")
    mask = mask.expand(q.shape[0], mask.shape[1], 1, k.shape[1])
    key_mask = mask[:, 0, 0, :]
    if not torch.equal(mask, key_mask[:, None, None, :].expand_as(mask)):
        raise ValueError("LTX FlashAttention2 requires the same key-padding mask for all heads")
    if key_mask.dtype == torch.bool:
        valid = key_mask
    else:
        if not bool(((key_mask == 0) | torch.isneginf(key_mask)).all()):
            raise ValueError("LTX FlashAttention2 masks must contain only zero and negative infinity")
        valid = key_mask == 0
    lengths = valid.sum(dim=-1, dtype=torch.int32)
    if bool((lengths == 0).any()):
        raise ValueError("LTX FlashAttention2 requires at least one valid key per sample")
    batch, queries, heads, dim = q.shape
    cu_query = torch.arange(0, (batch + 1) * queries, queries, device=q.device, dtype=torch.int32)
    cu_key = torch.cat([lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)])
    output = varlen(q.reshape(-1, heads, dim), k[valid], v[valid], cu_query, cu_key,
        queries, k.shape[1], dropout_p=0.0, causal=False)
    return output.reshape(batch, queries, heads, dim).transpose(1, 2)
