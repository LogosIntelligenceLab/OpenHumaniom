"""Full-frame deterministic VAE and live-mask Flex inference specialization."""

from contextlib import contextmanager
from functools import lru_cache
import types

import torch


@lru_cache(maxsize=48)
def _flex_runner(signature):
    from torch.nn.attention.flex_attention import flex_attention

    def compute(q, k, v, mask):
        heads, queries = mask.shape[1:3]

        def score_mod(score, batch, head, query, key):
            bias = mask[batch, head if heads > 1 else head * 0,
                        query if queries > 1 else query * 0, key]
            return (torch.where(bias, score, float("-inf"))
                    if mask.dtype == torch.bool else score + bias)

        return flex_attention(q, k, v, score_mod=score_mod)

    return torch.compile(compute, fullgraph=True, dynamic=False)


@torch.library.custom_op("humaniom_unified::masked_flex_attention", mutates_args=())
def masked_flex_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                          mask: torch.Tensor) -> torch.Tensor:
    """Read mask contents on every call, including CUDA graph replays."""
    signature = tuple((str(t.device), t.dtype, tuple(t.shape), tuple(t.stride()))
                      for t in (q, k, v, mask))
    return _flex_runner(signature)(q, k, v, mask).contiguous()


@masked_flex_attention.register_fake
def _fake_masked_flex(q, k, v, mask):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def _mean_convolution(video):
    """Omit only the unused variance row before the canonical channel repeat."""
    owner = video.vae.encoder.conv_out
    conv = owner.conv
    if (not isinstance(conv, torch.nn.Conv3d) or conv.out_channels != 129
            or conv.groups != 1):
        raise ValueError("Mean-only VAE inference requires the reviewed 128+1 posterior convolution")
    slim = torch.nn.Conv3d(conv.in_channels, 128, conv.kernel_size, stride=conv.stride,
                          padding=conv.padding, dilation=conv.dilation,
                          padding_mode=conv.padding_mode, bias=conv.bias is not None,
                          device=conv.weight.device, dtype=conv.weight.dtype)
    slim.weight = torch.nn.Parameter(conv.weight[:128].detach().clone(), requires_grad=False)
    if conv.bias is not None:
        slim.bias = torch.nn.Parameter(conv.bias[:128].detach().clone(), requires_grad=False)
    original = slim.forward

    def padded_mean(values):
        mean = original(values)
        return torch.cat([mean, torch.zeros_like(mean[:, :1])], dim=1)

    slim.forward = padded_mean
    slim.eval()
    owner.conv = slim


class UnifiedVaeFlex:
    """Install the measured VAE/Flex combination on one evaluation policy."""

    def __init__(self, model, *, frames_per_camera=17):
        from humaniom.models.families.ltx.components.transformer import LTXAttention

        if model.training or torch.is_grad_enabled():
            raise ValueError("VAE/Flex specialization requires gradient-free evaluation")
        if frames_per_camera not in (1, 17):
            raise ValueError("VAE/Flex requires one current frame or the full seventeen-frame input")
        self.frames_per_camera = frames_per_camera
        _mean_convolution(model.generator.video_model)
        self.attention_modules = 0
        for module in model.generator.modules():
            if not isinstance(module, LTXAttention):
                continue
            original = module.attend

            def attend(owner, q, k, v, *, attention_mask=None, _original=original):
                if attention_mask is None:
                    return _original(q, k, v, attention_mask=None)
                query = q.unflatten(2, (owner.heads, owner.head_dim)).transpose(1, 2)
                key = k.unflatten(2, (owner.heads, owner.head_dim)).transpose(1, 2)
                value = v.unflatten(2, (owner.heads, owner.head_dim)).transpose(1, 2)
                if attention_mask.ndim == 3:
                    attention_mask = attention_mask.unsqueeze(1)
                output = masked_flex_attention(query, key, value, attention_mask)
                output = output.transpose(1, 2).flatten(2, 3).to(query.dtype)
                return owner.to_out[1](owner.to_out[0](output))

            module.attend = types.MethodType(attend, module)
            self.attention_modules += 1

    @contextmanager
    def request(self):
        """Scope cuDNN tactic search and restore process settings on exit."""
        from humaniom.serve.unified_sampler_graph import _PATCH_LOCK

        with _PATCH_LOCK:
            previous = torch.backends.cudnn.benchmark, torch.backends.cudnn.benchmark_limit
            try:
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.benchmark_limit = 0
                yield
            finally:
                torch.backends.cudnn.benchmark, torch.backends.cudnn.benchmark_limit = previous

    def status(self):
        return {"vae_cudnn": True, "vae_mean_channels": 128, "vae_unused_variance_omitted": True,
                "flex_masked": True, "attention_modules": self.attention_modules,
                "gelu_epilogue": False, "full_frames_per_camera": self.frames_per_camera}
