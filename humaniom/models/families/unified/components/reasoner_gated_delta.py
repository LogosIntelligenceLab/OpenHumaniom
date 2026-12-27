"""Instance-local Qwen GDN execution with native normalization and convolution."""

from importlib import metadata
from inspect import unwrap
from pathlib import Path
import sys
import types


def validate_gated_delta_backend(backend, package_root, *, cuda_graph=False):
    """Reject inactive dependency settings and unqualified graph combinations."""
    if backend not in ("native", "fla_fp32"):
        raise ValueError("reasoner_gated_delta_backend must be native or fla_fp32")
    if package_root is not None and (not isinstance(package_root, str) or not package_root.strip()):
        raise ValueError("reasoner_gated_delta_package_root must be a nonempty path or null")
    if backend == "native" and package_root is not None:
        raise ValueError("A GDN package root requires the fla_fp32 backend")
    if backend == "fla_fp32" and cuda_graph:
        raise ValueError("FLA GDN and native frozen GDN CUDA Graph replay are separate backends")


def _load_fla(package_root):
    root = Path(package_root).expanduser().resolve(strict=True) if package_root is not None else None
    if root is not None:
        if not (root / "fla/__init__.py").is_file():
            raise ValueError("GDN package root must contain the isolated fla package")
        distributions = [d for d in metadata.distributions(path=[str(root)])
                         if d.metadata["Name"].lower().replace("_", "-") == "fla-core"]
        if len(distributions) != 1 or distributions[0].version != "0.6.0":
            raise RuntimeError("The qualified GDN backend requires fla-core==0.6.0")
        sys.path.insert(0, str(root))
    try:
        if root is None:
            try:
                version = metadata.version("fla-core")
            except metadata.PackageNotFoundError as exc:
                raise RuntimeError("fla_fp32 requires fla-core==0.6.0 in the training environment") from exc
            if version != "0.6.0":
                raise RuntimeError("The qualified GDN backend requires fla-core==0.6.0")
        import fla
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        if root is not None and not Path(fla.__file__).resolve().is_relative_to(root):
            raise RuntimeError("A different fla package was already imported")
        return chunk_gated_delta_rule
    finally:
        if root is not None:
            sys.path.remove(str(root))


def install_gated_delta_backend(reasoner, *, backend="native", package_root=None):
    """Install after model construction, retaining live parameters and state keys.

    An isolated dependency may be imported here to avoid HuggingFace selecting
    several fast components during construction. An existing global FLA install
    is supported by restoring only the native norm and convolution execution.
    """
    validate_gated_delta_backend(backend, package_root)
    if backend == "native":
        return {"backend": backend, "modified_layers": 0}
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    from .reasoner_gated_delta_cuda_graph import _copy_outer, _raw_forward

    layers = [m for m in reasoner.modules() if isinstance(m, native.Qwen3_5GatedDeltaNet)]
    if not layers:
        raise ValueError("The FLA backend requires native Qwen3.5 GDN layers")
    forwards = []
    for layer in layers:
        norm = layer.norm
        native_norm = isinstance(norm, native.Qwen3_5RMSNormGated)
        fused_norm = type(norm).__name__ == "FusedRMSNormGated" and type(norm).__module__.startswith("fla.")
        if not (native_norm or fused_norm) or layer.activation != "silu":
            raise ValueError("Unsupported GDN normalization or activation")
        if tuple(norm.weight.shape) != (layer.head_v_dim,) or getattr(norm, "bias", None) is not None:
            raise ValueError("Unsupported GDN norm parameters")
        outer = layer.forward.__func__
        raw = _raw_forward(outer)
        rule = "torch_chunk_gated_delta_rule"
        dispatcher = native.torch_chunk_gated_delta_rule
        if rule not in raw.__code__.co_names or raw.__globals__[rule] not in (dispatcher, unwrap(dispatcher)):
            raise ValueError("Expected the unmodified Qwen3.5 chunk rule")
        forwards.append((outer, raw))
    kernel = _load_fla(package_root)

    def matched(q, k, v, g, beta, *args, use_qk_l2norm_in_kernel=False, **kwargs):
        dtype = q.dtype
        if use_qk_l2norm_in_kernel:
            q = native.l2norm(q, dim=-1, eps=1e-6)
            k = native.l2norm(k, dim=-1, eps=1e-6)
        output, state = kernel(q.float(), k.float(), v.float(), g.float(), beta.float(),
                               *args, use_qk_l2norm_in_kernel=False, **kwargs)
        return output.to(dtype), state

    restored_norms = 0
    for layer, (outer, raw) in zip(layers, forwards):
        # Transformers 5.15 resolves the rule in forward's globals. Bind a private
        # namespace to this layer while preserving the native Accelerate wrapper.
        namespace = dict(
            raw.__globals__,
            torch_chunk_gated_delta_rule=matched,
            torch_recurrent_gated_delta_rule=unwrap(native.torch_recurrent_gated_delta_rule),
            causal_conv1d_fn=unwrap(native.causal_conv1d_fn),
            causal_conv1d_update=unwrap(native.causal_conv1d_update),
        )
        local = types.FunctionType(raw.__code__, namespace, raw.__name__, raw.__defaults__)
        local.__kwdefaults__ = raw.__kwdefaults__
        layer.forward = types.MethodType(_copy_outer(outer, local), layer)
        if not isinstance(layer.norm, native.Qwen3_5RMSNormGated):
            original = layer.norm
            replacement = native.Qwen3_5RMSNormGated(layer.head_v_dim, eps=layer.layer_norm_epsilon)
            replacement.weight = original.weight
            replacement.train(original.training)
            layer.norm = replacement
            restored_norms += 1
    return dict(backend=backend, package="fla-core", version="0.6.0", modified_layers=len(layers),
                restored_native_norms=restored_norms, native_convolution=True,
                normalization="native_l2norm", kernel_inputs="float32", weights="live_parameters")
