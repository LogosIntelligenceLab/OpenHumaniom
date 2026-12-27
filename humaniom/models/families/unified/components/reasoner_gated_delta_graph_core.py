"""Isolated whole native frozen GatedDelta forward CUDA Graph core.
Never modifies the original tested rule wrapper, module globals or packages.
"""
import collections
import functools
import inspect
import math
import threading
import time


def _strided_span(shape, stride):
    """Conservative non-overlap proof for positive-stride, read-only inputs."""
    if len(shape) != len(stride) or any(n < 0 for n in shape) or any(v < 0
                                                                     for v in stride):
        raise ValueError("Negative/malformed strided input")
    numel = math.prod(shape)
    if numel == 0:
        return 0
    span = 1
    for step, size in sorted((s, n) for n, s in zip(shape, stride) if n > 1):
        if step < span:
            raise ValueError("Input layout may have internal overlap")
        span += (size - 1) * step
    if span > 8 * numel:
        raise ValueError("Input strided storage span exceeds 8x numel")
    return span


def make_wrapper(native,
                 *,
                 max_cache=2,
                 require_exact=True,
                 rtol=1e-5,
                 atol=1e-6,
                 on_event=None,
                 validate_every_replay=False,
                 capture_budget=None):
    """Build a fail-closed wrapper. Building/importing does no CUDA work.

    Captures at most max_cache signatures (no eviction). Unsupported signatures and
    failed candidates use native eagerly. Only successful validated replay counts
    as a graph use; inspect cudagraph_stats/events for fallback and failure counts.
    """
    import torch
    if capture_budget is None:
        capture_budget = {"disabled": False, "events": []}
    if type(validate_every_replay) is not bool:
        raise TypeError("validate_every_replay must be bool")
    if type(max_cache) is not int or max_cache < 1:
        raise ValueError("max_cache must be a positive integer")
    raw = inspect.unwrap(native)
    signature = inspect.signature(raw)
    # The adapter binds the layer before handing its forward to the graph.
    if not inspect.ismethod(raw) or tuple(signature.parameters)[:3] != (
        "hidden_states", "cache_params", "attention_mask"
    ):
        raise ValueError("Unsupported native GatedDelta forward signature")
    cache, failed = {}, set()
    events = collections.deque(maxlen=256)
    stats = collections.Counter()
    lock = threading.RLock()

    def emit(event, **fields):
        record = dict(event=event, time_unix=time.time(), **fields)
        events.append(record)
        if on_event is not None:
            # Logging must not turn a rejected optimization into an unlogged success.
            on_event(record)

    def precision():
        # New API only: reading legacy allow_tf32 can itself throw in torch 2.9.
        paths = (
            "backends.fp32_precision",
            "backends.cuda.matmul.fp32_precision",
            "backends.cuda.matmul.allow_fp16_reduced_precision_reduction",
            "backends.cuda.matmul.allow_bf16_reduced_precision_reduction",
            "backends.cuda.matmul.allow_fp16_accumulation",
            "backends.cudnn.fp32_precision",
            "backends.cudnn.conv.fp32_precision",
            "backends.cudnn.rnn.fp32_precision",
            "backends.cudnn.benchmark",
            "backends.cudnn.deterministic",
        )
        flags = []
        for path in paths:
            obj = torch
            try:
                for part in path.split("."):
                    obj = getattr(obj, part)
            except AttributeError:
                obj = "unavailable"
            flags.append((path, obj))
        return tuple(flags) + (
            ("cuda_autocast", torch.is_autocast_enabled("cuda")),
            ("cuda_autocast_dtype", str(torch.get_autocast_dtype("cuda"))),
            ("inference_mode", torch.is_inference_mode_enabled()),
            ("deterministic_algorithms", torch.are_deterministic_algorithms_enabled()),
        )

    def tree_key(x, tensors):
        if isinstance(x, torch.Tensor):
            if x.device.type != "cuda" or x.requires_grad or x.layout != torch.strided:
                raise ValueError(
                    "Every tensor must be CUDA, strided, and requires_grad=False")
            tensors.append(x)
            return ("tensor", tuple(x.shape), tuple(x.stride()), str(x.dtype),
                    str(x.device))
        if x is None or type(x) in (bool, int, str):
            return (type(x).__name__, x)
        if type(x) is float and math.isfinite(x):
            return ("float", x)
        if isinstance(x, (tuple, list)):
            return (type(x).__name__, tuple(tree_key(v, tensors) for v in x))
        if isinstance(x, dict) and all(type(k) is str for k in x):
            return ("dict",
                    tuple((k, tree_key(v, tensors)) for k, v in sorted(x.items())))
        raise ValueError("Unsupported non-tensor argument: " + type(x).__name__)

    def clone_inputs(x, memo):
        if isinstance(x, torch.Tensor):
            if id(x) not in memo:
                _strided_span(tuple(x.shape), tuple(x.stride()))
                copied = torch.empty_strided(tuple(x.shape),
                                             tuple(x.stride()),
                                             dtype=x.dtype,
                                             device=x.device)
                copied.copy_(x, non_blocking=True)
                memo[id(x)] = copied
            return memo[id(x)]
        if isinstance(x, tuple):
            return tuple(clone_inputs(v, memo) for v in x)
        if isinstance(x, list):
            return [clone_inputs(v, memo) for v in x]
        if isinstance(x, dict):
            return {k: clone_inputs(v, memo) for k, v in x.items()}
        return x

    def copy_inputs(dst, src):
        if isinstance(src, torch.Tensor):
            dst.copy_(src, non_blocking=True)
        elif isinstance(src, (tuple, list)):
            for d, s in zip(dst, src):
                copy_inputs(d, s)
        elif isinstance(src, dict):
            for k in src:
                copy_inputs(dst[k], src[k])

    def clone_outputs(x):
        # Each caller owns its outputs: subsequent layers cannot overwrite them.
        if isinstance(x, torch.Tensor):
            return x.clone()
        if isinstance(x, tuple):
            return tuple(clone_outputs(v) for v in x)
        if isinstance(x, list):
            return [clone_outputs(v) for v in x]
        if isinstance(x, dict):
            return {k: clone_outputs(v) for k, v in x.items()}
        if x is None or type(x) in (bool, int, float, str):
            return x
        raise ValueError("Unsupported output type " + type(x).__name__)

    def compare(a, b, errors, force_exact=False):
        if isinstance(a, torch.Tensor):
            if not isinstance(b,
                              torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError("Output tensor metadata mismatch")
            if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
                raise ValueError("Nonfinite output")
            exact = torch.equal(a, b)
            if a.numel():
                errors.append(float((a.float() - b.float()).abs().max().item()))
            if not exact and (force_exact or require_exact
                              or not torch.allclose(a, b, rtol=rtol, atol=atol)):
                raise ValueError("Output numerical mismatch; max_abs=" +
                                 str(max(errors or [0.])))
        elif isinstance(a, (tuple, list)):
            if type(a) is not type(b) or len(a) != len(b):
                raise ValueError("Output sequence mismatch")
            for av, bv in zip(a, b):
                compare(av, bv, errors, force_exact=force_exact)
        elif isinstance(a, dict):
            if not isinstance(b, dict) or a.keys() != b.keys():
                raise ValueError("Output mapping mismatch")
            for k in a:
                compare(a[k], b[k], errors, force_exact=force_exact)
        elif a != b:
            raise ValueError("Output scalar mismatch")

    class _NativeOnly(Exception):
        pass

    def build(args, kwargs, flags, device):
        current = torch.cuda.current_stream(device)
        static_args, static_kwargs = clone_inputs((args, kwargs), {})
        cpu_rng = torch.random.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state(device).clone()

        def invariants():
            if precision() != flags:
                raise ValueError("Precision/autocast flags changed")
            if not torch.equal(cpu_rng, torch.random.get_rng_state()):
                raise ValueError("CPU RNG state changed")
            if not torch.equal(cuda_rng, torch.cuda.get_rng_state(device)):
                raise ValueError("CUDA RNG state changed")

        expected = native(*args, **kwargs)
        invariants()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                raw(*static_args, **static_kwargs)
        stream.synchronize()
        invariants()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="global"):
            captured = raw(*static_args, **static_kwargs)
        current.wait_stream(stream)
        invariants()
        graph.replay()
        current.synchronize()
        invariants()
        errors = []
        try:
            compare(expected, captured, errors, force_exact=validate_every_replay)
        finally:
            stats["max_abs_error"] = max(float(stats.get("max_abs_error", 0.)),
                                         max(errors or [0.]))
        if validate_every_replay:
            stats["checked_replays"] += 1
        result = clone_outputs(captured)
        event = torch.cuda.Event()
        event.record(current)
        emit("capture_validated",
             require_exact=require_exact,
             max_abs_error=max(errors or [0.]),
             rng_unchanged=True,
             precision_unchanged=True)
        return dict(graph=graph,
                    args=static_args,
                    kwargs=static_kwargs,
                    output=captured,
                    precision=flags,
                    last_event=event), result

    @functools.wraps(native)
    def wrapped(*args, **kwargs):
        with lock:
            stats["calls"] += 1
            flags = precision()
            key = None
            try:
                if torch.is_grad_enabled():
                    raise ValueError("CUDA Graph rule is restricted to no_grad")
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                # A semantically identical call may use a different positional/
                # keyword spelling. Cache and copy the canonical bound layout.
                args, kwargs = bound.args, bound.kwargs
                if bound.arguments.get("cache_params") is not None:
                    raise ValueError("cache_params must be None")
                extras = bound.arguments.get("kwargs", {})
                if extras.get("use_cache", False) not in (False, None):
                    raise ValueError("use_cache must be False")
                tensors = []
                key = (tree_key(dict(bound.arguments), tensors), flags)
                if not tensors or len({str(t.device) for t in tensors}) != 1:
                    raise ValueError("All input tensors must share one CUDA device")
                if key in failed:
                    stats["rejected_key_fallbacks"] += 1
                    raise _NativeOnly()
                entry = cache.get(key)
                reserved_mib = torch.cuda.memory_reserved(tensors[0].device) / 2**20
                free_mib = torch.cuda.mem_get_info(tensors[0].device)[0] / 2**20
                if reserved_mib > 44800 or free_mib < 2048:
                    capture_budget["disabled"] = True
                    event = dict(reserved_mib=reserved_mib,
                                 free_mib=free_mib,
                                 reason="whole-module pre-execution memory budget")
                    capture_budget["events"].append(event)
                    stats["memory_budget_fallbacks"] += 1
                    emit("memory_budget_fallback", **event)
                    if entry is not None:
                        entry["last_event"].synchronize()
                        entry["graph"].reset()
                        cache.pop(key, None)
                        del entry
                    failed.add(key)
                    raise _NativeOnly()
                if entry is None:
                    if len(cache) >= max_cache:
                        stats["cache_limit_fallbacks"] += 1
                        raise _NativeOnly()
                    if capture_budget["disabled"]:
                        stats["memory_budget_disabled_fallbacks"] += 1
                        raise _NativeOnly()
                    cold_start = time.perf_counter()
                    try:
                        entry, result = build(args, kwargs, flags, tensors[0].device)
                    finally:
                        stats["coldseconds"] += time.perf_counter() - cold_start
                    reserved_mib = torch.cuda.memory_reserved(tensors[0].device) / 2**20
                    free_mib = torch.cuda.mem_get_info(tensors[0].device)[0] / 2**20
                    if reserved_mib > 44800 or free_mib < 2048:
                        capture_budget["disabled"] = True
                        event = dict(
                            reserved_mib=reserved_mib,
                            free_mib=free_mib,
                            reason="whole-module capture exceeds memory budget")
                        capture_budget["events"].append(event)
                        stats["memory_budget_fallbacks"] += 1
                        emit("memory_budget_fallback", **event)
                        failed.add(key)
                        entry["last_event"].synchronize()
                        entry["graph"].reset()
                        del entry, result
                        raise _NativeOnly()
                    cache[key] = entry
                    stats["captures_validated"] += 1
                else:
                    if flags != entry["precision"]:
                        raise ValueError("Precision/autocast cache mismatch")
                    device = tensors[0].device
                    stream = torch.cuda.current_stream(device)
                    stream.wait_event(entry["last_event"])
                    if validate_every_replay:
                        check_cpu_rng = torch.random.get_rng_state().clone()
                        check_cuda_rng = torch.cuda.get_rng_state(device).clone()
                    copy_inputs((entry["args"], entry["kwargs"]), (args, kwargs))
                    entry["graph"].replay()
                    result = clone_outputs(entry["output"])
                    entry["last_event"].record(stream)
                    stats["replays"] += 1
                    if validate_every_replay:
                        errors = []
                        try:
                            # Independent eager execution receives the exact same
                            # current inputs, in the original autocast/no_grad context.
                            reference = native(*args, **kwargs)
                            compare(reference, result, errors, force_exact=True)
                        finally:
                            stats["max_abs_error"] = max(
                                float(stats.get("max_abs_error", 0.)),
                                max(errors or [0.]))
                            if not torch.equal(check_cpu_rng,
                                               torch.random.get_rng_state()):
                                raise ValueError(
                                    "CPU RNG state changed during checked replay")
                            if not torch.equal(check_cuda_rng,
                                               torch.cuda.get_rng_state(device)):
                                raise ValueError(
                                    "CUDA RNG state changed during checked replay")
                        stats["checked_replays"] += 1
                if precision() != flags:
                    raise ValueError("Precision/autocast changed during graph use")
                return result
            except _NativeOnly:
                pass
            except Exception as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError
                              ) or "out of memory" in str(exc).lower():
                    capture_budget["disabled"] = True
                    event = dict(reason="whole-module capture/replay OOM",
                                 error_type=type(exc).__name__)
                    capture_budget["events"].append(event)
                    stats["memory_budget_fallbacks"] += 1
                    emit("memory_budget_fallback", **event)
                if key is not None:
                    failed.add(key)
                    cache.pop(key, None)
                stats["fallbacks"] += 1
                emit("native_fallback",
                     error_type=type(exc).__name__,
                     reason=str(exc),
                     graph_candidate_rejected=True)
                # No altered RNG/precision is silently accepted. A changed global
                # state is a hard error because running eager now would hide it.
                if precision() != flags or "RNG state changed" in str(exc):
                    raise RuntimeError(
                        "Capture changed precision/RNG; refusing silent fallback"
                    ) from exc
            # Leave the exception scope first so a failed capture traceback does
            # not retain graph/private-pool tensors during native OOM fallback.
            # Native errors propagate once; they are never caught and retried.
            return native(*args, **kwargs)

    wrapped.cudagraph_stats = stats
    wrapped.cudagraph_events = events
    wrapped.cudagraph_cache = cache
    wrapped.native_fallback = raw
    wrapped.validate_every_replay = validate_every_replay
    return wrapped
