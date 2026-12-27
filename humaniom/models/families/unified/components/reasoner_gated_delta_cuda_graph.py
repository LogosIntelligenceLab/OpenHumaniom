"""Isolated whole frozen native GatedDelta graphs; never global-patches Qwen."""
import collections, inspect, threading, types, weakref
from .reasoner_gated_delta_graph_core import make_wrapper


def _native_types():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as native
    return native, native.Qwen3_5GatedDeltaNet


def _cell(value):

    def closed():
        return value

    return closed.__closure__[0]


def _copy_outer(fn, replacement):
    names = fn.__code__.co_freevars
    closure = tuple(
        _cell(replacement) if name == 'forward_func' else cell
        for name, cell in zip(names, fn.__closure__))
    result = types.FunctionType(fn.__code__, fn.__globals__, fn.__name__,
                                fn.__defaults__, closure)
    result.__kwdefaults__ = fn.__kwdefaults__
    result.__annotations__ = dict(fn.__annotations__)
    return result


def _raw_forward(fn):
    if not isinstance(fn, types.FunctionType) or set(
            fn.__code__.co_freevars) != {'child_module_names', 'forward_func'}:
        raise ValueError('Unknown native force_accelerate_hooks wrapper')
    cells = dict(zip(fn.__code__.co_freevars, fn.__closure__))
    if cells['child_module_names'].cell_contents != ['conv1d']:
        raise ValueError('Unexpected accelerate hook children')
    raw = cells['forward_func'].cell_contents
    if not isinstance(raw, types.FunctionType) or raw.__code__.co_freevars:
        raise ValueError('Unexpected native inner forward')
    return raw


def _native_delta_forward(raw, native):
    """Pin the PyTorch rules even when Transformers has already discovered FLA."""
    rules = {}

    def device_conv(dispatcher):
        # A globally installed causal-conv1d extension accepts CUDA tensors only.
        cpu = inspect.unwrap(dispatcher)

        def apply(x, *args, **kwargs):
            return (cpu if x.device.type == "cpu" else dispatcher)(x, *args, **kwargs)

        return apply

    for name in ("causal_conv1d_fn", "causal_conv1d_update"):
        if name in raw.__code__.co_names and raw.__globals__[name] is getattr(native, name):
            rules[name] = device_conv(getattr(native, name))
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        if name not in raw.__code__.co_names:
            continue
        dispatcher = getattr(native, name)
        torch_rule = inspect.unwrap(dispatcher)
        current = raw.__globals__[name]
        if current is torch_rule:
            continue
        if current is not dispatcher:
            raise ValueError("Expected the unmodified Qwen3.5 GatedDelta rule")
        rules[name] = torch_rule
    if not rules:
        return raw
    local = types.FunctionType(raw.__code__, {**raw.__globals__, **rules}, raw.__name__, raw.__defaults__)
    local.__kwdefaults__ = raw.__kwdefaults__
    return local


def bind_native_gated_delta(reasoner):
    """Keep kernel selection local to this model, including ordinary AutoModel inference."""
    native, target = _native_types()
    for layer in reasoner.modules():
        if isinstance(layer, target):
            outer = layer.forward.__func__
            raw = _raw_forward(outer)
            local = _native_delta_forward(raw, native)
            if local is not raw:
                layer.forward = types.MethodType(_copy_outer(outer, local), layer)


def _weights(module):
    result = []
    for kind, items in [('parameter', module.named_parameters()),
                        ('buffer', module.named_buffers())]:
        for name, value in items:
            result.append((kind, name, id(value), value.data_ptr(), value._version,
                           tuple(value.shape), tuple(value.stride()), str(value.dtype),
                           str(value.device), value.requires_grad))
    return tuple(result)


def _hooks(module):
    return tuple(
        (name, tuple((key, id(fn)) for key, fn in child._forward_pre_hooks.items()),
         tuple((key, id(fn)) for key, fn in child._forward_hooks.items()),
         tuple((key, id(fn)) for key, fn in child._backward_hooks.items()),
         id(getattr(child, '_hf_hook', None)))
        for name, child in module.named_modules())


def _scalars(module):
    names = ('hidden_size', 'num_v_heads', 'num_k_heads', 'head_k_dim', 'head_v_dim',
             'key_dim', 'value_dim', 'conv_dim', 'conv_kernel_size', 'layer_idx',
             'activation', 'layer_norm_epsilon', 'layer_type')
    result = [(name, getattr(module, name, None)) for name in names]
    norm = getattr(module, 'norm', None)
    result.append(('norm_variance_epsilon', getattr(norm, 'variance_epsilon', None)))
    conv = getattr(module, 'conv1d', None)
    for name in ('kernel_size', 'stride', 'padding', 'dilation', 'groups'):
        result.append(('conv_' + name, getattr(conv, name, None)))
    return tuple(result)


class Runtime:

    def __init__(self, reasoner, native, records, validate):
        self.reasoner = weakref.ref(reasoner)
        self.native = native
        self.native_rule = native.torch_chunk_gated_delta_rule
        self.records = records
        self.validate = validate
        self.enabled = True
        self.lock = threading.RLock()
        self.budget = {'disabled': False, 'events': []}
        self.guards = collections.Counter()

    def guard(self, record, instance, bound):
        import torch
        reasoner = self.reasoner()
        if not self.enabled: return 'disabled'
        if reasoner is None or reasoner.training or instance.training:
            return 'reasoner_not_eval'
        if any(value.requires_grad for value in instance.parameters()):
            return 'module_not_frozen'
        if torch.is_grad_enabled(): return 'grad_enabled'
        if torch.compiler.is_compiling(): return 'outer_compile'
        if not torch.cuda.is_initialized(): return 'cuda_not_initialized'
        if torch.cuda.is_current_stream_capturing(): return 'outer_capture'
        if bound.arguments.get('cache_params') is not None:
            return 'cache_params_present'
        if bound.arguments.get('kwargs', {}).get('use_cache',
                                                 False) not in (None, False):
            return 'use_cache_requested'
        for name, child in instance.named_modules():
            if name and (child._forward_pre_hooks or child._forward_hooks
                         or child._backward_hooks
                         or getattr(child, '_hf_hook', None) is not None):
                return 'unsupported_child_hooks'
        signature = (_weights(instance), _hooks(instance), _scalars(instance))
        if record['fingerprint'] is None: record['fingerprint'] = signature
        elif signature != record['fingerprint']:
            return 'weights_buffers_or_hooks_changed'
        return None

    def dispatch(self, record):
        runtime = self

        def inner(instance, *args, **kwargs):
            with runtime.lock:
                bound = record['signature'].bind(instance, *args, **kwargs)
                bound.apply_defaults()
                reason = runtime.guard(record, instance, bound)
                if reason:
                    runtime.guards[reason] += 1
                    record['guard_fallbacks'][reason] += 1
                    return record['raw'](instance, *args, **kwargs)
                return record['wrapper'](*args, **kwargs)

        return inner

    def disable(self):
        with self.lock:
            self.enabled = False
            for record in self.records:
                module = record['module']
                if module.forward is not record['installed']:
                    raise RuntimeError('Another owner changed forward')
                if record['had_forward']: module.forward = record['original']
                else: delattr(module, 'forward')
            reasoner = self.reasoner()
            if reasoner is not None and getattr(
                    reasoner, '_local_delta_module_cuda_graph_runtime', None) is self:
                delattr(reasoner, '_local_delta_module_cuda_graph_runtime')

    def status(self):
        allstats = collections.Counter()
        events = []
        instances = []
        for record in self.records:
            wrapper = record['wrapper']
            stats = dict(wrapper.cudagraph_stats)
            for key, value in stats.items():
                if key != 'max_abs_error': allstats[key] += value
            instances.append({
                'name': record['name'],
                'calls': int(stats.get('calls', 0)),
                'captures': int(stats.get('captures_validated', 0)),
                'replays': int(stats.get('replays', 0)),
                'checked_replays': int(stats.get('checked_replays', 0)),
                'max_abs_error': float(stats.get('max_abs_error', 0.0)),
                'stats': stats,
                'guard_fallbacks': dict(record['guard_fallbacks'])
            })
            events.extend(
                dict(event, instance=record['name'])
                for event in wrapper.cudagraph_events)
        errors = [
            event for event in events
            if event.get('event') in ('native_fallback', 'memory_budget_fallback')
        ]
        return {
            'installed':
            self.enabled,
            'mode':
            'instance_local_whole_native_delta',
            'instances':
            len(self.records),
            'instance_status':
            instances,
            'calls':
            int(allstats.get('calls', 0)),
            'captures':
            int(allstats.get('captures_validated', 0)),
            'replays':
            int(allstats.get('replays', 0)),
            'checked_replays':
            int(allstats.get('checked_replays', 0)),
            'max_abs_error':
            max([item['max_abs_error'] for item in instances] or [0.0]),
            'validate_every_replay':
            self.validate,
            'errors':
            errors,
            'events':
            events,
            'stats':
            dict(allstats),
            'guard_fallbacks':
            dict(self.guards),
            'memory_budget_disabled':
            self.budget['disabled'],
            'memory_budget_events':
            list(self.budget['events']),
            'precisionguard':
            not any('precision' in event.get('reason', '').lower() for event in errors),
            'module_global_unchanged':
            self.native.torch_chunk_gated_delta_rule is self.native_rule,
            'native_classes_unchanged':
            all(record['module'].__class__.forward is record['class_forward']
                for record in self.records),
            'coldseconds':
            float(allstats.get('coldseconds', 0.0))
        }


def install_on_reasoner(reasoner,
                        *,
                        max_cache=1,
                        require_exact=True,
                        validate_every_replay=False):
    if type(max_cache) is not int or max_cache < 1:
        raise ValueError('max_cache must be a positive integer')
    if not require_exact: raise ValueError('Exact native equivalence is required')
    if reasoner.training or any(value.requires_grad for value in reasoner.parameters()):
        raise ValueError('Reasoner must be frozen and eval')
    if getattr(reasoner, '_local_delta_module_cuda_graph_runtime', None) is not None:
        raise ValueError('Already installed')
    native, target = _native_types()
    if hasattr(native.torch_chunk_gated_delta_rule, 'cudagraph_stats'):
        raise ValueError('Refuse a globally replaced native rule')
    records = []
    for name, module in reasoner.named_modules():
        if not isinstance(module, target): continue
        original = module.forward
        if not isinstance(original,
                          types.MethodType) or original.__self__ is not module:
            raise ValueError('Native bound forward expected')
        raw = _native_delta_forward(_raw_forward(original.__func__), native)
        records.append({
            'name': name,
            'module': module,
            'original': original,
            'raw': raw,
            'signature': inspect.signature(raw),
            'had_forward': 'forward' in module.__dict__,
            'class_forward': module.__class__.forward,
            'fingerprint': None,
            'guard_fallbacks': collections.Counter()
        })
    if not records: raise ValueError('No native GatedDelta modules')
    runtime = Runtime(reasoner, native, records, validate_every_replay)
    for record in records:
        record['wrapper'] = make_wrapper(types.MethodType(record['raw'],
                                                          record['module']),
                                         max_cache=max_cache,
                                         require_exact=True,
                                         validate_every_replay=validate_every_replay,
                                         capture_budget=runtime.budget)
    for record in records:
        outer = _copy_outer(record['original'].__func__, runtime.dispatch(record))
        record['installed'] = types.MethodType(outer, record['module'])
        record['module'].forward = record['installed']
    reasoner._local_delta_module_cuda_graph_runtime = runtime
    return runtime
