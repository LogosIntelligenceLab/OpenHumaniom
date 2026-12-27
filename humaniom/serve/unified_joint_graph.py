"""Serialized deterministic joint-DiT replay, including fresh Unified K/V inputs."""

from dataclasses import fields, is_dataclass

import torch


def single_patch_projection(projection):
    """Evaluate the native one-window patch convolution with FP32 accumulation."""
    kernel = tuple(projection.kernel_size)
    if (projection.groups != 1 or tuple(projection.stride) != kernel
            or tuple(projection.padding) != (0, 0, 0)
            or tuple(projection.dilation) != (1, 1, 1)):
        raise ValueError("Expected the native non-overlapping Qwen patch projection")
    weight = projection.weight.detach().flatten(1).float()
    bias = projection.bias.detach().float() if projection.bias is not None else None

    def forward(values):
        if values.ndim != 5 or tuple(values.shape[2:]) != kernel:
            raise ValueError("Qwen projection requires one convolution window per patch")
        output = torch.nn.functional.linear(values.flatten(1).float(), weight, bias)
        return output.to(values.dtype)[:, :, None, None, None]
    return forward


def _tree(value, tensor):
    if isinstance(value, torch.Tensor):
        return tensor(value)
    if is_dataclass(value):
        return type(value)(**{field.name: _tree(getattr(value, field.name), tensor) for field in fields(value)})
    if isinstance(value, tuple):
        items = [_tree(item, tensor) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_tree(item, tensor) for item in value]
    if isinstance(value, dict):
        return {key: _tree(item, tensor) for key, item in value.items()}
    return value


def _tensors(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if is_dataclass(value):
        children = [getattr(value, field.name) for field in fields(value)]
    elif isinstance(value, dict):
        children = list(value.values())
    elif isinstance(value, (tuple, list)):
        children = list(value)
    else:
        return []
    return [tensor for child in children for tensor in _tensors(child)]


def _signature(value):
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), str(value.dtype), str(value.device))
    if is_dataclass(value):
        return (type(value).__name__, tuple((field.name, _signature(getattr(value, field.name)))
                                           for field in fields(value)))
    if isinstance(value, dict):
        return tuple((key, _signature(item)) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_signature(item) for item in value)
    return value


class UnifiedJointGraph:
    """Copy every tensor input on each call; no prior-request reasoner cache."""

    def __init__(self, runner):
        self.runner = runner
        self.graphs = {}

    def __call__(self, *args, **kwargs):
        current = (args, kwargs)
        signature = repr(_signature(current))
        if signature not in self.graphs:
            static = _tree(current, lambda tensor: tensor.clone())
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.runner(*static[0], **static[1])
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = self.runner(*static[0], **static[1])
            self.graphs[signature] = (graph, static, output)
        graph, static, output = self.graphs[signature]
        for target, source in zip(_tensors(static), _tensors(current), strict=True):
            target.copy_(source)
        graph.replay()
        return output
