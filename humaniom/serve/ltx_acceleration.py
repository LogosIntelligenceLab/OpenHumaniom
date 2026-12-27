"""Shared CUDA graph capture and replay helpers."""


import torch


def _clone_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        items = [_clone_tree(item) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_clone_tree(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone_tree(item) for key, item in value.items()}
    return value


def _same_signature(target, source):
    if isinstance(source, torch.Tensor):
        return (isinstance(target, torch.Tensor) and target.shape == source.shape
                and target.dtype == source.dtype and target.device == source.device)
    if type(target) is not type(source):
        return False
    if isinstance(source, (tuple, list)):
        return len(target) == len(source) and all(
            _same_signature(a, b) for a, b in zip(target, source))
    if isinstance(source, dict):
        return target.keys() == source.keys() and all(
            _same_signature(target[key], source[key]) for key in source)
    return target == source


def _copy_tree(target, source):
    if isinstance(source, torch.Tensor):
        target.copy_(source)
    elif isinstance(source, (tuple, list)):
        for a, b in zip(target, source):
            _copy_tree(a, b)
    elif isinstance(source, dict):
        for key in source:
            _copy_tree(target[key], source[key])


class CudaGraphCall:
    """Replay deterministic blocks; noise and scheduler updates stay eager."""

    def __init__(self, function, device):
        self.function, self.device, self.graph = function, device, None

    def __call__(self, *args, **kwargs):
        if self.graph is None:
            self.static_args, self.static_kwargs = _clone_tree(args), _clone_tree(kwargs)
            with torch.cuda.device(self.device):
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self.function(*self.static_args, **self.static_kwargs)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.result = self.function(*self.static_args, **self.static_kwargs)
                torch.cuda.synchronize(self.device)
        if not (_same_signature(self.static_args, args)
                and _same_signature(self.static_kwargs, kwargs)):
            # Different prompt lengths or layouts use the unmodified eager path.
            return self.function(*args, **kwargs)
        _copy_tree(self.static_args, args)
        _copy_tree(self.static_kwargs, kwargs)
        self.graph.replay()
        # A later replay must never mutate outputs retained by the caller.
        return _clone_tree(self.result)
