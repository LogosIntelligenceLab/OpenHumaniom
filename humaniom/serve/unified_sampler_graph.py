"""Capture the canonical solver without importing experiment code."""

import ast
import builtins
from contextlib import contextmanager
from copy import deepcopy
import functools
import inspect
from threading import RLock
import textwrap
import types

import torch

from humaniom.models.families.ltx.variants.moe import model as model_module
from humaniom.models.families.ltx.components import transformer as transformer_module
from humaniom.models.families.ltx.conditioning.state import encode_state
from humaniom.serve.unified_joint_graph import UnifiedJointGraph, _signature, _tensors


_PATCH_LOCK = RLock()
_SCHEDULES = {"video_scheduler", "action_scheduler", "full_action_scheduler"}


class TensorSchedules(ast.NodeTransformer):
    """Keep the native loop, replacing only scheduler objects with tensor inputs."""

    def __init__(self):
        self.updates = 0

    def visit_Call(self, node):
        if (isinstance(node.func, ast.Attribute) and node.func.attr == "step"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"video_scheduler", "action_scheduler"}):
            if len(node.args) != 3 or node.keywords:
                raise ValueError("Unsupported native Euler step signature")
            self.updates += 1
            return ast.Call(func=ast.Name(id="_serve_euler", ctx=ast.Load()),
                            args=[node.args[2], node.args[0],
                                  ast.Name(id=node.func.value.id + "_sigmas", ctx=ast.Load()),
                                  ast.Name(id="step_index", ctx=ast.Load())], keywords=[])
        return self.generic_visit(node)

    def visit_Attribute(self, node):
        if (isinstance(node.value, ast.Name) and node.value.id in _SCHEDULES
                and node.attr in {"timesteps", "sigmas"}):
            return ast.Name(id=node.value.id + "_" + node.attr, ctx=ast.Load())
        return self.generic_visit(node)


def sampling_functions(original, update):
    """Validate the Euler loop and specialize its video and action updates."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    function = tree.body[0]
    loops = [node for node in function.body if isinstance(node, ast.For)]
    if len(loops) != 1 or "video_scheduler.timesteps" not in ast.unparse(loops[0].iter):
        raise ValueError("Full sampler graph requires the canonical Euler loop")
    loop = loops[0]
    transform = TensorSchedules()
    transformed = transform.visit(deepcopy(loop))
    if transform.updates != 2:
        raise ValueError("Full sampler graph requires both video and action Euler updates")
    reads = {node.id for node in ast.walk(transformed)
             if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    writes = {node.id for node in ast.walk(transformed)
              if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    names = sorted((reads - writes - set(model_module.__dict__) - set(dir(builtins))
                    - {"_serve_euler", "self"}) | {"video_latents", "action_latents"})
    source = ("def _sample(self, " + ", ".join(names) + "):\n"
              + textwrap.indent(ast.unparse(transformed), "    ")
              + "\n    return video_latents, action_latents\n")
    namespace = dict(model_module.__dict__, _serve_euler=update)
    exec(compile(source, "<unified_canonical_five_step_loop>", "exec"), namespace)
    expressions = []
    for name in names:
        value = name
        for owner in _SCHEDULES:
            if name.startswith(owner + "_"):
                value = owner + "." + name[len(owner) + 1:]
                break
        expressions.append(name + "=" + value)
    replacement = ast.parse(
        "video_latents, action_latents = self._serve_full_sampler("
        + ", ".join(expressions) + ")").body[0]
    function.body[function.body.index(loop)] = replacement
    ast.fix_missing_locations(tree)
    exec(compile(tree, "<unified_canonical_generation_boundary>", "exec"), namespace)
    return namespace["_sample"], namespace[function.name]


def inference_function(function, before, after, label):
    """Remove a capture-time scalar read while retaining validation at entry."""
    source = textwrap.dedent(inspect.getsource(function))
    if source.count(before) != 1:
        raise ValueError("Unsupported canonical " + label + " implementation")
    namespace = dict(function.__globals__)
    exec(compile(source.replace(before, after), "<unified_inference_" + label + ">", "exec"), namespace)
    return namespace[function.__name__]


class _ValidationProjection:
    def __init__(self, module):
        self.module = module

    def __getitem__(self, index):
        return self.module[index]

    def __call__(self, features):
        return features


class UnifiedSamplerGraph:
    """Refresh tensor inputs and validate state before each full-solver replay."""

    def __init__(self, acceleration, *, solver_steps=5):
        from humaniom.serve.unified_inference_kernels import euler, rotary

        self.acceleration = acceleration
        if type(solver_steps) is not int or not 1 <= solver_steps <= 8:
            raise ValueError("Compiled sampler steps must be an integer from one through eight")
        self.solver_steps = solver_steps
        self.generator = acceleration.model.generator
        generator = self.generator
        self.rotary = rotary
        self.sample, self.generation = sampling_functions(
            generator._generate_actions_with_prefixes, euler)
        self.motion = None
        if generator.config.vla_model_variant == "motion_parallel":
            from humaniom.serve.unified_motion_sampler import MotionSamplerExecution

            self.motion = MotionSamplerExecution(generator)
        self.embed = (self.motion.embed if self.motion is not None else
                      inference_function(generator._embed_actions.__func__,
                          "if inactive is not None and bool(inactive.any()):", "if inactive is not None:", "embed"))
        self.state_encoder = inference_function(encode_state,
            "if not bool(torch.isfinite(values).all()):",
            "if not torch.cuda.is_current_stream_capturing() and not bool(torch.isfinite(values).all()):",
            "state")
        self.normalize_fps = inference_function(model_module.normalize_sample_fps,
            "if not (torch.isfinite(fps) & (fps > 0)).all():",
            "if not torch.cuda.is_current_stream_capturing() and not (torch.isfinite(fps) & (fps > 0)).all():",
            "fps")
        self.graph = UnifiedJointGraph(self._compute)
        self.retained = {}
        self.coordinates = {}
        self.calls = 0
        self.capture_dit_calls = 0

    def _compute(self, *, _plan_key, **values):
        return self.sample(self.generator, **values)

    def dispatch(self, **values):
        generator = self.generator
        if len(values["video_scheduler_timesteps"]) != self.solver_steps:
            count = 'five' if self.solver_steps == 5 else str(self.solver_steps)
            raise ValueError(f"Full sampler graph requires exactly {count} complete DiT evaluations")
        if generator.state_to_action is not None:
            encode_state(generator, values["action_latents"], _ValidationProjection(generator.state_to_action),
                         state=values.get("state"), state_dim_mask=values.get("state_dim_mask"),
                         state_token_mask=values.get("state_token_mask"),
                         has_state=values.get("has_state"), retain_missing_token=True)
        if self.motion is not None:
            self.motion.validate(values)
        values = dict(values)
        latents = values["video_latents"]
        for name, default in (("video_fps", generator.config.video_fps),
                              ("action_fps", generator.config.rope_action_fps)):
            value = values.get(name)
            values[name] = model_module.normalize_sample_fps(
                default if value is None else value,
                batch_size=int(latents.shape[0]), device=latents.device, name=name)
        metadata = [("strides", [(tuple(tensor.shape), tuple(tensor.stride())) for tensor in _tensors(values)])]
        for name in ("latent_view_indices", "cross_view_latent_indices", "video_fps", "action_fps", "action_dim_mask"):
            item = values.get(name)
            if torch.is_tensor(item):
                item = (str(item.dtype), tuple(item.shape), item.detach().cpu().flatten().tolist())
            metadata.append((name, item))
        current = dict(values, _plan_key=repr(metadata))
        signature = repr(_signature(((), current)))
        if signature not in self.graph.graphs and len(self.graph.graphs) >= 8:
            raise ValueError("Full sampler graph exceeded its bounded layout cache")
        result = self.graph(**current)
        if signature not in self.retained:
            self.retained[signature] = (self.acceleration.constants.copy(),
                                        self.acceleration.layouts.copy(), self.coordinates.copy())
        self.calls += 1
        return tuple(value.clone() for value in result)

    @contextmanager
    def request(self):
        """Scope inference specializations to this serialized policy request."""
        with _PATCH_LOCK:
            saved = []

            def replace(owner, name, value):
                saved.append((owner, name, getattr(owner, name, None), hasattr(owner, name)))
                setattr(owner, name, value)

            original_coordinates = model_module.build_coordinates_from_latent_layout
            original_materialize = model_module._materialize_for_autograd
            original_rotary = transformer_module.apply_rotary_emb

            def coordinates(*args, **kwargs):
                if "value" not in self.coordinates:
                    self.coordinates["value"] = original_coordinates(*args, **kwargs)
                return self.coordinates["value"]

            def joint(*args, **kwargs):
                self.capture_dit_calls += 1
                return self.acceleration.joint.runner(*args, **kwargs)

            self.coordinates.clear()
            try:
                replace(model_module, "_materialize_for_autograd",
                        lambda value: original_materialize(value) if torch.is_grad_enabled() else value)
                replace(model_module, "build_coordinates_from_latent_layout", coordinates)
                replace(model_module, "encode_state", self.state_encoder)
                replace(model_module, "normalize_sample_fps", self.normalize_fps)
                replace(transformer_module, "apply_rotary_emb",
                        lambda values, embedding: self.rotary(values, embedding, original_rotary))
                replace(self.generator, "_embed_actions", types.MethodType(self.embed, self.generator))
                if self.motion is not None:
                    self.motion.patch(replace)
                replace(self.generator, "_run_joint_dit_blocks", joint)
                replace(self.generator, "_serve_full_sampler", self.dispatch)
                replace(self.generator, "_generate_actions_with_prefixes",
                        functools.partial(self.generation, self.generator))
                yield
            finally:
                for owner, name, value, existed in reversed(saved):
                    if existed:
                        setattr(owner, name, value)
                    else:
                        delattr(owner, name)
                self.coordinates.clear()

    def status(self):
        return {"solver_steps": self.solver_steps,
                "complete_dit_evaluations": self.solver_steps,
                "action_dit_evaluations": self.solver_steps,
                "graphs": len(self.graph.graphs), "calls": self.calls,
                "capture_and_warmup_dit_calls": self.capture_dit_calls,
                "cross_step_hidden_cache": False, "motion_experts": self.motion is not None}
