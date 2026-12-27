"""Request-scoped deterministic execution for the native Unified policy."""

from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
from threading import RLock

import torch

from humaniom.models.families.unified.components.reasoner_gated_delta_cuda_graph import (
    install_on_reasoner,
)
from humaniom.serve.unified_joint_graph import UnifiedJointGraph
from humaniom.serve.ltx_acceleration import CudaGraphCall


class _CompactVideoInputs(dict):
    """Keep prepared observations on CPU with one frame per camera."""

    def __init__(self, inputs, repeat_frames):
        super().__init__(inputs)
        self.repeat_frames = repeat_frames


class _VaeEncodingOverlap:
    """Produce one request's VAE condition beside its independent reasoner.

    Both stages retain their original operators, shapes and dtype. An event
    orders consumption, and record_stream protects side-stream allocations.
    Identity checks prevent a different video from using prefetched
    latents. Failure drains the producer before releasing request ownership.
    """

    def __init__(self, acceleration):
        self.acceleration = acceleration
        self.stream = torch.cuda.Stream(device=acceleration.device)
        self.cache = {}
        self.counts = {"prefetches": 0, "hits": 0, "fallbacks": 0}
        model = acceleration.model
        original_generate, original_encode = model.generate_actions, model.generator.encode_video

        def encode(values, indices=None):
            if self.cache:
                current = torch.cuda.current_stream(acceleration.device)
                current.wait_event(self.cache["done"])
                if values is self.cache["values"] and indices is self.cache["indices"]:
                    latents, views = self.cache["encoded"]
                    latents.record_stream(current)
                    if views is not None:
                        views.record_stream(current)
                    self.counts["hits"] += 1
                    return latents, views
            self.counts["fallbacks"] += 1
            return original_encode(values, indices)

        def generate(*args, **kwargs):
            if not acceleration.active:
                return original_generate(*args, **kwargs)
            if self.cache:
                raise RuntimeError("VAE overlap requires a non-nested generation request")
            values = args[0] if args else kwargs["video_values"]
            indices = kwargs.get("video_view_indices")
            self.stream.wait_stream(torch.cuda.current_stream(acceleration.device))
            values.record_stream(self.stream)
            if indices is not None:
                indices.record_stream(self.stream)
            try:
                with torch.cuda.stream(self.stream):
                    encoded = original_encode(values, indices)
                    done = torch.cuda.Event()
                    done.record(self.stream)
                self.cache.update(values=values, indices=indices, encoded=encoded, done=done)
                self.counts["prefetches"] += 1
                return original_generate(*args, **kwargs)
            except BaseException:
                self.stream.synchronize()
                raise
            finally:
                self.cache.clear()

        model.generate_actions = generate
        model.generator.encode_video = encode


class UnifiedInferenceAcceleration:
    """Replay native operators with fresh observations, prefixes, and timesteps.

    The policy serializes inference through ``request``. Cross-view indices are
    read-only during one sampling request; layout plans never survive its exit.
    Noise generation, scheduler state, and RGB decoding remain outside graphs.
    One request has fixed layout, FPS, robot/dataset IDs, and observed state;
    only these invariants may be reused across its denoise steps. Compilation,
    encoder memory layout, and current-frame encoding are explicit options
    with measured floating-point differences. The reasoner uses native PyTorch
    GatedDelta graphs and always consumes the current observation.
    """

    def __init__(self, model, device, *, compile_modules=False, current_frame_vae=False,
                 channels_last_vae=False, overlap_vision_encoding=False, full_sampler_graph=False,
                 vae_flex=False, solver_steps=5,
                 reasoner_graph_shapes=1):
        if not str(device).startswith("cuda"):
            raise ValueError("Unified CUDA Graph execution requires a CUDA device")
        if full_sampler_graph and (not compile_modules or not channels_last_vae):
            raise ValueError("Full sampler graph requires compiled channels-last execution")
        if vae_flex and not full_sampler_graph:
            raise ValueError("VAE/Flex inference requires the full compiled sampler")
        if overlap_vision_encoding and (current_frame_vae or compile_modules) and not full_sampler_graph:
            raise ValueError("VAE overlap requires native full-sequence or full-sampler execution")
        self.model, self.device = model, str(device)
        self.compile_modules, self.current_frame_vae = compile_modules, current_frame_vae
        self.channels_last_vae = channels_last_vae
        self.full_sampler_graph = full_sampler_graph
        self.lock, self.active = RLock(), False
        self.layouts, self.constants = {}, {}
        generator = model.generator
        video = generator.video_model
        self.vae_flex = None
        if vae_flex:
            from humaniom.serve.unified_vae_flex import UnifiedVaeFlex
            with torch.inference_mode():
                self.vae_flex = UnifiedVaeFlex(model, frames_per_camera=1 if current_frame_vae else 17)
        if channels_last_vae:
            torch.nn.utils.convert_conv3d_weight_memory_format(video.vae.encoder, torch.channels_last_3d)
        joint_runner = generator._run_joint_dit_blocks
        vae_runner = video._encode_vae_posterior_parameters
        if compile_modules:
            options = {"triton.cudagraphs": False, "emulate_precision_casts": True,
                       "fallback_random": True}
            joint_runner = torch.compile(joint_runner, fullgraph=True, dynamic=False, options=options)
            vae_runner = torch.compile(vae_runner, fullgraph=True, dynamic=False, options=options)
        self.joint = UnifiedJointGraph(joint_runner)
        self.vae = CudaGraphCall(vae_runner, self.device)
        self.reasoner_graph_shapes = reasoner_graph_shapes
        self.reasoner = install_on_reasoner(model.reasoner, max_cache=reasoner_graph_shapes)
        original_joint = generator._run_joint_dit_blocks
        original_layout = video.get_cross_view_layout_plan

        def joint(*args, **kwargs):
            runner = self.joint if self.active else original_joint
            return runner(*args, **kwargs)

        def layout(indices):
            if not self.active or indices is None:
                return original_layout(indices)
            cached = self.layouts.get(id(indices))
            if cached is None or cached[0] is not indices:
                cached = (indices, original_layout(indices))
                self.layouts[id(indices)] = cached
            return cached[1]

        generator._run_joint_dit_blocks = joint
        video.get_cross_view_layout_plan = layout
        self._cache_method(video.transformer.rope, "forward", "rope")
        self._cache_method(generator, "_robot_condition", "robot")
        self._cache_method(generator, "_dataset_ids", "dataset")
        if generator.state_to_action is not None and not full_sampler_graph:
            self._cache_method(generator.state_to_action, "forward", "state")
        if current_frame_vae:
            original_encode = generator.encode_video

            def encode(values, indices=None):
                if not self.active:
                    return original_encode(values, indices)
                if indices is None or values.shape[0] != 1:
                    raise ValueError("Current-frame VAE requires one multiview inference sample")
                blocks = video._split_view_blocks(indices[0])
                current = torch.cat([values[:, :, start:start + 1] for _, start, _ in blocks])
                encoded = video.encode_video(current)
                latents, rows = [], []
                for index, (view_id, start, end) in enumerate(blocks):
                    count = (end - start - 1) // int(video.vae.temporal_compression_ratio) + 1
                    latents.append(encoded[index:index + 1].expand(-1, -1, count, -1, -1))
                    rows.append(torch.full((1, count), view_id, device=indices.device, dtype=indices.dtype))
                return torch.cat(latents, dim=2), torch.cat(rows, dim=1)

            generator.encode_video = encode
        self.overlap = _VaeEncodingOverlap(self) if overlap_vision_encoding else None
        self.sampler = None
        if full_sampler_graph:
            from humaniom.serve.unified_sampler_graph import UnifiedSamplerGraph
            self.sampler = UnifiedSamplerGraph(self, solver_steps=solver_steps)

    def _cache_method(self, owner, attribute, key):
        """Reuse solver-invariant values only inside one sampling request."""
        original = getattr(owner, attribute)

        def cached(*args, **kwargs):
            # Action RoPE runs inside joint graphs and must use their fresh
            # FPS tensor. Only the video preparation boundary is invariant.
            if not self.active or (key == "rope" and "num_frames" not in kwargs):
                return original(*args, **kwargs)
            if key not in self.constants:
                self.constants[key] = original(*args, **kwargs)
            return self.constants[key]

        setattr(owner, attribute, cached)

    def prepare_inputs(self, processor, observation):
        """Preserve resize/norm semantics and defer repeated placeholders to CUDA.

        Histories and Qwen inputs derived from the generator sequence
        retain the original Processor path. No source Processor is mutated.
        """
        config = processor.generator_processor.processor_config
        if (int(config["video"].get("history_frames", 0)) != 0
                or config.get("reasoner", {}).get("image") is None):
            return processor(observations=[observation], padding=True, return_tensors="pt")
        compact = copy(processor)
        compact.generator_processor = copy(processor.generator_processor)
        compact.generator_processor.processor_config = deepcopy(config)
        frames = int(config["video"].get("future_frames", 1)) + 1
        compact.generator_processor.processor_config["video"]["future_frames"] = 0
        inputs = compact(observations=[observation], padding=True, return_tensors="pt")
        return _CompactVideoInputs(inputs, frames)

    def to_device(self, prepared):
        """Expand byte-identical repeated frames after transferring current RGB."""
        inputs = {key: value.to(self.device) if torch.is_tensor(value) else value
                  for key, value in prepared.items()}
        if isinstance(prepared, _CompactVideoInputs):
            video = inputs["video_values"]
            indices = torch.arange(video.shape[2], device=self.device).repeat_interleave(prepared.repeat_frames)
            inputs["video_values"] = video.index_select(2, indices)
            inputs["video_view_indices"] = inputs["video_view_indices"].index_select(1, indices)
        return inputs

    @contextmanager
    def request(self):
        """Own scratch buffers for one serialized, gradient-free request."""
        with self.lock, torch.inference_mode():
            if self.model.training or self.active:
                raise RuntimeError("Unified acceleration requires a non-nested evaluation request")
            video = self.model.generator.video_model
            previous_vae = video._compiled_vae_encode
            self.layouts.clear()
            self.constants.clear()
            self.active = True
            video._compiled_vae_encode = self.vae
            try:
                with (self.vae_flex.request() if self.vae_flex is not None else nullcontext(),
                      self.sampler.request() if self.sampler is not None else nullcontext()):
                    yield
                if video._compiled_vae_encode is not self.vae:
                    raise RuntimeError("Unified VAE graph fell back; inspect the runtime warning")
            finally:
                video._compiled_vae_encode = previous_vae
                self.layouts.clear()
                self.constants.clear()
                self.active = False

    def status(self):
        """Expose capture, replay, exactness, and native fallback evidence."""
        backend = ("compiled_channels_last" if self.channels_last_vae else "compiled") if self.compile_modules else "cuda_graph_full"
        if self.full_sampler_graph:
            backend = "compiled_channels_last_full_sampler"
        if self.vae_flex is not None:
            backend = ("compiled_full5_vae_flex" if self.sampler.solver_steps == 5
                       else "compiled_sampler_vae_flex")
        return {"backend": backend,
                "current_frame_vae": self.current_frame_vae, "joint_signatures": len(self.joint.graphs),
                "overlap_vision_encoding": self.overlap is not None,
                "overlap_stats": self.overlap.counts if self.overlap is not None else None,
                "sampler": self.sampler.status() if self.sampler is not None else None,
                "vae_flex": self.vae_flex.status() if self.vae_flex is not None else None,
                "vae_captured": self.vae.graph is not None,
                "reasoner_graph_shapes": self.reasoner_graph_shapes,
                "reasoner": self.reasoner.status()}
