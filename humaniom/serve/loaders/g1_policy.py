"""Humaniom G1 image preparation and State44 to Pose48 inference."""

import json
from contextlib import nullcontext

import numpy as np

from humaniom.serve.g1_contract import BACKEND, PROFILES, STATE_LAYOUT
from humaniom.serve.g1_images import task_camera_rgb


def geometry_cameras(profile, geometry):
    """Map saved source identities to runtime views without positional truncation."""
    from humaniom.contracts.unitree_g1_camera import CAMERAS, model_camera_order
    from humaniom.contracts.image_geometry import validate_source_image_geometry

    cameras = [{"source_key": record["source_key"], "output_hw": record["source_hw"]}
               for record in geometry["cameras"]]
    validate_source_image_geometry(geometry, cameras)
    keys = [camera["source_key"] for camera in cameras]
    if model_camera_order(keys) != keys:
        raise ValueError("Half geometry must use the left head and recorded wrists")
    for camera in cameras:
        runtime, slot = CAMERAS[camera["source_key"]]
        camera.update(runtime_key=runtime, slot_id=slot)
    if tuple(camera["runtime_key"] for camera in cameras) != tuple(profile.image_keys):
        raise ValueError("Saved half camera identities differ from the runtime profile")
    return cameras


def prepare_g1_images(obs, profile, geometry=None, *, frames_per_view=17):
    """Share deterministic training geometry with real and warmup observations."""
    import torch
    from humaniom.data.vision.image_geometry import resize_and_pad_frames

    if geometry is None:
        raise ValueError("G1 requires checkpoint image geometry")
    cameras = geometry_cameras(profile, geometry)
    prepared = obs.get('prepared_image_geometry')
    if prepared is not None and prepared != geometry:
        raise ValueError('Prepared pixels differ from checkpoint image geometry')
    frames, ids, images = [], [], []
    for camera in cameras:
        raw = obs[camera["runtime_key"]]
        if prepared is not None:
            from humaniom.serve.g1_images import prepared_camera_rgb
            raw = prepared_camera_rgb(raw, prepared)
            pixels = torch.from_numpy(raw).permute(2, 0, 1)
        else:
            raw = task_camera_rgb(raw, camera)
            pixels = resize_and_pad_frames(
                torch.from_numpy(raw).permute(2, 0, 1), source_hw=camera["output_hw"],
                canvas_hw=geometry["canvas_hw"], scale_denominator=geometry["scale_denominator"],
                scale_numerator=geometry.get("scale_numerator", 1),
            )
        frame = pixels * 2 - 1
        images.append(((frame + 1) * 127.5).clamp(0, 255))
        frames.append(frame[:, None].repeat(1, frames_per_view, 1, 1))
        ids.extend([camera["slot_id"]] * frames_per_view)
    return torch.cat(frames, dim=1)[None], torch.tensor([ids]), images


def load_policy(backend, root, device, spec):
    import torch
    from . import g1_humaniom
    from .g1_native import NativePolicy

    profile = PROFILES[backend]
    if (backend != BACKEND or not spec.get("household_humaniom") or spec.get("household_v7")
            or profile.kind != "pose36" or profile.model_state_dim != 44):
        raise ValueError("Expected the G1 humaniom pose48 and state44 profile")
    mean, std, rtc_support, geometry = g1_humaniom.contract(root, spec)
    model_dimension = len(mean)
    from humaniom.data.state.input import load_state_norm, normalize_state_tensor
    path = "norms/state44_train_only.json"
    state_norm = load_state_norm(str(root / path))
    stats = state_norm["by_robot"]["unitree_g1"]
    if state_norm["meta"]["state_layout"] != STATE_LAYOUT or any(
        len(stats[key]) != profile.model_state_dim for key in ("mean", "std")
    ):
        raise ValueError("Checkpoint State44 normalization differs from training")
    if spec.get("rtc_trained") and rtc_support is None:
        raise ValueError("G1 RTC inference requires a prefix-trained Pose48 checkpoint")
    acceleration = spec.get("acceleration", "cuda_graph")
    compiled_steps = {"compiled_full5_vae_flex": (5,), "compiled_sampler_vae_flex": (2, 3, 4)}
    compiled = acceleration in compiled_steps
    if not compiled and acceleration not in {"none", "cuda_graph"}:
        raise ValueError(f"Unknown G1 acceleration backend: {acceleration}")
    current_frame_vae = spec.get("current_frame_vae", False)
    if type(current_frame_vae) is not bool or (current_frame_vae and not compiled):
        raise ValueError("Current-frame VAE requires the compiled Unified sampler")
    if compiled:
        if torch.device(device).type != "cuda" or spec["denoise_steps"] not in compiled_steps[acceleration]:
            raise ValueError(f"G1 {acceleration} requires Unified CUDA and native steps in {compiled_steps[acceleration]}")
    threads = spec.get("cpu_threads", 1)
    if type(threads) is not int or threads < 1:
        raise ValueError("G1 Unified cpu_threads must be a positive integer")
    torch.set_num_threads(threads)
    generator = json.loads((root / "config.json").read_text())["generator_config"]
    if generator.get("g1_palm_tcp_expert") or spec.get("palm_tcp_expert_runtime"):
        raise ValueError("G1 humaniom does not use a separate palm TCP expert")
    from humaniom.models.families.unified.variants.qwen3_5_ltx_moe.model import UnifiedQwen35LTXMoEModel
    from humaniom.models.families.unified.processing_unified import load_unified_processor
    model_cls = UnifiedQwen35LTXMoEModel
    processor = load_unified_processor(root, local_files_only=True)
    config = model_cls.config_class.from_pretrained(root, local_files_only=True)
    generator_config = config.generator_config
    for key in ("compile_vae_encode", "compile_dit", "transformer_gradient_checkpointing"):
        if isinstance(generator_config, dict):
            generator_config[key] = False
        else:
            setattr(generator_config, key, False)
    torch.manual_seed(0)
    model, info = model_cls.from_pretrained(
        root, config=config, local_files_only=True, torch_dtype=torch.bfloat16,
        output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"G1 Humaniom checkpoint did not load exactly: {info}")
    if (tuple(model.generator.manipulation_indices) != tuple(range(22, 48))
            or tuple(model.generator.motion_indices) != tuple(range(22))):
        raise ValueError("humaniom G1 expert assignment mismatch")
    model.reasoner.set_attn_implementation("sdpa")
    model = model.to(device).eval()
    if str(device).startswith("cuda"):
        from humaniom.serve.unified_joint_graph import UnifiedJointGraph
        generator_model = model.generator
        if acceleration == "cuda_graph":
            generator_model._run_joint_dit_blocks = UnifiedJointGraph(generator_model._run_joint_dit_blocks)
        from humaniom.serve.unified_joint_graph import single_patch_projection
        projection = model.reasoner.model.visual.patch_embed.proj
        projection.forward = single_patch_projection(projection)
    execution = None
    if compiled:
        from humaniom.serve.unified_acceleration import UnifiedInferenceAcceleration

        with torch.inference_mode():
            execution = UnifiedInferenceAcceleration(model, device, compile_modules=True,
                current_frame_vae=current_frame_vae,
                channels_last_vae=True, overlap_vision_encoding=True,
                full_sampler_graph=True, vae_flex=True, solver_steps=spec["denoise_steps"],
                reasoner_graph_shapes=spec.get("reasoner_graph_shapes", 1))
    from .g1_stereo_geometry import load_stereo_geometry
    stereo_geometry = load_stereo_geometry(root, mode=config.geometry_mode, device=device)
    dtype = next(model.parameters()).dtype
    rng = [None]

    def reset():
        rng[0] = torch.Generator(device=device).manual_seed(0)
        if stereo_geometry is not None:
            stereo_geometry.reset()

    @torch.inference_mode()
    def predict(obs, rtc):
        prefix = None
        if rtc is not None:
            from humaniom.runtime.rtc import rtc_request
            prefix = rtc_request(rtc, profile.horizon, rtc_support,
                                 action_dim=profile.dimension)["prefix"]
        geometry_kwargs = stereo_geometry.tensors(obs, device=device) if stereo_geometry is not None else {}
        compact = execution is not None
        video, view_ids, resized = prepare_g1_images(obs, profile, geometry,
            frames_per_view=1 if compact else 17)
        video = video.to(device=device, dtype=dtype)
        view_ids = view_ids.to(device=device)
        if compact:
            # Transfer each current view once; expand identical placeholders on
            # CUDA. The model still receives the original17 frames per view.
            video = video.repeat_interleave(17, dim=2)
            view_ids = view_ids.repeat_interleave(17, dim=1)
        state = torch.as_tensor(obs.get("model_state", obs["state"]))[None, None]
        state_mask = torch.as_tensor(obs.get("model_state_mask", np.ones(profile.model_state_dim, bool)))[None, None]
        if state_norm is not None:
            state = normalize_state_tensor(state, state_mask, state_norm, robot_name="unitree_g1")
        kwargs = dict(
            video_values=video,
            video_view_indices=view_ids,
            robot_names=["unitree_g1"],
            action_dim_mask=torch.ones((1, model_dimension), dtype=torch.bool, device=device),
            state=state.to(device),
            state_dim_mask=state_mask.to(device),
            state_token_mask=torch.ones((1, 1), dtype=torch.bool, device=device),
            has_state=torch.ones(1, dtype=torch.bool, device=device),
            num_inference_steps=spec["denoise_steps"], generator=rng[0],
            return_predicted_video=False,
        )
        kwargs.update(geometry_kwargs)
        if prefix is not None:
            kwargs["committed_action_prefix"] = torch.as_tensor(
                (prefix - mean) / (std + 1e-8), device=device, dtype=dtype)[None]
            kwargs["committed_action_prefix_lengths"] = torch.tensor([len(prefix)], device=device)
        kwargs.update(dataset_mlp_names=["G1"], action_fps=30., video_fps=10.)
        inputs = g1_humaniom.reasoner_inputs(processor, obs["prompt"], resized)
        kwargs.update({f"reasoner_{key}": value.to(device) for key, value in inputs.items()
                       if key in ("input_ids", "attention_mask", "pixel_values",
                                  "image_grid_thw", "mm_token_type_ids", "position_ids")})
        if execution is not None:
            # Match the generator's native FP32 boundary before overlap prefetch.
            kwargs["video_values"] = kwargs["video_values"].to(dtype=torch.float32)
        with execution.request() if execution is not None else nullcontext():
            output = model.generate_actions(**kwargs).action_values.detach().float().cpu().numpy()
        if output.shape != (1, profile.horizon, model_dimension):
            raise ValueError(f"Unexpected native G1 Humaniom output shape: {output.shape}")
        actions = output[0] * std + mean
        if not np.isfinite(actions).all():
            raise ValueError("G1 Humaniom generated nonfinite physical actions")
        from humaniom.data.action.unitree_g1_pose import reference_body_and_hands
        body,hands = reference_body_and_hands(actions[:, :profile.dimension])
        actions = np.concatenate((body,hands),axis=1)
        if prefix is not None:
            # Denormalization and quaternion normalization cannot change commitments.
            actions[:len(prefix)] = prefix
        return actions

    reset()
    policy = NativePolicy(backend, predict, reset)
    policy.image_geometry = geometry
    policy.acceleration = execution
    policy.rtc_support = rtc_support
    policy.stereo_geometry = stereo_geometry
    return policy
