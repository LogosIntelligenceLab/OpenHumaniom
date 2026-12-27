"""Strict full-component Unified model-only initialization."""

from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import torch

from humaniom.models.checkpointing.weights import checkpoint_weight_files, open_safetensors_checkpoint
from humaniom.models.families.ltx.checkpointing.warm_start import load_checkpoint_tensors


def configure_robot_embedding(values: dict, identity: str) -> None:
    """Set the native policy identity on the generator."""
    generator = values["generator_config"]
    for config in (values, generator):
        for key in ("robot_identity", "robot_embed_enabled"):
            config.pop(key, None)
    generator.update(robot_embed_enabled=True, robot_identity=identity)


def _reset_keys(model, entries):
    """Expand module prefixes and parameter names into reset keys."""
    if not entries:
        return set()
    modules = dict(model.named_modules())
    names = set()
    for entry in entries:
        if entry.endswith("."):
            module = modules.get(entry[:-1])
            if module is not None:
                names.update(entry + key for key in module.state_dict())
        else:
            names.add(entry)
    return names.intersection(model.state_dict())


def _validate_tensor(name, value, expected, dtype):
    if value.shape != expected.shape:
        raise ValueError(f"Unified weight missing or incompatible: {name}")
    if expected.is_floating_point():
        if value.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError(f"Invalid Unified dtype for {name}: {value.dtype}")
        # Bound scratch memory even for the full Reasoner embedding table.
        for part in value.reshape(-1).split(1 << 22):
            if not torch.isfinite(part.to(dtype)).all():
                raise ValueError(f"Non-finite Unified weight: {name}")
    elif value.dtype != expected.dtype:
        raise ValueError(f"Invalid Unified dtype for {name}: {value.dtype}")


def load_full_checkpoint(model, checkpoint, *, reset_prefixes=(), source_names=None,
                         source_config=None, check_only=False, identical=()):
    """Check the complete source schema before restoring the selected target tensors."""
    schema = model
    if source_config is not None:
        from humaniom.models.families.unified.modeling_unified import UnifiedQwen35LTXMoEModel

        with torch.random.fork_rng(devices=[]), torch.device("meta"):
            schema = UnifiedQwen35LTXMoEModel(source_config)
    expected, target = schema.state_dict(), model.state_dict()
    reset = _reset_keys(model, reset_prefixes)
    discard = _reset_keys(schema, reset_prefixes)
    source_names = source_names or {}
    if not source_names.keys() <= target.keys() - reset or not set(source_names.values()) <= expected.keys():
        raise ValueError("Invalid projection remapping target")
    aliases = {}
    for name, parameter in schema.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    safe = checkpoint_weight_files(Path(checkpoint))[0].name.startswith('model.safetensors')
    reader = open_safetensors_checkpoint(checkpoint) if safe else nullcontext(
        load_checkpoint_tensors(checkpoint, prefixes=("",)))
    with reader as source, torch.no_grad():
        def read(name):
            return source[name].get_tensor(name) if safe else source[name]

        keys = set(source)
        unexpected = keys - expected.keys()
        if unexpected:
            raise ValueError(f"Unexpected Unified weights: {sorted(unexpected)}")
        available = {key: key for key in keys}
        duplicates = list(identical)
        for group in aliases.values():
            present = [name for name in group if name in keys]
            if present:
                for name in group:
                    available[name] = name if name in keys else present[0]
                duplicates.extend((present[0], name) for name in present[1:])
        missing = expected.keys() - available.keys()
        if missing:
            raise ValueError(f"Unified weight missing or incompatible: {sorted(missing)}")
        for left, right in duplicates:
            if left not in keys or right not in keys or not torch.equal(read(left), read(right)):
                raise ValueError(f"Inconsistent shared Unified weights: {left}, {right}")
        mapping = {}
        for name in target:
            if name in reset:
                continue
            original = source_names.get(name, name)
            key = available.get(original, original)
            if key not in expected or expected[key].shape != target[name].shape:
                raise ValueError(f"Unified weight missing or incompatible: {name}")
            mapping[name] = key
        ignored = keys - set(mapping.values())
        if ignored - discard:
            raise ValueError(f"Unmapped Unified weights: {sorted(ignored - discard)}")
        dtypes = {key: target[name].dtype for name, key in mapping.items()}
        for key in source:
            _validate_tensor(key, read(key), expected[key], dtypes.get(key, expected[key].dtype))
        if not check_only:
            for name, key in mapping.items():
                target[name].copy_(read(key))
    return {
        "mode": "validation" if check_only else "unified_model_only_warm_start",
        "checkpoint": str(checkpoint), "optimizer_restored": False,
        "loaded_tensors": 0 if check_only else len(mapping), "validated_tensors": len(keys),
        "restored": sorted(name for name, key in mapping.items() if name == key),
        "remapped": {name: key for name, key in sorted(mapping.items()) if name != key},
        "initialized": sorted(reset), "ignored": sorted(ignored),
    }


def initialize_motion_policy(source, path, *, overrides, identity, dtype, spatial=False,
                             reuse_shared=False, check_only=False):
    """Create the target policy from a validated dual-expert base."""
    from humaniom.contracts.hand_joints import HUMANIOM_ACTION_LAYOUT
    from humaniom.contracts.humaniom_robot_state import validate_robot_clock
    from humaniom.models.families.unified.configuration_unified import UnifiedConfig
    from humaniom.models.families.unified.modeling_unified import UnifiedQwen35LTXMoEModel

    base = source.generator_config
    if (source.model_type != "unified" or base.get("vla_model_variant") != "motion_parallel"
            or base.get("action_dim") != 289 or base.get("robot_identity") is not None
            or base.get("motion_action_layout") != HUMANIOM_ACTION_LAYOUT or base.get("disable_motion_expert") is not False
            or base.get("action_num_layers") != 28 or base.get("transformer_num_layers") != 28
            or base.get("state_dim") != 358 or base.get("state_horizon") != 1
            or base.get("state_input_enabled") is not True or base.get("state_conditioning_mode") != "action_prefix"
            or base.get("dataset_specific_mlp_enabled") or base.get("dataset_mlp_vocab")):
        raise ValueError("Native control transfer requires the dual-expert 289D Humaniom base")
    if spatial and not source.spatial_alignment_config:
        raise ValueError("Spatial supervision requires an alignment head in the base")
    validate_robot_clock(base)
    values = source.to_dict()
    values["generator_config"].update(overrides)
    configure_robot_embedding(values, identity)
    if not spatial:
        values["spatial_alignment_config"] = None
    with torch.device("meta") if check_only else nullcontext():
        model = UnifiedQwen35LTXMoEModel(UnifiedConfig(**values))
        if dtype is not None:
            model.to(dtype=dtype)
    model.verify_component_identity()
    reset = ["generator.robot_embedding.weight"]
    if not spatial:
        reset.append("spatial_alignment_head.")
    remap, identical = {}, []
    if reuse_shared:
        reset.extend(("generator.action_to_token.dataset_fc1.", "generator.action_out_proj.projection.",
                      "generator.state_to_action.0."))
        # A public base carries the same hidden projection in both input branches.
        for part in ("weight", "bias"):
            key = "generator.action_to_token.proj.2." + part
            remap["generator.action_to_token.shared_fc2." + part] = key
            identical.append((key, "generator.motion_to_token.2." + part))
        reset.extend(("generator.action_to_token.proj.0.", "generator.motion_to_token.",
                      "generator.motion_pos_emb", "generator.action_out_proj.manipulation.",
                      "generator.action_out_proj.motion."))
    else:
        reset.extend(("generator.action_to_token.", "generator.motion_to_token.", "generator.motion_pos_emb",
                      "generator.action_out_proj.", "generator.state_conditioner.", "generator.state_to_action.",
                      "generator.state_to_text."))
    report = load_full_checkpoint(model, path, source_config=source, reset_prefixes=tuple(reset),
                                  source_names=remap, identical=identical, check_only=check_only)
    report.update(source_action_dim=base["action_dim"], source_action_layout=base["motion_action_layout"],
                  robot_embedding_reset=True, state_input_reset=True, action_projections_reset=True)
    return model, report


def _initialize_independent_projections(source, path, target, *, dtype, rope_settings, rope_report):
    from humaniom.models.families.ltx.action.motion_layout import motion_partition

    if not target.motion_action_layout or target.disable_motion_expert or target.dataset_mlp_vocab:
        raise ValueError("Native control requires an explicit layout, both experts and independent projections")
    motion_partition(target.action_dim, target.motion_action_layout)
    overrides = {key: getattr(target, key) for key in (
        "action_dim", "state_input_enabled", "state_dim", "future_action_steps", "future_video_num_frames",
        "video_fps", "attention_backend",
        "state_horizon", "video_height", "video_width", "motion_action_layout", "disable_motion_expert",
        "state_conditioning_mode", "dataset_specific_mlp_enabled", "dataset_mlp_vocab",
    )}
    model, report = initialize_motion_policy(source, path, overrides={**overrides, **rope_settings},
                                             identity=target.robot_identity, dtype=dtype)
    report.update(rope_settings=rope_report, mode="motion_native_control_finetune")
    return model, report


def load_unified_model_only_warm_start(path, target_generator_config, *, dtype,
                                      reset_projections,
                                      requested_rope=None, source=None):
    """Build the target structure and restore every non-reset source component."""
    from humaniom.models.families.ltx.configuration_ltx_video_action import LTXVideoActionConfig
    from humaniom.models.families.ltx.checkpointing.projection_reset import (
        PROJECTION_PREFIXES, reset_action_state_projections,
    )
    from humaniom.models.families.ltx.checkpointing.warm_start import _validate_structural_config
    from humaniom.models.families.ltx.checkpointing.position import resolve_rope_settings
    from humaniom.models.families.unified.configuration_unified import UnifiedConfig
    from humaniom.models.families.unified.modeling_unified import UnifiedQwen35LTXMoEModel

    if source is None:
        source = UnifiedConfig.from_pretrained(path, local_files_only=True)
    original = LTXVideoActionConfig.from_dict(source.generator_config)
    target = deepcopy(target_generator_config)
    rope_settings, rope_report = resolve_rope_settings(
        vars(original), requested_rope, action_fps=target.rope_action_fps,
        video_fps=target.video_fps,
    )
    if (target.vla_model_variant == "motion_parallel" and not target.dataset_specific_mlp_enabled
            and target.robot_identity is not None and reset_projections):
        return _initialize_independent_projections(
            source, path, target, dtype=dtype, rope_settings=rope_settings, rope_report=rope_report,
        )
    for name, value in rope_settings.items():
        setattr(target, name, value)
    # These runtime grids can change in model-only continuation, as before.
    comparison = deepcopy(original)
    comparison.future_video_num_frames = target.future_video_num_frames
    comparison.video_fps = target.video_fps
    initialize_state = (not reset_projections and not original.state_input_enabled
                        and target.state_input_enabled)
    state_prefixes = ("state_to_text.", "state_to_action.", "state_conditioner.")
    if initialize_state:
        # An absent state branch has no source weights to preserve. Keep the
        # action projections and every other structural check unchanged.
        for field in ("state_input_enabled", "state_conditioning_mode", "state_dim", "state_horizon"):
            setattr(comparison, field, getattr(target, field))
    _validate_structural_config(comparison, target, reset_projections=reset_projections)
    if original.robot_identity != target.robot_identity:
        raise ValueError("Unified warm-start must preserve the checkpoint robot identity")
    if target.dataset_specific_mlp_enabled and not reset_projections:
        old, new = list(original.dataset_mlp_vocab), list(target.dataset_mlp_vocab)
        if len(set(new)) != len(new) or len(set(old)) != len(old) or not old:
            raise ValueError("Unified dataset expert vocab must be nonempty and unique")
        if new != old:
            raise ValueError("Unified dataset expert vocabulary must preserve source row order")
    values = source.to_dict()
    values['generator_config'] = target.to_dict()
    model = UnifiedQwen35LTXMoEModel(UnifiedConfig(**values))
    if dtype is not None:
        model.to(dtype=dtype)
    skipped = PROJECTION_PREFIXES if reset_projections else state_prefixes if initialize_state else ()
    prefixes = tuple('generator.' + name for name in skipped)
    report = load_full_checkpoint(model, path, source_config=source if prefixes else None, reset_prefixes=prefixes)
    reset = reset_action_state_projections(model.generator) if reset_projections else None
    model.verify_component_identity()
    state_initialization = None
    if initialize_state:
        state_initialization = {
            "source_enabled": False, "target_enabled": True,
            "seed": int(target.action_initialization_seed),
            "initialized_parameters": sorted(name for name in model.state_dict()
                                             if name.startswith(prefixes)),
            "action_projections_preserved": True,
        }
    report.update(reasoner_preserved=True, bridges_preserved=True, projection_reset=reset,
                  state_conditioning_initialization=state_initialization,
                  rope_settings=rope_report)
    model.generator._ltx_base_load_report = {
        "schema": "humaniom.ltx_base_load_report.v1", "load_mode": report["mode"],
        "source_asset": None, "shape_adaptations": [],
        "loaded_tensor_count": sum(not name.startswith(skipped) for name in model.generator.state_dict()),
        "action_initialization": model.generator.action_initialization_manifest(),
    }
    return model, report
