"""Generate standalone Transformers modules from the Unified model source."""

from __future__ import annotations

import ast
import builtins
import json
from collections import defaultdict
from pathlib import Path
import symtable


_ROOT = Path(__file__).resolve().parents[4]
_LTX = "models.families.ltx."
_UNIFIED = "models.families.unified."
_CAP = "models.capabilities."


def _prepare_model_config(root, config, *, base):
    from humaniom.models.capabilities.video_action import validate_checkpoint_fields
    from humaniom.models.families.unified.configuration_unified import (
        UNIFIED_EXECUTION_PROFILE, validate_checkpoint_metadata, validate_unified_settings,
    )
    from .base_configuration import compact_model_config

    validate_checkpoint_metadata(config.get("processor_manifest"), config.get("rtc_training"))
    generator = config.get("generator_config", {})
    validate_checkpoint_fields(config)
    if base:
        validate_checkpoint_fields(generator, generator=True)
    else:
        validate_unified_settings(config, generator, reasoner=config.get("reasoner_config"))
    if config.pop("execution_profile", None) not in (None, UNIFIED_EXECUTION_PROFILE):
        raise ValueError("Unsupported checkpoint setting: execution_profile")
    if base:
        config.pop("checkpoint_local_processor", None)
        _validate_base(root, config, generator)
    compact_model_config(config)
    if config.get("humaniom_inference_profile"):
        config.pop("checkpoint_local_processor", None)


def export_saved_model(root: Path):
    """Materialize the model before its processor or Trainer artifacts are available."""
    from humaniom.contracts.hand_joints import HUMANIOM_ACTION_LAYOUT
    from humaniom.models.checkpointing.portable import write_model_code
    from humaniom.models.registry import get_model_provider_for_config

    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config.get("processor_manifest") == {}:
        config.pop("processor_manifest")
    generator = config["generator_config"]
    base = (generator.get("motion_action_layout") == HUMANIOM_ACTION_LAYOUT
            and not generator.get("robot_embed_enabled") and not generator.get("dataset_specific_mlp_enabled"))
    _prepare_model_config(root, config, base=base)
    spec = get_model_provider_for_config(config).portable_package_spec(config, finetune_base=base)
    write_model_code(root, config, spec)


def prepare_config(root: Path, config: dict, *, base: bool) -> tuple[str, ...]:
    """Validate export settings and return additional files for the model manifest."""
    from humaniom.models.families.unified.configuration_unified import validate_checkpoint_metadata
    from humaniom.models.families.unified.processing_unified import PROCESSOR_MANIFEST

    _prepare_model_config(root, config, base=base)
    processor = root / PROCESSOR_MANIFEST
    manifest = json.loads(processor.read_text(encoding="utf-8"))
    if not manifest:
        raise ValueError("Missing processor manifest")
    validate_checkpoint_metadata(manifest, None)
    return (PROCESSOR_MANIFEST,)


def _validate_base(root, config, generator):
    from humaniom.models.checkpointing.weights import open_safetensors_checkpoint
    from .base_configuration import UnifiedConfig

    for section in (config, generator):
        for key in ("robot_identity", "dataset_mlp_vocab"):
            if section.get(key) is not None and section[key] != []:
                raise ValueError(f"Remove base identity or routing metadata before export: {key}")
            section.pop(key, None)
        if section.pop("robot_embed_enabled", False) or section.pop("dataset_specific_mlp_enabled", False):
            raise ValueError("Disable base identity and dataset projections before export")
    base_modules = {
        "action_blocks", "action_out_proj", "action_pos_emb", "action_t_proj",
        "action_timestep_norm", "action_to_token", "motion_pos_emb", "motion_to_token",
        "state_to_action", "video_model",
    }
    with open_safetensors_checkpoint(root) as tensors:
        for name in tensors:
            if not name.startswith("generator."):
                continue
            module = name.split(".", 2)[1]
            if module not in base_modules or name.startswith((
                "generator.action_to_token.dataset_fc1.", "generator.action_out_proj.projection.",
            )):
                raise ValueError(f"Unsupported base weights: {name}")
    if not generator:
        raise ValueError("Missing base generator_config")
    UnifiedConfig(**config)


def _parts(*, base: bool, profile: str | None, layout: str | None):
    """List sources in definition order. Select only the shared values a model consumes."""
    configuration = {
        "contracts.hand_joints": {"HUMANIOM_ACTION_LAYOUT"},
        _LTX + "action.motion_layout": {"BASE_MOTION_LAYOUT"},
        _LTX + "configuration_ltx_video_action": {"SUPPORTED_VIDEO_FPS", "SUPPORTED_FUTURE_VIDEO_FRAMES"},
        _UNIFIED + "components.kv_bridge": {"BRIDGE_INITIALIZATION"},
        _UNIFIED + "components.layer_map": None,
        _UNIFIED + "checkpointing.base_configuration": {
            "motion_partition", "_require_settings", "compact_model_config", "LTXVideoActionConfig", "UnifiedConfig",
        },
        "models.components.qwen_vl.qwen35_dependency": None,
    } if base else {
        _LTX + "action.motion_layout": {"_PARTITIONS"},
        _LTX + "configuration_ltx_video_action": {"SUPPORTED_VIDEO_FPS", "SUPPORTED_FUTURE_VIDEO_FRAMES"},
        _UNIFIED + "components.kv_bridge": {"BRIDGE_INITIALIZATION"},
        _UNIFIED + "components.layer_map": None,
        _UNIFIED + "checkpointing.policy_configuration": None,
        _UNIFIED + "checkpointing.base_configuration": {"_require_settings", "compact_model_config", "UnifiedConfig"},
        "models.components.qwen_vl.qwen35_dependency": None,
    }
    yield "configuration_humaniom", {
        "contracts.artifacts": {"RTC_TRAINING_SCHEMA"},
        _UNIFIED + "processing_unified": {"PROCESSOR_SCHEMA", "TOOL_INVOCATION_MODE"},
        _CAP + "video_action": {
            "_HF_FIELDS", "_POLICY_FIELDS", "_UNIFIED_FIELDS", "_GENERATOR_FIELDS",
            "validate_checkpoint_fields", "require_rope_settings",
        },
        _UNIFIED + "configuration_unified": {
            "UNIFIED_ARCHITECTURE_MODE", "UNIFIED_EXECUTION_PROFILE",
            "validate_checkpoint_metadata", "validate_unified_settings",
        },
        **configuration,
    }
    yield "modeling_ltx", {
        _LTX + "components.attention": None,
        _LTX + "components.transformer": None,
        _LTX + "backbone.coordinates": None,
        _LTX + "backbone.cross_view": None,
        _LTX + "components.rotary": None,
        _LTX + "components.scheduler": None,
        "models.components.diffusion.rtc": {"rtc_clean_action_timestep"},
        _LTX + "components.rtc": None,
    }
    yield "modeling_ltx_vae", {
        _LTX + "components.vae": None,
        _LTX + "backbone.latent_codec": None,
        _LTX + "backbone.ltx_video_assembly": None,
    }
    yield "modeling_action_expert", {
        _CAP + "spatial_alignment": None,
        _CAP + "video_action_outputs": None,
        _LTX + "video_action.outputs": None,
        _LTX + "action.projections": {"LTXActionTokenMLP", "initialize_partial_identity"} if base else None,
        _LTX + "conditioning.state": None,
        _LTX + "variants.moe.block": None,
        _LTX + "variants.mot.block": None,
        _LTX + "variants.motion.block": None,
        _LTX + "variants.moe.model": None,
        _LTX + "variants.motion.model": {"ManipulationInput", "ExpertOutput", "LTXVideoActionMotionModel"} if base else None,
        _LTX + "modeling_ltx_video_action_moe": None,
        _LTX + "modeling_ltx_video_action_motion": None,
        (_UNIFIED + "checkpointing.base_configuration" if base or layout else _LTX + "factory_ltx_video_action"):
            {"get_ltx_video_action_model_class"},
    }
    processor = {
        _CAP + "video_action": {"validate_processor_config"},
        "contracts.image_geometry": {
            "HALF_CENTER_PAD", "QUARTER_CENTER_PAD", "THREE_EIGHTHS_CENTER_PAD",
            "THREE_QUARTERS_CENTER_PAD", "FIVE_EIGHTHS_CENTER_PAD", "SOURCE_SCALE_POLICIES",
        },
    }
    if not base:
        if not layout:
            processor[_CAP + "acone_actions"] = None
        processor.update({
            "contracts.video_action": {"reasoner_image_keys"},
            _CAP + "video_action": {"validate_observation_fields", "validate_processor_config"},
            _CAP + "action_postprocessing": None,
            _CAP + "processing_video_action": None,
        })
    processor[_UNIFIED + "processing_unified"] = {
        "ACTION_TOKEN", "ACTION_SEED_TEXT", "PROCESSOR_MANIFEST", "PROCESSOR_SCHEMA",
        "TOOL_INVOCATION_MODE", "REASONER_PROCESSOR_DIR", "_ReasonerProcessor", "_processor_inputs",
        "_resize_reasoner_images", "_exact_token_id", "_validate_processor_manifest",
    } if base else None
    yield "processing_humaniom", processor
    model = {
        _CAP + "joint_vlm_video_action": None,
        _UNIFIED + "components.kv_bridge": {
            "UnifiedReasonerKVBridge", "_require_linear", "_copy_repeat_scaled_projection",
        },
        _UNIFIED + "components.geometry": None,
        _UNIFIED + "conditioning.spatial_alignment": None,
        _UNIFIED + "components.reasoner_capture": None,
        _UNIFIED + "components.reasoner_gated_delta_cuda_graph": {
            "_native_types", "_cell", "_copy_outer", "_raw_forward",
            "_native_delta_forward", "bind_native_gated_delta",
        },
    }
    if profile:
        model.update(_profile_parts(profile))
    model[_UNIFIED + "variants.qwen3_5_ltx_moe.model"] = None
    yield "modeling_humaniom", model


def _global_reads(table):
    names = {s.get_name() for s in table.get_symbols() if s.is_global() and s.is_referenced()}
    for child in table.get_children():
        names.update(_global_reads(child))
    return names


def _definition(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        target = node.targets[0] if isinstance(node, ast.Assign) else node.target
        return target.id
    return None


def _profile_entry(node, profile):
    for key, value in zip(node.value.keys, node.value.values):
        if isinstance(key, ast.Constant) and key.value == profile:
            return value
    raise ValueError(f"Missing {profile!r} in {_definition(node)}")


def _profile_parts(profile):
    """Follow only the selected adapter's dependencies through the two registries."""
    modules = ("contracts.humaniom_robot_state", _UNIFIED + "components.humaniom_observation",
               _UNIFIED + "inference")
    parts = {module: set() for module in modules}
    definitions = {}
    for module in modules:
        path = _ROOT.joinpath(*module.split(".")).with_suffix(".py")
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            name = _definition(node)
            if name:
                if name in {"PROFILES", "ROBOT_INPUTS"}:
                    node = _profile_entry(node, profile)
                definitions[name] = module, node
    pending = {"inference_root", "example_observation", "predict"}
    while pending:
        name = pending.pop()
        module, node = definitions.pop(name)
        parts[module].add(name)
        pending.update(n.id for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in definitions)
    return parts


def _select_base_projections(cls, lines, omit):
    """Keep the independent projection branches and their original initialization order."""
    routing = "self.dataset_specific_mlp_enabled"
    for method in cls.body:
        if not isinstance(method, ast.FunctionDef):
            continue
        if method.name in {"_robot_condition", "_dataset_ids", "_embed_shared_dataset_actions",
                           "action_initialization_manifest"}:
            omit(method)
            continue
        for node in ast.walk(method):
            if isinstance(node, ast.Assign):
                target = ast.unparse(node.targets[0])
                if target in {routing, "self.dataset_mlp_vocab", "self._dataset_mlp_name_to_idx",
                              "self.robot_embedding"} or (method.name == "_embed_actions" and target == "robot"):
                    omit(node)
                elif isinstance(node.value, ast.IfExp) and ast.unparse(node.value.test) == routing:
                    omit(node)
                    lines[node.lineno - 1] = " " * node.col_offset + f"{target} = {ast.unparse(node.value.orelse)}\n"
            if not isinstance(node, ast.If):
                continue
            test = ast.unparse(node.test)
            if test == "not " + routing:
                branch = node.body
            elif test in {routing, "bool(self.config.robot_embed_enabled)", "robot is not None"} or (
                isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And)
                and ast.unparse(node.test.values[0]) == routing
            ):
                branch = node.orelse
            else:
                continue
            kept = range(branch[0].lineno - 1, branch[-1].end_lineno) if branch else ()
            for index in range(node.lineno - 1, node.end_lineno):
                lines[index] = lines[index][4:] if index in kept else ""


def _section(module, selected, imports, definitions, *, base, profile, layout):
    """Keep source formatting and license notices while removing project imports."""
    path = _ROOT.joinpath(*module.split(".")).with_suffix(".py")
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)

    def omit(node):
        start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))])
        for index in range(start - 1, node.end_lineno):
            lines[index] = ""

    for node in tree.body:
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            if isinstance(node, ast.Import) or not (node.level or node.module.startswith(("humaniom.", "__future__"))):
                imports.append(node)
            omit(node)
            continue
        if isinstance(node, ast.Expr):
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                omit(node)
                if "Copyright" in value.value:
                    lines[node.lineno - 1] = "".join(
                        ("# " + line).rstrip() + "\n" for line in value.value.strip().splitlines()
                    )
            elif isinstance(value, ast.Call) and getattr(value.func, "attr", "") == "register_for_auto_class":
                omit(node)
            else:
                raise ValueError(f"Unexpected module-level expression in {module}:{node.lineno}")
            continue
        name = _definition(node)
        if name == "__all__" or (selected is not None and name not in selected):
            omit(node)
            continue
        if not name or name in definitions:
            raise ValueError(f"Unsupported or duplicate export in {module}: {name}")
        definitions.add(name)
        if base and name == "_ReasonerProcessor":
            lines[node.lineno - 1] = "class HumaniomProcessor(ProcessorMixin):\n"
        if base and name == "_POLICY_FIELDS":
            omit(node)
            lines[node.lineno - 1] = "_POLICY_FIELDS = frozenset()\n"
        if name == "_PARTITIONS":
            from humaniom.models.families.ltx.action.motion_layout import _PARTITIONS

            partitions = {layout: _PARTITIONS[layout]} if layout else {}
            omit(node)
            lines[node.lineno - 1] = f"_PARTITIONS = {partitions!r}\n"
        if name in {"PROFILES", "ROBOT_INPUTS"}:
            entry = _profile_entry(node, profile)
            omit(node)
            lines[node.lineno - 1] = f"{name} = {{{profile!r}: {ast.unparse(entry)}}}\n"
        if layout and name == "postprocess_checkpoint_actions":
            for statement in node.body:
                if isinstance(statement, ast.If) and any(
                    isinstance(n, ast.Name) and n.id == "decode_acone_ltx_action" for n in ast.walk(statement)
                ):
                    omit(statement)
        if base and name in {"LTXVideoActionMoEModel", "LTXVideoActionMotionModel"}:
            _select_base_projections(node, lines, omit)
        if isinstance(node, ast.ClassDef):
            for member in node.body:
                if _definition(member) == "action_initialization_manifest":
                    omit(member)
                if name == "UnifiedQwen35LTXMoEModel" and _definition(member) == "save_pretrained":
                    # Transformers copies these modules directly when re-saving a standalone model.
                    omit(member)
                    lines[member.lineno - 2] = ""
        if name == "UnifiedQwen35LTXMoEModel" and not profile:
            for method in node.body:
                if _definition(method) in {"example_observation", "inference"}:
                    omit(method)
                if _definition(method) == "from_pretrained":
                    for statement in method.body:
                        if isinstance(statement, ast.If) and any(
                            isinstance(item, ast.ImportFrom) and item.module == "humaniom." + _UNIFIED + "inference"
                            for item in statement.body
                        ):
                            omit(statement)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").startswith("humaniom.")):
            omit(node)
    if selected:
        # Omit comments belonging to excluded top-level definitions.
        last = max(node.end_lineno for node in tree.body if _definition(node) in selected)
        lines = lines[:last]
    section = "".join(lines).strip()
    return section


def _imports(nodes, reads, owners):
    """Combine repeated imports and keep the dependencies of selected definitions."""
    plain = set()
    grouped = defaultdict(set)
    seen = set()
    for node in nodes:
        for alias in node.names:
            local = alias.asname or alias.name.split(".")[0]
            if local not in reads:
                continue
            if isinstance(node, ast.Import) and not alias.asname:
                plain.add("import " + alias.name)
            elif local not in seen:
                if isinstance(node, ast.Import):
                    plain.add("import " + ast.unparse(alias))
                else:
                    grouped[node.module].add(ast.unparse(alias))
                seen.add(local)
    for name in reads & owners.keys():
        grouped["." + owners[name]].add(name)
    lines = ["from __future__ import annotations", "", *sorted(plain)]
    for module in sorted(grouped, key=lambda name: (name.startswith("."), name)):
        prefix = f"from {module} import "
        names = sorted(grouped[module])
        statement = prefix + ", ".join(names)
        if len(statement) > 100:
            statement = prefix + "(\n    " + ",\n    ".join(names) + ",\n)"
        lines.append(statement)
    return "\n".join(lines)


def checkpoint_sources(*, base: bool, profile: str | None, generator: dict) -> dict[str, str]:
    """Build six normal Python modules. Reject unresolved dependencies at save time."""
    owners = {}
    files = {}
    layout = None if base else generator.get("motion_action_layout")
    for target, parts in _parts(base=base, profile=profile, layout=layout):
        imports, definitions = [], set()
        sections = [
            _section(module, names, imports, definitions, base=base, profile=profile, layout=layout)
            for module, names in parts.items()
        ]
        body = "\n\n\n".join(sections)
        symbols = symtable.symtable(body, target, "exec")
        reads = _global_reads(symbols) - definitions
        header = _imports(imports, reads, owners)
        source = f"{header}\n\n\n{body}\n"
        table = symtable.symtable(source, target, "exec")
        bound = {s.get_name() for s in table.get_symbols() if s.is_imported() or s.is_assigned()}
        missing = _global_reads(table) - bound - vars(builtins).keys()
        if missing:
            raise ValueError(f"Unresolved names in {target}: {sorted(missing)}")
        owners.update(dict.fromkeys(definitions, target))
        files[target] = source
    return files
