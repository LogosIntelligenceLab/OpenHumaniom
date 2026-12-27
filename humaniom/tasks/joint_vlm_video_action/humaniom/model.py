import json

from humaniom.models.registry import get_model_provider
from humaniom.tasks.registry import get_task_plugin


def base_training_values(checkpoint, recipe):
    """Read architecture fields from the base model configuration."""
    config = json.loads((checkpoint / "config.json").read_text())
    generator = config.get("generator_config")
    if (config.get("model_type") != "unified" or config.get("unified_variant") != "qwen3_5_ltx_moe"
            or not isinstance(generator, dict) or generator.get("vla_model_variant") != "motion_parallel"):
        raise ValueError("Expected a Unified motion-parallel base configuration")
    provider = get_model_provider(config["model_type"])
    variant = config["unified_variant"]
    grid = provider.model_grid_contract({"model": {"variant": variant}})
    fields = (
        "vla_model_variant", "ltx_variant", "transformer_gradient_checkpointing", "concat_view_embedding",
        "max_view_embeddings", "use_cross_view_attention", "video_num_frames", "video_fps",
        "future_video_num_frames", "future_action_steps", "action_hidden_size", "action_num_layers",
        "action_mlp_ratio", "state_input_enabled", "action_pos_emb_max_t",
    )
    missing = set((*fields, "cross_view_attention_layers", "transformer_num_layers", "rope_mode",
                   "state_conditioning_mode", "rope_action_fps", "inference_num_steps")) - generator.keys()
    if missing:
        raise ValueError(f"Missing base generator settings: {sorted(missing)}")
    return {
        **recipe["trainer"],
        **{key: generator[key] for key in fields},
        "model_family": config["model_type"],
        "model_variant": variant,
        "model_grid_contract": grid.to_dict(),
        "data_execution_kind": "paired_joint_batch",
        "ltx_transformer_num_layers": generator["transformer_num_layers"],
        "ltx_rope_mode": generator["rope_mode"],
        "ltx_state_conditioning_mode": generator["state_conditioning_mode"],
        "target_action_fps": generator["rope_action_fps"],
        "cross_view_attention_layers": ",".join(map(str, generator["cross_view_attention_layers"])),
        "eval_video_denoised_steps": generator["inference_num_steps"],
        "spatial_alignment_layers": (config.get("spatial_alignment_config") or {}).get("layers", []),
        "spatial_forcing": {"weight": recipe["spatial_weight"], "teacher": {"kind": recipe["teacher_kind"]}},
    }


def training_values(root, recipe, cpu, *, checkpoint, output=None):
    m = recipe["task"]
    b = recipe["micro"]
    a, s, l, h, w = (recipe[k] for k in ("action", "state", "layout", "height", "width"))
    lo, hi = recipe["rtc"]
    v = base_training_values(checkpoint, recipe)
    output = output or root / "probes" / m
    floor = recipe["min_lr_rate"]
    v.update(
        task_execution_profile=recipe["profile"],
        robot_embed_enabled=True,
        disable_motion_expert=recipe["disable_motion_expert"],
        dataset_specific_mlp_enabled=True,
        eval_strategy="no",
        do_eval=False,
        eval_steps=0,
        output_dir=str(output),
        logging_dir=str(output / "logs"),
        report_to=[],
        seed=42,
        tf32=not cpu,
        bf16=True,
        autocast_bf16_inputs=True,
        fail_on_nonfinite_loss=True,
        remove_unused_columns=False,
        disable_tqdm=True,
        use_cpu=cpu,
        deepspeed=None if cpu else dict(recipe["deepspeed"], zero_allow_untested_optimizer=True),
        max_steps=recipe["steps"],
        save_strategy=recipe["save_strategy"],
        save_steps=recipe["save_steps"],
        save_total_limit=recipe["save_total_limit"],
        checkpoint_publication=recipe["checkpoint_publication"],
        logging_steps=1,
        dataloader_num_workers=recipe["workers"],
        dataloader_prefetch_factor=1,
        optim="adamw_torch_fused",
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        weight_decay=0.01,
        bridge_learning_rate=recipe["bridge_lr"],
        lr_scheduler_type="cosine_with_min_lr" if floor else "cosine",
        lr_scheduler_kwargs={"min_lr_rate": floor} if floor else {},
        video_noise_beta_alpha=recipe["noise_beta"][0],
        video_noise_beta_beta=recipe["noise_beta"][1],
        shuffle_multiview_order=False,
        compile_vae_encode=False,
        gradient_accumulation_steps=recipe["ga"],
        per_device_train_batch_size=b,
        num_train_epochs=recipe["epochs"],
        rtc_enabled=recipe["rtc_enabled"],
        rtc_min_prefix_steps=lo,
        rtc_max_prefix_steps=hi,
        rtc_prefix_probability=recipe["rtc_probability"],
        learning_rate=recipe["learning_rate"],
        warmup_steps=recipe["warmup"],
    )
    v["spatial_forcing"]["teacher"]["checkpoint"] = recipe["teacher_checkpoint"]
    v["spatial_forcing"]["enabled"] = recipe["spatial_enabled"]
    if recipe["spatial_enabled"] and v["spatial_forcing"]["weight"] != recipe["spatial_weight"]:
        raise ValueError("Spatial loss weight differs from the base projection")
    v.update(max_action_dim=a, max_state_dim=s, action_layout=l, motion_action_layout=l,
             video_height=h, video_width=w)
    return v


def setup(root, recipe, cpu, *, checkpoint, output=None):
    values = training_values(root, recipe, cpu, checkpoint=checkpoint, output=output)
    return get_task_plugin(values["task_name"]).instantiate_training_arguments(values)


def build(checkpoint, recipe, cpu):
    return get_model_provider("unified").build_humaniom_model(checkpoint, recipe, cpu=cpu)
