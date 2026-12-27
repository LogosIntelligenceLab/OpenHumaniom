from __future__ import annotations

from dataclasses import dataclass, field

from humaniom.models.capabilities.video_action import canonicalize_video_action_semantics
from humaniom.training.config.video_generation import VideoGenerationTrainingConfig, _parse_bool


@dataclass
class VideoActionTrainingConfig(VideoGenerationTrainingConfig):
    fail_on_nonfinite_loss: bool = field(default=False)
    autocast_bf16_inputs: bool = field(
        default=False,
        metadata={"help": "Keep input tensor dtypes until the CUDA BF16 autocast region."},
    )
    spatial_forcing: dict = field(default_factory=dict)
    spatial_alignment_layers: list[int] = field(default_factory=list)
    unified_base_projection: str | None = field(default=None)
    unified_reasoner_pad_token_id: int = field(
        default=248044,
        metadata={"help": "Checkpoint-owned Qwen3.5 padding token id."},
    )
    unified_reasoner_min_pixels: int | None = field(
        default=None,
        metadata={"help": "Optional native Reasoner image minimum; None preserves checkpoint preprocessing."},
    )
    unified_attention_backend: str = field(
        default="flash_attention_2",
        metadata={"help": "Qwen3.5 full-attention backend for Unified-RG."},
    )
    unified_reasoner_gated_delta_cuda_graph: bool = field(
        default=False,
        metadata={"help": "Optional exact native CUDA Graph replay for the frozen Unified reasoner."},
    )
    unified_reasoner_gated_delta_backend: str = field(
        default="native", metadata={"help": "Qwen GDN execution: native or fla_fp32."},
    )
    unified_reasoner_gated_delta_package_root: str | None = field(
        default=None, metadata={"help": "Optional isolated fla-core dependency root, imported after construction."},
    )
    unified_reasoner_single_patch_projection: bool = field(
        default=False,
        metadata={"help": "Use linear arithmetic for frozen Qwen one-window patch projections."},
    )
    unified_reasoner_patch_projection_accumulation: str = field(
        default="float32",
        metadata={"help": "Single-window projection arithmetic: float32 or native input/autocast policy."},
    )
    bridge_learning_rate: float | None = field(
        default=None,
        metadata={"help": "Optional optimizer LR for Unified-RG K/V bridges."},
    )
    model_grid_contract: dict = field(
        default_factory=dict,
        metadata={
            "help": (
                "Resolved family-neutral video grid contract passed to data "
                "planning."
            )
        },
    )
    data_backend: str = field(
        default="auto",
        metadata={
            "help": (
                "Data backend selector: auto, dataset_plan, "
                "indexed_multi_source, or single_source."
            )
        },
    )
    vla_model_variant: str = field(
        default="moe_parallel",
        metadata={
            "help": "Joint video-action model variant supported by the selected family.",
        },
    )
    ltx_gradient_checkpointing_skip_last_layers: int = field(
        default=0,
        metadata={
            "help": "Retain native activations for this many final LTX MoE joint layers."
        },
    )
    motion_action_layout: str | None = field(default=None)
    ltx_state_conditioning_mode: str | None = field(default=None)
    ltx_attention_backend: str | None = field(default=None)
    ltx_rope_mode: str | None = field(
        default=None,
        metadata={"help": "Optional LTX rotary mode; None inherits checkpoint positions."},
    )
    ltx_compile_dit_eager_numerics: bool = field(
        default=False,
        metadata={
            "help": (
                "Preserve eager intermediate casts and RNG lowering only for "
                "this LTX DiT compilation; keep the original BF16/TF32 policy."
            )
        },
    )
    ltx_compile_joint_blocks: bool = field(
        default=False,
        metadata={"help": "Compile repeated LTX MoE/motion blocks inside the eager checkpoint loop."},
    )
    ltx_vae_encoder_channels_last: bool = field(
        default=False,
        metadata={"help": "Store frozen VAE encoder Conv3d weights in channels-last format."},
    )
    mot_detach_video_kv: bool = field(
        default=False,
        metadata={
            "help": (
                "For mot_parallel only, detach video K/V before action attention. "
                "False lets action loss update the video K/V projections."
            )
        },
    )
    disable_motion_expert: bool = field(default=False)
    norm_path: str | None = field(
        default=None,
        metadata={"help": "Path to global action normalization stats json."},
    )
    state_input_enabled: bool = field(
        default=False,
        metadata={"help": "Enable robot state input as state register tokens."},
    )
    state_norm_path: str | None = field(
        default=None,
        metadata={"help": "Path to state normalization stats json."},
    )
    max_state_dim: int = field(
        default=128,
        metadata={"help": "Padded state input dimension."},
    )
    state_horizon: int = field(
        default=1,
        metadata={"help": "Number of state tokens. First version only supports 1."},
    )
    state_anchor: str = field(
        default="current",
        metadata={"help": "State temporal anchor. First version supports current."},
    )
    require_state_input: bool = field(
        default=False,
        metadata={"help": "Require every sample to contain state input when state_input_enabled=True."},
    )
    norm_by_robot: bool = field(
        default=False,
        metadata={"help": "Whether to apply action normalization per robot."},
    )
    ignore_missing_norm: bool = field(
        default=True,
        metadata={
            "help": (
                "If True, va training skips normalization when `norm_path` is unset or the file "
                "does not exist, instead of building stats online."
            )
        },
    )
    norm_auto_compute: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, DatasetPlan training computes a new content-addressed "
                "action norm when the configured artifact is unset, missing, or "
                "incompatible. Existing norm files are never overwritten."
            )
        },
    )
    norm_generated_dir: str | None = field(
        default=None,
        metadata={
            "help": (
                "Internal output directory for content-addressed action norm "
                "artifacts."
            )
        },
    )
    norm_skip_action_semantics_validation: bool = field(
        default=False,
        metadata={
            "help": (
                "Explicitly skip action-semantics compatibility checks for "
                "the configured norm while preserving numeric and interface "
                "validation."
            )
        },
    )
    sparse_history_video_num_frames: int = field(
        default=0,
        metadata={"help": "Number of sparse-history frames per view. This is the primary user-facing history setting."},
    )
    future_video_num_frames: int = field(
        default=11,
        metadata={"help": "Number of future frames per view used as joint generation target."},
    )
    history_action_steps: int = field(
        default=0,
        metadata={"help": "Number of history action steps kept as action-side context."},
    )
    future_action_steps: int = field(
        default=16,
        metadata={"help": "Number of future action steps predicted by the joint model."},
    )
    action_layout: str = field(
        default="extended_hand_162",
        metadata={"help": "Unified action layout name. Default uses the extended 162D hand layout."},
    )
    max_action_dim: int = field(
        default=162,
        metadata={"help": "Action dimension after zero-padding / truncation."},
    )
    target_action_fps: float | None = field(
        default=30.0,
        metadata={"help": "Target action FPS used when assembling action chunks. Defaults to 30.0."},
    )
    action_hidden_size: int = field(
        default=1024,
        metadata={
            "help": (
                "Hidden size of the action branch. In moe_parallel, lightweight projections bridge "
                "the action tokens into the shared video attention space when this differs from the video hidden size."
            )
        },
    )
    action_num_heads: int = field(default=16)
    action_num_layers: int = field(default=6)
    action_mlp_ratio: float = field(
        default=4.0,
        metadata={"help": "Action-branch MLP ratio. Shareonly-style lightweight settings typically use 1.0."},
    )
    action_modulation_rank: int = field(
        default=0,
        metadata={
            "help": (
                "Low-rank bottleneck used by action AdaLN modulation. "
                "Set <=0 to use the legacy dense hidden->3*hidden modulation."
            )
        },
    )
    robot_embed_enabled: bool = field(
        default=False,
        metadata={
            "help": "Condition the action branch on a trainable robot embedding.",
            "aliases": ["--robot-embed-enabled"],
        },
    )
    dataset_specific_mlp_enabled: bool = field(
        default=False,
        metadata={"help": "Enable dataset-specific first-layer state/action projectors and action output head."},
    )
    reset_action_state_projections: bool = field(
        default=False,
        metadata={"help": "Reinitialize complete action input/output and state projections during LTX model-only warm-start."},
    )
    ignore_action_head_mismatched_sizes: bool = field(
        default=False,
        metadata={
            "help": (
                "Allow action-dimension-specific action input/output tensors to be reinitialized when loading "
                "a checkpoint with a different action layout."
            )
        },
    )
    add_joint_in_action: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to inject raw arm joint dimensions into the unified action tensor. "
                "Dexterous hand dimensions are injected by default when the robot supports them. "
                "Enabled by default; pass --no-add-joint-in-action to keep EEF/gripper-only layout."
            ),
            "aliases": ["--add-joint-in-action"],
        },
    )
    action_pos_emb_max_t: int = field(default=128)
    action_noise_multiplier: float = field(
        default=1.0,
        metadata={"help": "Scale action sigma relative to the shared video scheduler."},
    )
    action_sigma_min: float = field(
        default=0.0,
        metadata={"help": "Minimum action diffusion sigma used at inference."},
    )
    action_sigma_max: float = field(
        default=1.0,
        metadata={"help": "Maximum action diffusion sigma used at inference."},
    )
    action_train_sigma_min: float = field(
        default=0.0,
        metadata={"help": "Minimum action sigma sampled during training."},
    )
    action_train_sigma_max: float = field(
        default=1.0,
        metadata={"help": "Maximum action sigma sampled during training."},
    )
    action_sampling_distribution: str = field(
        default="uniform_index",
        metadata={"help": "Action noise sampling distribution: uniform_index or hybrid_log_uniform."},
    )
    action_hybrid_uniform_ratio: float = field(
        default=0.3,
        metadata={"help": "Uniform mixture ratio in hybrid log-normal + uniform action noise sampling."},
    )
    action_hybrid_uniform_lower: float = field(
        default=1.0,
        metadata={"help": "Lower bound of the uniform component in hybrid action noise sampling."},
    )
    action_hybrid_uniform_upper: float = field(
        default=85.0,
        metadata={"help": "Upper bound of the uniform component in hybrid action noise sampling."},
    )
    action_lognormal_mean: float = field(
        default=1.39,
        metadata={"help": "Log-normal mean for hybrid action noise sampling."},
    )
    action_lognormal_std: float = field(
        default=1.2,
        metadata={"help": "Log-normal std for hybrid action noise sampling."},
    )

    share_video_action_timestep: bool = field(
        default=False,
        metadata={"help": "Use a shared diffusion timestep for video and action targets."},
    )
    true_shared_base_sigma: bool = field(
        default=False,
        metadata={"help": "Use a continuous shared base sigma for both video and action, scaling per modality."},
    )
    video_noise_multiplier: float = field(
        default=1.0,
        metadata={"help": "Video sigma scale relative to the shared base sigma when true_shared_base_sigma is enabled."},
    )
    video_high_sigma_ratio: float = field(
        default=0.0,
        metadata={"help": "Optional high-sigma augmentation ratio applied to the video sigma in true_shared_base_sigma mode."},
    )
    action_snr_shift: float = field(
        default=5.0,
        metadata={"help": "Flow-matching shift used for the action branch."},
    )
    video_noise_beta_alpha: float = field(default=0.0)
    video_noise_beta_beta: float = field(default=1.0)
    action_loss_weight: float = field(default=1.0)
    hand_joint_loss_weight: float = field(default=1.0)
    rtc_enabled: bool = field(default=False)
    rtc_prefix_probability: float = field(default=0.6)
    rtc_min_prefix_steps: int = field(default=1)
    rtc_max_prefix_steps: int = field(default=32)
    video_loss_weight: float = field(default=1.0)
    log_action_timestep_buckets: bool = field(
        default=False,
        metadata={
            "help": (
                "Log raw action flow MSE for low-, mid-, and high-noise "
                "timestep buckets. This is diagnostic only and does not change loss."
            )
        },
    )
    sparse_history_fps: float = field(
        default=1.0,
        metadata={"help": "Target FPS used when sampling sparse history from the raw episode stream."},
    )
    sparse_history_simulate_short_history_prob: float = field(
        default=0.05,
        metadata={"help": "Training-only probability of simulating short sparse history by collapsing early history frames."},
    )
    dataloader_num_workers: int = field(default=8)
    dataloader_eval_num_workers: int | None = field(
        default=None,
        metadata={
            "help": "Eval DataLoader worker count. None reuses dataloader_num_workers."
        },
    )
    dataloader_persistent_workers: bool = field(default=True)
    dataloader_prefetch_factor: int = field(default=2)
    dataloader_pin_memory: bool = field(default=True)
    dataloader_fetch_timeout: float = field(
        default=0.0,
        metadata={"help": "DataLoader batch fetch timeout in seconds. 0 disables the PyTorch DataLoader timeout."},
    )
    dataloader_rebuild_warmup_timeout: float = field(
        default=0.0,
        metadata={"help": "Timeout for the first batch after rebuilding DataLoader workers. 0 reuses fetch timeout."},
    )
    dataloader_hard_worker_shutdown: bool = field(default=False)
    dataloader_worker_shutdown_grace_timeout: float = field(default=5.0)
    dataloader_worker_stack_dump: bool = field(default=False)
    dataloader_max_consecutive_rebuild_failures: int = field(default=0)
    dataloader_rank_ready_guard: bool = field(default=False)
    dataloader_rank_ready_guard_max_fetch_retries: int = field(default=1)
    dataloader_rank_ready_guard_max_global_skips: int = field(default=100)
    dataloader_rank_ready_guard_log_every: int = field(default=1)
    dataloader_retain_workers_on_collate_shape_error: bool = field(default=False)
    dataloader_worker_memory_guard: bool = field(default=False)
    dataloader_worker_memory_threshold_pct: float = field(default=99.0)
    dataloader_worker_memory_effective_guard: bool = field(default=False)
    dataloader_async_device_prefetch: bool = field(default=False)
    dataloader_device_prefetch_depth: int = field(default=1)

    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.999)
    adam_epsilon: float = field(default=1e-8)
    action_eval_stride: int = field(
        default=0,
        metadata={"help": "Stride for action eval index sampling. 0 = use future_action_steps. -1 = eval all samples."},
    )
    eval_openloop_strict: bool = field(
        default=False,
        metadata={
            "help": (
                "Raise when eval sample generation or open-loop action evaluation fails. "
                "False keeps the existing warning-only behavior."
            )
        },
    )

    def __post_init__(self):
        self.video_num_frames = 1 + int(self.future_video_num_frames)
        self.dataloader_num_workers = int(self.dataloader_num_workers)
        if self.dataloader_num_workers <= 0:
            self.dataloader_persistent_workers = False
        else:
            self.dataloader_persistent_workers = bool(self.dataloader_persistent_workers)
        if self.dataloader_num_workers <= 1:
            self.dataloader_prefetch_factor = None
        else:
            self.dataloader_prefetch_factor = int(self.dataloader_prefetch_factor)
        super().__post_init__()
        self.future_video_num_frames = int(self.future_video_num_frames)
        self.sparse_history_video_num_frames = int(self.sparse_history_video_num_frames)
        self.history_action_steps = int(self.history_action_steps)
        self.future_action_steps = int(self.future_action_steps)
        self.action_layout = str(self.action_layout or "extended_hand_162")
        self.chunk_size = int(self.history_action_steps) + int(self.future_action_steps)
        self.max_action_dim = int(self.max_action_dim or 162)
        self.action_hidden_size = int(self.action_hidden_size)
        self.action_num_heads = int(self.action_num_heads)
        self.action_num_layers = int(self.action_num_layers)
        self.action_modulation_rank = int(self.action_modulation_rank)
        self.mot_detach_video_kv = _parse_bool(self.mot_detach_video_kv)
        self.disable_motion_expert = _parse_bool(self.disable_motion_expert)
        self.norm_auto_compute = _parse_bool(self.norm_auto_compute)
        self.norm_skip_action_semantics_validation = _parse_bool(
            self.norm_skip_action_semantics_validation
        )
        self.robot_embed_enabled = _parse_bool(self.robot_embed_enabled)
        self.dataset_specific_mlp_enabled = _parse_bool(self.dataset_specific_mlp_enabled)
        self.ignore_action_head_mismatched_sizes = _parse_bool(self.ignore_action_head_mismatched_sizes)
        self.reset_action_state_projections = _parse_bool(self.reset_action_state_projections)
        self.target_action_fps = float(self.target_action_fps) if self.target_action_fps is not None else 30.0
        if self.future_video_num_frames <= 0:
            raise ValueError("future_video_num_frames must be positive.")
        if self.future_action_steps <= 0:
            raise ValueError("future_action_steps must be positive.")
        if self.dataloader_eval_num_workers is not None:
            self.dataloader_eval_num_workers = max(
                0, int(self.dataloader_eval_num_workers)
            )
        self.dataloader_fetch_timeout = max(0.0, float(self.dataloader_fetch_timeout or 0.0))
        self.dataloader_rebuild_warmup_timeout = max(0.0, float(self.dataloader_rebuild_warmup_timeout or 0.0))
        self.dataloader_hard_worker_shutdown = _parse_bool(self.dataloader_hard_worker_shutdown)
        self.dataloader_worker_shutdown_grace_timeout = max(0.0, float(self.dataloader_worker_shutdown_grace_timeout or 0.0))
        self.dataloader_worker_stack_dump = _parse_bool(self.dataloader_worker_stack_dump)
        self.dataloader_max_consecutive_rebuild_failures = max(0, int(self.dataloader_max_consecutive_rebuild_failures or 0))
        self.dataloader_rank_ready_guard = _parse_bool(self.dataloader_rank_ready_guard)
        self.dataloader_rank_ready_guard_max_fetch_retries = max(0, int(self.dataloader_rank_ready_guard_max_fetch_retries))
        self.dataloader_rank_ready_guard_max_global_skips = max(1, int(self.dataloader_rank_ready_guard_max_global_skips))
        self.dataloader_rank_ready_guard_log_every = max(1, int(self.dataloader_rank_ready_guard_log_every))
        self.dataloader_retain_workers_on_collate_shape_error = _parse_bool(self.dataloader_retain_workers_on_collate_shape_error)
        self.dataloader_worker_memory_guard = _parse_bool(self.dataloader_worker_memory_guard)
        self.dataloader_worker_memory_threshold_pct = max(0.0, float(self.dataloader_worker_memory_threshold_pct))
        self.dataloader_worker_memory_effective_guard = _parse_bool(self.dataloader_worker_memory_effective_guard)
        self.dataloader_async_device_prefetch = _parse_bool(self.dataloader_async_device_prefetch)
        self.dataloader_device_prefetch_depth = max(1, int(self.dataloader_device_prefetch_depth))
        self.rtc_enabled = _parse_bool(self.rtc_enabled)
        if self.rtc_enabled:
            if str(self.model_family).strip().lower() != "unified":
                raise ValueError("RTC training currently requires model_family=unified")
            if not 0.0 < float(self.rtc_prefix_probability) <= 1.0:
                raise ValueError("RTC prefix_probability must be in (0, 1]")
            if not 1 <= int(self.rtc_min_prefix_steps) <= int(self.rtc_max_prefix_steps):
                raise ValueError("RTC prefix bounds must satisfy 1 <= min <= max")
        self.log_action_timestep_buckets = _parse_bool(self.log_action_timestep_buckets)
        if self.mot_detach_video_kv and str(self.vla_model_variant).strip().lower() not in {"mot_parallel", "motion_parallel"}:
            raise ValueError(
                "mot_detach_video_kv requires vla_model_variant=mot_parallel or motion_parallel."
            )
        if self.disable_motion_expert and self.vla_model_variant != "motion_parallel":
            raise ValueError("disable_motion_expert requires vla_model_variant=motion_parallel")
        semantics = canonicalize_video_action_semantics(self)
        self.current_video_num_frames = int(semantics["current_video_num_frames"])
        self.sparse_history_video_num_frames = int(semantics["sparse_history_video_num_frames"])
        self.conditioning_video_num_frames = int(semantics["conditioning_video_num_frames"])
        # Keep the inherited field aligned for shared video-conditioning helpers.
        self.num_conditional_frames = int(self.conditioning_video_num_frames)
        self.sparse_history_fps = float(self.sparse_history_fps)
        self.sparse_history_simulate_short_history_prob = float(self.sparse_history_simulate_short_history_prob)
        if self.sparse_history_fps <= 0:
            raise ValueError("sparse_history_fps must be positive.")
        if not 0.0 <= float(self.sparse_history_simulate_short_history_prob) <= 1.0:
            raise ValueError("sparse_history_simulate_short_history_prob must be in [0, 1].")
        self.train_eval_subset_size = int(self.train_eval_subset_size)
        self.action_eval_stride = int(self.action_eval_stride)
        self.eval_openloop_strict = _parse_bool(self.eval_openloop_strict)
