from __future__ import annotations

import math
from dataclasses import dataclass, field

from transformers import TrainingArguments
from transformers.trainer_utils import IntervalStrategy, SaveStrategy

from humaniom.training.config.training import parse_integer_list


def _parse_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


@dataclass
class VideoGenerationTrainingConfig(TrainingArguments):
    epoch_weight_archive: bool = field(
        default=False, metadata={"help": "Retain completed-epoch model weights independently of checkpoint rotation."}
    )
    checkpoint_publication: str = field(
        default="native",
        metadata={"help": "Checkpoint publication: native Trainer saves or explicit atomic publication."},
    )
    warmup_ratio: float = field(
        default=0.0,
        metadata={
            "help": (
                "Fractional scheduler warmup retained for Transformers 4/5 "
                "TrainingArguments compatibility."
            )
        },
    )
    logging_dir: str = field(
        default="",
        metadata={
            "help": (
                "TensorBoard event directory retained for Transformers 4/5 "
                "TrainingArguments compatibility."
            )
        },
    )
    save_safetensors: bool = field(
        default=False,
        metadata={
            "help": (
                "Use PyTorch bin serialization for project composite "
                "checkpoints. Declared locally because Transformers 5 no "
                "longer exposes this TrainingArguments field."
            )
        },
    )
    model_family: str = field(
        default="unified",
        metadata={"help": "Registered checkpoint-owning model family."},
    )
    model_variant: str = field(default="qwen3_5_ltx_moe")
    task_name: str = field(default="joint_vlm_video_action")
    task_execution_profile: str = field(default="standard")
    data_execution_kind: str = field(default="single_stream")
    sampling_groups: dict[str, list[str]] = field(default_factory=dict)
    # ------------------------- Dataset -------------------------
    data_path: str | None = field(default=None)
    data_paths: list[str] = field(default_factory=list)
    split_json: str | None = field(default=None)
    split_jsons: list[str] = field(default_factory=list, metadata={"nargs": "*"})
    split_apply_tags: list[str] = field(default_factory=list, metadata={"nargs": "*"})
    eval_lerobot_tags: list[str] = field(default_factory=list, metadata={"nargs": "*"})
    eval_only: bool = field(
        default=False,
        metadata={"help": "Build the model and eval dataset, run one evaluation pass, then exit without training."},
    )
    state_mode: str | None = "MEAN_STD"
    lazy_data: bool = True
    vla_transform: str = "none"
    disable_lang: bool = False
    video_backend: str | None = field(
        default=None,
        metadata={"help": "LeRobot video backend override (e.g. torchcodec, pyav). None uses dataset default."},
    )
    torchcodec_decoder_cache_size: int | None = field(
        default=32,
        metadata={
            "help": (
                "Worker-local torchcodec decoder cache size. "
                "None clears the env projection and uses the decoder default."
            )
        },
    )
    chunk_size: int = field(
        default=60,
        metadata={
            "help": (
                "Only kept for LeRobot bottom-layer sample assembly compatibility. "
                "It does not control the video prediction horizon; `video_num_frames` and `video_fps` do."
            )
        },
    )
    clip_anchor_stride: int = field(
        default=1,
        metadata={"help": "Use every N-th base frame index as a clip anchor during training dataset construction."},
    )
    camera_info_path: str | None = field(
        default=None,
        metadata={"help": "Optional camera_info.yaml for global first/third-view id assignment."},
    )
    third_view_id_start: int = field(
        default=0,
        metadata={"help": "Global start id for third-view camera keys from camera_info.yaml."},
    )
    first_view_id_start: int = field(
        default=64,
        metadata={"help": "Global start id for first-view camera keys from camera_info.yaml."},
    )
    unknown_view_id_start: int = field(
        default=128,
        metadata={"help": "Fallback start id for cameras not listed in camera_info.yaml."},
    )
    dataset_video_size_map_path: str | None = field(
        default=None,
        metadata={"help": "Optional JSON/YAML path that maps data yaml to max {height,width}."},
    )
    enable_repo_homogeneous_batch_sampler: bool = field(
        default=False,
        metadata={"help": "If True, each training batch is sampled from a single sub-dataset(repo bucket)."},
    )
    repo_batch_sampler_alpha: float = field(
        default=0.6,
        metadata={"help": "Sampling temperature: probability proportional to (bucket_len ** alpha)."},
    )
    repo_batch_sampler_min_prob: float = field(
        default=0.0,
        metadata={"help": "Optional probability floor per bucket after normalization."},
    )
    indexed_multi_source_mixed_source_batch: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, indexed multi-source batches keep one bucket and target size, "
                "but samples may come from different sources in that bucket."
            )
        },
    )
    lerobot_index_cache_dir: str | None = field(default=None)
    lerobot_index_workers: int = field(default=8)
    lerobot_index_rebuild: bool = field(default=False)
    lerobot_index_route_state_cache_size: int = field(default=8)
    route_catalog_cache_dir: str | None = field(default=None)
    route_catalog_fallback_path: str | None = field(default=None)
    route_catalog_workers: int = field(default=8)
    route_catalog_rebuild: bool = field(default=False)
    # ------------------------- Video -------------------------
    ltx_variant: str = field(default="ltxv_2b")
    ltx_model_root: str | None = field(default=None)
    ltx_checkpoint: str | None = field(default=None)
    ltx_load_pretrained: bool = field(default=True)
    ltx_transformer_num_layers: int = field(default=28)
    ltx_latent_channels: int = field(default=128)
    ltx_vae_decode_timestep: float = field(default=0.05)
    ltx_vae_decode_noise_scale: float = field(default=0.025)
    pretrained_model_name_or_path: str | None = field(
        default=None,
        metadata={"help": "Optional HF checkpoint dir used to warm-start a model via from_pretrained()."},
    )
    freeze_vae: bool = field(
        default=True,
        metadata={"help": "Freeze the VAE and use it only for online latent encode/decode."},
    )
    vae_cast_dtype: str | None = field(
        default="bf16",
        metadata={"help": "Cast frozen VAE to bf16/fp16 for faster encode. Set to 'none' to disable."},
    )
    transformer_cast_dtype: str | None = field(
        default="none",
        metadata={
            "help": (
                "Explicitly cast trainable video modules to bf16/fp16. "
                "Covers the transformer and lightweight trainable heads. Set to 'none' to disable."
            )
        },
    )
    sample_posterior: bool = field(
        default=True,
        metadata={"help": "Sample from VAE posterior during training. If False, use posterior mode."},
    )
    compile_vae_encode: bool = field(
        default=False,
        metadata={"help": "If True, try torch.compile on VAE encode for potential speedup."},
    )
    compile_transformer: bool = field(
        default=False,
        metadata={"help": "If True, try torch.compile on the transformer backbone."},
    )
    transformer_gradient_checkpointing: bool = field(
        default=False,
        metadata={"help": "Enable video transformer gradient checkpointing."},
    )
    latent_io_learning_rate: float | None = field(
        default=None,
        metadata={
            "help": (
                "Optional separate learning rate for video latent IO layers "
                "(transformer.patch_embedding and transformer.proj_out). "
                "If unset, they use the global learning_rate."
            )
        },
    )

    video_height: int = field(default=224)
    video_width: int = field(default=224)
    video_num_frames: int = field(default=21)
    video_fps: float = field(default=10.0)
    multiview_layout: str = field(
        default="tile_horizontal",
        metadata={"help": "Multi-view merge mode: 'time' (concat along time) or 'tile_horizontal' (concat along width)."},
    )
    shuffle_multiview_order: bool = field(default=True)
    use_view_embedding: bool = field(default=True)
    concat_view_embedding: bool = field(
        default=False,
        metadata={"help": "Concatenate learnable per-view channels to the latent input before video patch embedding."},
    )
    view_embedding_dim: int = field(default=16)
    max_view_embeddings: int = field(default=128)
    use_cross_view_attention: bool = field(
        default=False,
        metadata={"help": "Insert explicit cross-view attention after each video transformer block when multiview is concatenated in time."},
    )
    batched_grouped_cross_view_attention: bool = field(
        default=True,
        metadata={"help": "Group compatible cross-view attention calls into larger batches for better runtime efficiency."},
    )
    cross_view_attention_layers: str | None = field(
        default=None,
        metadata={
            "help": (
                "Optional comma-separated transformer layer indices that should own cross-view attention blocks. "
                "Unset means every retained transformer block gets a cross-view block."
            )
        },
    )
    text_embed_dim: int = field(default=4096)
    conditioning_strategy: str = field(
        default="frame_replace",
        metadata={"help": "Cosmos-style conditioning: 'frame_replace' keeps conditional frames clean."},
    )
    num_conditional_frames: int = field(
        default=1,
        metadata={"help": "Number of conditional frames (typically 1 for first-frame conditioning)."},
    )
    conditioning_on_first_frame: bool = field(
        default=True,
        metadata={"help": "If True, use the first frame as conditional input during training/inference."},
    )

    use_precomputed_text_embeddings: bool = field(default=True)
    text_embedding_cache_path: str | None = field(default=None)
    text_embedding_cache_paths: list[str] = field(
        default_factory=list,
        metadata={"help": "Ordered text embedding cache paths; the first matching store wins."},
    )
    text_embedding_cache_format: str = field(
        default="auto",
        metadata={"help": "Text embedding cache reader format: auto or indexed."},
    )
    text_embedding_indexed_lru_size: int = field(
        default=1024,
        metadata={"help": "Per-process hot entry cache size when using indexed text embedding store."},
    )
    require_text_embeddings: bool = field(default=True)
    text_prompt_startup_coverage_mode: str = field(
        default="strict",
        metadata={
            "help": (
                "Startup text-cache coverage audit: strict enumerates every "
                "resolved prompt; cache_only validates the cache artifact and "
                "keeps per-sample runtime lookup enforcement."
            )
        },
    )
    fallback_text_prompt: str = field(
        default="",
        metadata={"help": "Fallback text prompt used when sample task text is empty (e.g. 'The robot is operating')."},
    )
    train_cfg_text_dropout_prob: float = field(
        default=0.0,
        metadata={"help": "Training-time classifier-free guidance dropout probability. Replace a subset of text embeddings with an unconditional prompt embedding."},
    )
    train_cfg_unconditional_prompt: str = field(
        default="",
        metadata={"help": "Prompt text used as unconditional conditioning for classifier-free guidance training. Empty string matches standard CFG practice."},
    )
    skip_eval_dataset: bool = field(
        default=False,
        metadata={"help": "If True, do not build eval dataset even when split_json is provided."},
    )
    eval_from_train_subset: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, still apply split_json filtering to the training set, but build online eval samples "
                "from the filtered train dataset instead of constructing split='eval' datasets."
            )
        },
    )

    # ------------------------- Flow Matching -------------------------
    video_snr_shift: float = field(
        default=5.0,
        metadata={"help": "Flow-matching shift for the video scheduler."},
    )
    sigma_min: float = field(
        default=0.0,
        metadata={"help": "Compatibility override for custom sigma range. Keep default to use the official diffusers train schedule."},
    )
    sigma_max: float = field(
        default=1.0,
        metadata={"help": "Compatibility override for custom sigma range. Keep default to use the official diffusers train schedule."},
    )
    min_timestep_boundary: float = field(default=0.0)
    max_timestep_boundary: float = field(default=1.0)

    # ------------------------- Smoke Test -------------------------
    smoke_test: bool = field(
        default=False,
        metadata={"help": "Run a minimal end-to-end train step instead of a full training job."},
    )
    smoke_test_steps: int = field(
        default=1,
        metadata={"help": "Number of optimizer steps to run in smoke-test mode."},
    )

    # ------------------------- Logging -------------------------
    wsd_enable: bool = field(
        default=False,
        metadata={"help": "Enable warmup-stable-decay scheduler explicitly. Usually inferred from `lr_scheduler_type=warmup_stable_decay`."},
    )
    wsd_decay_ratio: float = field(
        default=0.1,
        metadata={"help": "If stable/decay steps are not set, reserve this ratio of post-warmup steps for decay."},
    )
    wsd_stable_steps: int | None = field(
        default=None,
        metadata={"help": "Optional explicit stable-phase steps after warmup and before decay."},
    )
    wsd_decay_steps: int | None = field(
        default=None,
        metadata={"help": "Optional explicit decay steps for warmup-stable-decay scheduler."},
    )
    wsd_decay_half_life_steps: int | None = field(
        default=None,
        metadata={"help": "Optional exponential half-life during WSD decay. Defaults to decay_steps/5."},
    )
    wsd_decay_min_lr_ratio: float = field(
        default=1e-5,
        metadata={"help": "Minimum LR ratio floor during WSD decay."},
    )

    logging_steps: int = field(default=10)
    # None preserves legacy interval-only configs; explicit policies win.
    eval_strategy: str | None = field(default=None)
    save_only_model: bool = True
    save_strategy: str | None = field(default=None)
    eval_steps: int = field(default=0)
    save_steps: int = field(default=0)
    max_eval_batches: int = field(default=20)
    train_eval_subset_size: int = field(
        default=0,
        metadata={"help": "If >0 and no eval split is provided, reuse the first N training samples as online eval set."},
    )
    eval_subset_size: int = field(
        default=0,
        metadata={
            "help": (
                "If >0, sample this many valid examples globally from eval_dataset "
                "on each numeric evaluation run. DatasetPlan eval preserves source coverage."
            )
        },
    )
    eval_one_sample_per_source: bool = field(
        default=False,
        metadata={
            "help": (
                "For indexed multi-source train eval, preserve semantic-source coverage "
                "and distribute eval_subset_size as evenly as source capacity allows."
            )
        },
    )
    eval_source_groups: dict[str, list[str]] = field(
        default_factory=dict,
        metadata={"help": "Eval group name to DatasetPlan source IDs; unmapped sources retain individual coverage."},
    )
    eval_source_coverage_max_samples: int = field(
        default=0,
        metadata={"help": "Optional cap for eval_one_sample_per_source. 0 keeps all sources."},
    )
    profile_steps: int = field(
        default=0,
        metadata={"help": "If >0, print simple per-step timing every N steps."},
    )
    profile_sync_cuda: bool = field(
        default=False,
        metadata={"help": "If True, synchronize CUDA for more accurate profiler timings."},
    )

    # ------------------------- Eval Sampling -------------------------
    eval_save_videos: bool = field(
        default=True,
        metadata={"help": "When eval runs, sample videos and save to output_dir/eval_samples."},
    )
    eval_num_videos: int = field(
        default=1,
        metadata={"help": "Number of videos to sample per eval."},
    )
    eval_save_video_fps: int = field(
        default=0,
        metadata={"help": "FPS for saved eval mp4 files. If <=0, fall back to video_fps."},
    )
    eval_video_sample_strategy: str = field(
        default="default",
        metadata={
            "help": (
                "Eval video sample selection strategy. `default` keeps the existing source-yaml-first behavior; "
                "`repo_round_robin` saves generated eval videos by cycling through repo_id buckets; "
                "`source_round_robin` cycles through DatasetPlan source_id buckets."
            )
        },
    )
    eval_video_fixed_indices: list[int] | None = field(
        default=None,
        metadata={
            "help": (
                "Explicit eval-dataset indices used only when "
                "eval_video_sample_strategy=fixed_indices."
            )
        },
    )
    eval_video_denoised_steps: int = field(
        default=0,
        metadata={"help": "Number of denoising steps for eval video sampling. <=0 falls back to 25 steps."},
    )
    eval_video_guidance: float = field(
        default=1.0,
        metadata={"help": "CFG guidance scale for eval sampling. Keep 1.0 to avoid text-encoder overhead."},
    )
    eval_video_seed: int = field(
        default=0,
        metadata={"help": "Random seed for eval video sampling."},
    )
    eval_save_gt: bool = field(
        default=False,
        metadata={"help": "Also save GT videos from eval batch for comparison."},
    )
    eval_skip_numeric_metrics: bool = field(
        default=False,
        metadata={"help": "If True, skip the standard eval loop and only run video generation / saving during eval."},
    )
    eval_log_videos_to_tensorboard: bool = field(
        default=True,
        metadata={"help": "If True, also log sampled eval videos to TensorBoard in addition to saving mp4 files."},
    )

    def get_warmup_steps(self, num_training_steps: int) -> int:
        if self.warmup_steps == 0 and self.warmup_ratio > 0:
            return math.ceil(num_training_steps * self.warmup_ratio)
        return int(super().get_warmup_steps(num_training_steps))

    def __post_init__(self):
        if self.eval_strategy is None:
            self.eval_strategy = IntervalStrategy.STEPS if int(self.eval_steps) > 0 else IntervalStrategy.NO
        if self.save_strategy is None:
            self.save_strategy = SaveStrategy.STEPS if int(self.save_steps) > 0 else SaveStrategy.NO
        # Transformers 5 copies a provided legacy ratio into warmup_steps.
        warmup_ratio = self.warmup_ratio
        if getattr(TrainingArguments, "warmup_ratio", None) is None:
            self.warmup_ratio = None
        super().__post_init__()
        self.warmup_ratio = warmup_ratio
        self.remove_unused_columns = False
        cfg_dropout = float(getattr(self, "train_cfg_text_dropout_prob", 0.0) or 0.0)
        if cfg_dropout < 0.0 or cfg_dropout >= 1.0:
            raise ValueError(f"train_cfg_text_dropout_prob must be in [0, 1), got {cfg_dropout}")
        if self.smoke_test:
            self.skip_eval_dataset = True
        self.eval_from_train_subset = _parse_bool(self.eval_from_train_subset)
        self.cross_view_attention_layers = (
            None if self.cross_view_attention_layers is None else str(self.cross_view_attention_layers).strip() or None
        )
        if not self.data_paths and self.data_path:
            source = str(self.data_path)
            if "," in source:
                self.data_paths = [p.strip() for p in source.split(",") if p.strip()]
            elif ";" in source:
                self.data_paths = [p.strip() for p in source.split(";") if p.strip()]
            else:
                self.data_paths = [source]
        self.text_embedding_cache_paths = [
            str(path).strip()
            for path in (self.text_embedding_cache_paths or [])
            if str(path).strip()
        ]
        if len(set(self.text_embedding_cache_paths)) != len(
            self.text_embedding_cache_paths
        ):
            raise ValueError("text_embedding_cache_paths must not contain duplicates")
        self.train_eval_subset_size = int(self.train_eval_subset_size)
        self.eval_subset_size = int(self.eval_subset_size)
        self.eval_one_sample_per_source = _parse_bool(self.eval_one_sample_per_source)
        self.eval_source_coverage_max_samples = max(0, int(self.eval_source_coverage_max_samples))
        if self.eval_subset_size < 0:
            raise ValueError("eval_subset_size must be non-negative.")
        self.eval_save_video_fps = int(self.eval_save_video_fps)
        self.eval_video_sample_strategy = str(self.eval_video_sample_strategy or "default").strip().lower()
        if self.eval_video_sample_strategy not in {
            "default",
            "repo_round_robin",
            "source_round_robin",
            "fixed_indices",
        }:
            raise ValueError(
                "eval_video_sample_strategy must be one of: "
                "default, repo_round_robin, source_round_robin, "
                "fixed_indices."
            )
        self.eval_video_fixed_indices = parse_integer_list(
            self.eval_video_fixed_indices,
            field_name="eval_video_fixed_indices",
        )
        if (
            self.eval_video_sample_strategy == "fixed_indices"
            and not self.eval_video_fixed_indices
        ):
            raise ValueError(
                "fixed_indices strategy requires eval_video_fixed_indices"
            )
        self.indexed_multi_source_mixed_source_batch = _parse_bool(self.indexed_multi_source_mixed_source_batch)
        self.lerobot_index_workers = max(1, int(self.lerobot_index_workers))
        self.lerobot_index_rebuild = _parse_bool(self.lerobot_index_rebuild)
        self.lerobot_index_route_state_cache_size = max(1, int(self.lerobot_index_route_state_cache_size))
        self.route_catalog_workers = max(1, int(self.route_catalog_workers))
        self.route_catalog_rebuild = _parse_bool(self.route_catalog_rebuild)
        self.clip_anchor_stride = int(self.clip_anchor_stride)
        if self.clip_anchor_stride <= 0:
            raise ValueError("clip_anchor_stride must be positive.")
