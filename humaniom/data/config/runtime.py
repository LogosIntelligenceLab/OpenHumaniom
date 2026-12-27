"""Typed runtime configuration owned by the humaniom data layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from humaniom.data.config.dataset_plan import DatasetPlan, VideoSize


def canonical_video_transform(value: str | None) -> str:
    """Validate the two image pipelines supported by public recipes."""
    normalized = str(value).strip().lower()
    if normalized in {"", "none", "off", "false", "0", "no"}:
        return "none"
    if normalized == "camera_aware_light_aug":
        return normalized
    raise ValueError(f"video transform must be none or camera_aware_light_aug, got {value!r}")


@dataclass(frozen=True)
class SourceVideoRuntimeProfile:
    """Resolved source-scoped video sampling and augmentation policy."""

    fps: float
    future_frames: int
    transform: str
    shuffle_multiview_order: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "fps": float(self.fps),
            "future_frames": int(self.future_frames),
            "transform": str(self.transform),
            "shuffle_multiview_order": bool(self.shuffle_multiview_order),
        }


@dataclass(frozen=True)
class SourceActionRuntimeProfile:
    """Resolved source-scoped action timing policy."""

    target_fps: float
    future_steps: int

    def to_dict(self) -> dict[str, object]:
        return {
            "target_fps": float(self.target_fps),
            "future_steps": int(self.future_steps),
        }


@dataclass(frozen=True)
class SourceRuntimeProfile:
    """Complete source-scoped runtime profile after default projection."""

    video: SourceVideoRuntimeProfile
    action: SourceActionRuntimeProfile

    def to_dict(self) -> dict[str, object]:
        return {
            "video": self.video.to_dict(),
            "action": self.action.to_dict(),
        }


def source_runtime_override(args, source_id: str) -> SourceRuntimeProfile | None:
    profile = getattr(args, "source_runtime_profiles", {}).get(source_id)
    if profile is None:
        return None
    if (
        profile.video.fps == args.video_fps
        and profile.video.future_frames == args.future_video_num_frames
        and profile.video.transform == args.vla_transform
        and profile.video.shuffle_multiview_order == args.shuffle_multiview_order
        and profile.action.target_fps == args.target_action_fps
        and profile.action.future_steps == args.future_action_steps
    ):
        return None
    return profile


def apply_source_runtime_profile(args, profile: SourceRuntimeProfile) -> None:
    args.video_fps = float(profile.video.fps)
    args.video_num_frames = int(profile.video.future_frames) + 1
    args.future_video_num_frames = int(profile.video.future_frames)
    args.vla_transform = str(profile.video.transform)
    args.shuffle_multiview_order = bool(profile.video.shuffle_multiview_order)
    args.target_action_fps = float(profile.action.target_fps)
    args.future_action_steps = int(profile.action.future_steps)
    args.chunk_size = int(args.history_action_steps) + int(profile.action.future_steps)


@dataclass
class WanVideoDataConfig:
    """Data-only fields required by the current Wan dataset backend."""

    dataset_plan: DatasetPlan | None = None
    source_sizes: dict[str, VideoSize] = field(default_factory=dict)
    source_video_sizes_by_yaml: dict[str, tuple[int, int]] = field(default_factory=dict)
    source_runtime_profiles: dict[str, SourceRuntimeProfile] = field(
        default_factory=dict
    )
    dataset_plan_episode_fraction: float = 1.0
    dataset_plan_episode_seed: int | None = None
    data_path: str | None = None
    data_paths: list[str] = field(default_factory=list)
    split_json: str | None = None
    split_jsons: list[str] = field(default_factory=list)
    split_apply_tags: list[str] = field(default_factory=list)
    eval_lerobot_tags: list[str] = field(default_factory=list)
    state_mode: str | None = "MEAN_STD"
    lazy_data: bool = True
    vla_transform: str = "none"
    disable_lang: bool = False
    video_backend: str | None = None
    torchcodec_decoder_cache_size: int | None = 32
    chunk_size: int = 60
    clip_anchor_stride: int = 1
    clip_anchor_stride_by_source: dict[str, int] = field(default_factory=dict)
    camera_info_path: str | None = None
    third_view_id_start: int = 0
    first_view_id_start: int = 64
    unknown_view_id_start: int = 128
    dataset_video_size_map_path: str | None = None
    video_height: int = 224
    video_width: int = 224
    video_num_frames: int = 21
    video_fps: float = 10.0
    multiview_layout: str = "tile_horizontal"
    shuffle_multiview_order: bool = True
    text_embed_dim: int = 4096
    use_precomputed_text_embeddings: bool = True
    text_embedding_cache_path: str | None = None
    text_embedding_cache_paths: tuple[str, ...] = ()
    text_embedding_cache_format: str = "auto"
    text_embedding_indexed_lru_size: int = 1024
    require_text_embeddings: bool = True
    text_prompt_startup_coverage_mode: str = "strict"
    fallback_text_prompt: str = ""
    eval_from_train_subset: bool = False
    train_eval_subset_size: int = 0
    eval_subset_size: int = 0
    eval_one_sample_per_source: bool = False
    eval_source_groups: dict[str, list[str]] = field(default_factory=dict)
    eval_source_coverage_max_samples: int = 0
    seed: int = 42
    dataloader_num_workers: int = 8
    dataloader_persistent_workers: bool = True
    dataloader_prefetch_factor: int = 2
    dataloader_pin_memory: bool = True
    _lerobot_runtime_policies: list[dict] = field(default_factory=list)
    _lerobot_index_path: str = ""
    _lerobot_index_route_ids: list[str] = field(default_factory=list)
    _defer_transient_decode_retry_to_parent: bool = False
    _route_index_filter: dict[str, object] | None = None
    _strict_source_local_retry: bool = False
    _dataset_plan_episode_index_manifest_path: str | None = None
    _dataset_plan_missing_repo_policy: str = "error"

    def training_clip_anchor_stride(self, source_id: str) -> int:
        return max(1, int(self.clip_anchor_stride_by_source.get(source_id, self.clip_anchor_stride) or 1))


@dataclass
class VideoActionDataConfig(WanVideoDataConfig):
    """Typed data configuration for Wan video-action datasets and collation."""

    backend: str = "auto"
    execution_kind: str = "single_stream"
    reasoner_image_config: dict[str, Any] | None = None
    current_video_num_frames: int = 1
    sparse_history_video_num_frames: int = 0
    conditioning_video_num_frames: int = 1
    history_video_num_frames: int | None = None
    past_video_num_frames: int | None = None
    future_video_num_frames: int = 11
    sparse_history_fps: float = 1.0
    sparse_history_simulate_short_history_prob: float = 0.0
    history_action_steps: int = 0
    future_action_steps: int = 16
    action_layout: str = "extended_hand_162"
    max_action_dim: int = 162
    target_action_fps: float | None = 30.0
    add_joint_in_action: bool = False
    state_input_enabled: bool = False
    state_norm_path: str | None = None
    max_state_dim: int = 128
    state_horizon: int = 1
    state_anchor: str = "current"
    require_state_input: bool = False
    norm_path: str | None = None
    norm_by_robot: bool = False
    norm_identity_robot_names: tuple[str, ...] = ()
    ignore_missing_norm: bool = True
    norm_auto_compute: bool = False
    norm_generated_dir: str | None = None
    norm_skip_action_semantics_validation: bool = False
    norm_max_items: int | None = None
    norm_method: str = "mean_std"
    norm_quantile_low: float = 0.01
    norm_quantile_high: float = 0.99
    indexed_multi_source_mixed_source_batch: bool = False
    lerobot_index_cache_dir: str | None = None
    lerobot_index_workers: int = 8
    lerobot_index_rebuild: bool = False
    lerobot_index_route_state_cache_size: int = 8
    route_catalog_cache_dir: str | None = None
    route_catalog_fallback_path: str | None = None
    route_catalog_workers: int = 8
    route_catalog_rebuild: bool = False
