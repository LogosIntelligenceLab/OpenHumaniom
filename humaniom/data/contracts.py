"""Declarative data and batch contracts for humaniom training.

The dataset still emits ordinary dictionaries. This module documents that
contract in a small, serializable form so launch and checkpoint artifacts can
record what the trainer expected without importing dataset builders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DataSourceConfig:
    """Dataset source summary resolved from the training YAML."""

    config_path: str | None
    split_json: str | None
    text_embedding_cache: str | None
    action_norm_path: str | None
    state_norm_path: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_path": self.config_path,
            "split_json": self.split_json,
            "text_embedding_cache": self.text_embedding_cache,
            "action_norm_path": self.action_norm_path,
            "state_norm_path": self.state_norm_path,
        }


@dataclass(frozen=True)
class DataPipelineConfig:
    """Trainer-facing data pipeline parameters owned by the data/action config."""

    video_backend: str | None
    video_height: int | None
    video_width: int | None
    video_fps: float | None
    future_video_frames: int | None
    action_layout: str | None
    action_dim: int | None
    future_action_steps: int | None
    history_action_steps: int | None
    target_action_fps: float | None
    state_input_enabled: bool
    state_required: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_backend": self.video_backend,
            "video_height": self.video_height,
            "video_width": self.video_width,
            "video_fps": self.video_fps,
            "future_video_frames": self.future_video_frames,
            "action_layout": self.action_layout,
            "action_dim": self.action_dim,
            "future_action_steps": self.future_action_steps,
            "history_action_steps": self.history_action_steps,
            "target_action_fps": self.target_action_fps,
            "state_input_enabled": self.state_input_enabled,
            "state_required": self.state_required,
        }


@dataclass(frozen=True)
class DataBuildContext:
    """Minimal context a future DataModule builder should need from training config."""

    source: DataSourceConfig
    pipeline: DataPipelineConfig
    dataloader: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source.to_dict(),
            "pipeline": self.pipeline.to_dict(),
            "dataloader": dict(self.dataloader),
        }


@dataclass(frozen=True)
class BatchField:
    """One key in the collated trainer batch."""

    key: str
    dtype: str
    shape: str
    required: bool
    collate: str
    source: str
    required_if: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "key": self.key,
            "dtype": self.dtype,
            "shape": self.shape,
            "required": self.required,
            "collate": self.collate,
            "source": self.source,
        }
        if self.required_if:
            data["required_if"] = self.required_if
        if self.notes:
            data["notes"] = self.notes
        return data


@dataclass(frozen=True)
class BatchSchema:
    """Serializable batch schema used by artifacts and docs."""

    name: str
    version: int
    fields: tuple[BatchField, ...]
    ownership: dict[str, str]
    collation_order: tuple[str, ...] = ()
    defaults: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "humaniom.batch_schema.v1",
            "name": self.name,
            "version": self.version,
            "ownership": dict(self.ownership),
            "fields": [field.to_dict() for field in self.fields],
            "collation_order": list(self.collation_order),
            "defaults": dict(self.defaults),
            "notes": list(self.notes),
        }


def data_build_context_from_config(config: dict[str, Any]) -> DataBuildContext:
    """Build a data-only context from resolved training config."""

    source = DataSourceConfig(
        config_path=_maybe_str(_get_path(config, "data.manifest")),
        split_json=_maybe_str(_get_path(config, "data.selection.split_json")),
        text_embedding_cache=_maybe_str(_get_path(config, "data.text_embeddings.path")),
        action_norm_path=_maybe_str(_get_path(config, "data.norm.action_path")),
        state_norm_path=_maybe_str(_get_path(config, "data.norm.state_path")),
    )
    pipeline = DataPipelineConfig(
        video_backend=_maybe_str(_get_path(config, "data.loader.video_backend")),
        video_height=_maybe_int(_get_path(config, "data.video.height")),
        video_width=_maybe_int(_get_path(config, "data.video.width")),
        video_fps=_maybe_float(_get_path(config, "data.video.fps")),
        future_video_frames=_maybe_int(_get_path(config, "data.video.future_frames")),
        action_layout=_maybe_str(_get_path(config, "data.action.layout")),
        action_dim=_maybe_int(_get_path(config, "model.action_head.max_dim")),
        future_action_steps=_maybe_int(_get_path(config, "data.action.future_steps")),
        history_action_steps=_maybe_int(_get_path(config, "data.action.history_steps")),
        target_action_fps=_maybe_float(_get_path(config, "data.action.target_fps")),
        state_input_enabled=_as_bool(
            _get_path(config, "model.state_input.enabled", False)
        ),
        state_required=(
            _as_bool(_get_path(config, "model.state_input.enabled", False))
            and str(_get_path(config, "data.state.missing_policy", "zero_mask")).lower()
            == "error"
        ),
    )
    return DataBuildContext(
        source=source,
        pipeline=pipeline,
        dataloader=dict(_get_path(config, "dataloader", {}) or {}),
    )


def video_action_v2_schema(config: dict[str, Any] | None = None) -> BatchSchema:
    """Return the current Wan video-action batch schema.

    State fields are conditional, not unconditionally required: no-state
    experiments can use the same schema when `model.state_input.enabled=false`.
    """

    action_dim = (
        _maybe_int(_get_path(config or {}, "model.action_head.max_dim")) or "D_action"
    )
    future_action_steps = (
        _maybe_int(_get_path(config or {}, "data.action.future_steps")) or "T_action"
    )
    history_action_steps = _maybe_int(
        _get_path(config or {}, "data.action.history_steps")
    )
    if history_action_steps is None:
        history_action_steps = "T_history"
    future_video_frames = (
        _maybe_int(_get_path(config or {}, "data.video.future_frames")) or "T_video"
    )
    height = _maybe_int(_get_path(config or {}, "data.video.height")) or "H"
    width = _maybe_int(_get_path(config or {}, "data.video.width")) or "W"
    state_required_if = "model.state_input.enabled == true"

    fields = (
        BatchField(
            "current_video",
            "float32",
            "[B, V_current, C, T_current, H, W]",
            True,
            "stack",
            "video",
        ),
        BatchField(
            "current_view_indices", "int64", "[B, V_current]", True, "stack", "video"
        ),
        BatchField(
            "current_video_is_pad", "bool", "[B, V_current]", True, "stack", "video"
        ),
        BatchField(
            "sparse_history_video",
            "float32",
            "[B, V_history, C, T_history_video, H, W]",
            False,
            "stack",
            "video",
            notes="Present when sparse history frames are configured.",
        ),
        BatchField(
            "sparse_history_view_indices",
            "int64",
            "[B, V_history]",
            False,
            "stack",
            "video",
        ),
        BatchField(
            "sparse_history_video_is_pad",
            "bool",
            "[B, V_history]",
            False,
            "stack",
            "video",
        ),
        BatchField(
            "future_video",
            "float32",
            f"[B, V_future, C, {future_video_frames}, {height}, {width}]",
            True,
            "stack",
            "video",
        ),
        BatchField(
            "future_view_indices", "int64", "[B, V_future]", True, "stack", "video"
        ),
        BatchField(
            "future_video_is_pad", "bool", "[B, V_future]", True, "stack", "video"
        ),
        BatchField(
            "future_video_loss_mask",
            "bool/float32",
            "[B, T_latent]",
            False,
            "stack",
            "video",
        ),
        BatchField("video_fps", "float32", "[B]", True, "cat", "video"),
        BatchField("action_fps", "float32", "[B]", True, "cat", "action"),
        BatchField(
            "history_actions",
            "float32",
            f"[B, {history_action_steps}, {action_dim}]",
            True,
            "cat",
            "action",
        ),
        BatchField(
            "future_actions",
            "float32",
            f"[B, {future_action_steps}, {action_dim}]",
            True,
            "cat",
            "action",
        ),
        BatchField(
            "history_action_is_pad",
            "bool",
            f"[B, {history_action_steps}]",
            True,
            "cat",
            "action",
        ),
        BatchField(
            "future_action_is_pad",
            "bool",
            f"[B, {future_action_steps}]",
            True,
            "cat",
            "action",
        ),
        BatchField(
            "action_dim_mask", "bool", f"[B, {action_dim}]", False, "cat", "action"
        ),
        BatchField(
            "future_action_component_mask", "bool", f"[B, {future_action_steps}, {action_dim}]",
            False, "action_component_mask", "action",
        ),
        BatchField(
            "state",
            "float32",
            "[B, T_state, D_state]",
            False,
            "stack",
            "state",
            required_if=state_required_if,
        ),
        BatchField(
            "state_dim_mask",
            "bool",
            "[B, T_state, D_state]",
            False,
            "stack",
            "state",
            required_if=state_required_if,
        ),
        BatchField(
            "state_token_mask",
            "bool",
            "[B, T_state]",
            False,
            "stack",
            "state",
            required_if=state_required_if,
        ),
        BatchField(
            "has_state",
            "bool",
            "[B]",
            False,
            "stack",
            "state",
            required_if=state_required_if,
        ),
        BatchField(
            "_main_effective_indices",
            "int64",
            "[B, T_main]",
            False,
            "stack",
            "internal_index",
        ),
        BatchField(
            "_main_frame_is_pad",
            "bool",
            "[B, T_main]",
            False,
            "stack",
            "internal_index",
        ),
        BatchField(
            "_sparse_history_effective_indices",
            "int64",
            "[B, T_history_video]",
            False,
            "stack",
            "internal_index",
        ),
        BatchField(
            "_sparse_history_frame_is_pad",
            "bool",
            "[B, T_history_video]",
            False,
            "stack",
            "internal_index",
        ),
        BatchField(
            "text_emb",
            "float32/bfloat16",
            "[B, L_text, D_text]",
            True,
            "pad_text",
            "data.text_embeddings",
        ),
        BatchField(
            "sample_valid",
            "bool",
            "[B]",
            False,
            "sample_valid",
            "data.sampling",
            notes="True for real samples; false only for deterministic fixed-batch tail padding.",
        ),
        BatchField("task", "string", "[B]", False, "list", "metadata"),
        BatchField("source_id", "string", "[B]", False, "optional_list", "metadata"),
        BatchField(
            "shape_bucket_id", "string", "[B]", False, "optional_list", "metadata"
        ),
        BatchField("robot_name", "string", "[B]", False, "list", "metadata"),
        BatchField("repo_id", "string", "[B]", False, "list", "metadata"),
        BatchField("dataset_mlp_name", "string", "[B]", False, "list", "metadata"),
        BatchField(
            "training_mode", "string", "[B]", False, "optional_list", "metadata"
        ),
        BatchField("action_format", "string", "[B]", False, "list", "metadata"),
        BatchField("hand_action_layout", "string", "[B]", False, "list", "metadata"),
        BatchField("source_yaml", "string", "[B]", False, "list", "metadata"),
    )
    return BatchSchema(
        name="video_action_v2",
        version=1,
        fields=fields,
        ownership={
            "video_fps": "data.video.fps",
            "future_video_frames": "data.video.future_frames",
            "video_height": "data.video.height",
            "video_width": "data.video.width",
            "action_layout": "data.action.layout",
            "action_dim": "model.action_head.max_dim",
            "future_action_steps": "data.action.future_steps",
            "state_required": "data.state.missing_policy",
        },
        collation_order=tuple(field.key for field in fields),
        defaults={
            "task": "",
            "source_id": None,
            "shape_bucket_id": None,
            "sample_valid": True,
        },
        notes=(
            "The model config stores resolved copies of action/state dimensions for checkpoint compatibility.",
            "Dataset and dataloader code should consume DataBuildContext, not full trainer/model args.",
        ),
    )


def joint_vlm_video_action_v1_schema(
    config: dict[str, Any] | None = None,
    *,
    pad_token_id: int = 0,
) -> BatchSchema:
    """Return the paired Qwen-current-image plus full VA sample schema."""

    configured_pad = _maybe_int(
        _get_path(config or {}, "data.reasoner.pad_token_id")
    )
    if configured_pad is not None:
        pad_token_id = configured_pad
    base = video_action_v2_schema(config)
    reasoner_fields = (
        BatchField(
            "reasoner_input_ids",
            "int64",
            "[B,L_reasoner]",
            True,
            "pad_sequence",
            "checkpoint processor",
        ),
        BatchField(
            "reasoner_attention_mask",
            "int64/bool",
            "[B,L_reasoner]",
            True,
            "pad_sequence",
            "checkpoint processor",
        ),
        BatchField(
            "reasoner_pixel_values",
            "float32/bfloat16",
            "[N_patch,D_vision]",
            True,
            "cat",
            "checkpoint processor",
        ),
        BatchField(
            "reasoner_image_grid_thw",
            "int64",
            "[N_image,3]",
            True,
            "cat",
            "checkpoint processor",
        ),
        BatchField(
            "reasoner_mm_token_type_ids",
            "int64",
            "[B,L_reasoner]",
            True,
            "pad_sequence",
            "checkpoint processor",
        ),
    )
    generator_fields = tuple(
        field for field in base.fields if field.key != "text_emb"
    )
    fields = reasoner_fields + generator_fields
    defaults = dict(base.defaults)
    defaults["pad_values"] = {
        "reasoner_input_ids": int(pad_token_id),
        "reasoner_attention_mask": 0,
        "reasoner_mm_token_type_ids": 0,
    }
    return BatchSchema(
        name="joint_vlm_video_action_v1",
        version=1,
        fields=fields,
        ownership={
            **dict(base.ownership),
            "reasoner_view_role": (
                "data.views.third_view_id_start..first_view_id_start"
            ),
            "reasoner_processor": "checkpoint processor",
        },
        collation_order=tuple(field.key for field in fields),
        defaults=defaults,
        notes=(
            "Reasoner inputs use every valid current third-person view in view-id order.",
            "Future video/action remain Generator-only and cannot affect Reasoner tensors.",
            "G1 has no trajectory or cross-request state fields.",
        ),
    )


def _maybe_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _get_path(config: dict[str, Any], dotted_path: str, default: Any = None) -> Any:
    current: Any = config
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def _maybe_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _maybe_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)
