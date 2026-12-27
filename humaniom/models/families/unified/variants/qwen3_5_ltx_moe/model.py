"""Qwen3.5-0.8B plus LTX MoE Unified-RG model."""

from __future__ import annotations

from typing import Any
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from transformers.modeling_utils import PreTrainedModel

from humaniom.models.capabilities.joint_vlm_video_action import (
    JointReasonerRequest,
    JointVideoActionGeneratorRequest,
    JointTextStateActionRequest,
    TextReasonerRequest,
)
from humaniom.models.families.ltx.configuration_ltx_video_action import (
    LTXVideoActionConfig,
)
from humaniom.models.families.ltx.modeling_ltx_video_action_moe import (
    LTXVideoActionMoE,
)
from humaniom.models.families.unified.components.kv_bridge import (
    UnifiedReasonerKVBridge,
)
from humaniom.models.families.unified.components.reasoner_capture import (
    capture_reasoner_pre_mixer_states,
)
from humaniom.models.families.unified.components.reasoner_gated_delta_cuda_graph import (
    bind_native_gated_delta,
)
from humaniom.models.families.unified.configuration_unified import (
    UnifiedConfig,
)


class UnifiedQwen35LTXMoEModel(PreTrainedModel):
    """Own a frozen stateless Qwen reasoner and a trainable LTX generator."""

    config_class = UnifiedConfig
    main_input_name = "reasoner_request"
    base_model_prefix = "unified"
    _no_split_modules = [
        "Qwen3_5DecoderLayer",
        "LTXVideoTransformerBlock",
        "LTXMoEActionBlock",
        "LTXMotionExpertBlock",
    ]

    def __init__(
        self,
        config: UnifiedConfig,
        *,
        reasoner: nn.Module | None = None,
        generator: LTXVideoActionMoE | None = None,
    ) -> None:
        super().__init__(config)
        self.reasoner = reasoner or _build_reasoner(config.reasoner_config)
        from humaniom.models.families.ltx.factory_ltx_video_action import get_ltx_video_action_model_class

        generator_config = LTXVideoActionConfig(**dict(config.generator_config))
        generator_class = get_ltx_video_action_model_class(generator_config.vla_model_variant)
        self.generator = generator if generator is not None else generator_class(generator_config)
        _validate_components(self.reasoner, self.generator)
        blocks = self.generator.video_model.transformer.transformer_blocks
        with torch.random.fork_rng(devices=[]):
            self.bridges = nn.ModuleList(
                [
                    UnifiedReasonerKVBridge(
                        reasoner_hidden_size=1024,
                        source_attention=blocks[index].attn1,
                    )
                    for index in range(24)
                ]
            )
        self.reasoner.requires_grad_(False)
        self.reasoner.eval()
        self.spatial_alignment_head = None
        self.configure_spatial_alignment(config.spatial_alignment_config)
        _freeze_t5_text_conditioning(self.generator)
        self.configure_geometry(config.geometry_mode, config.geometry_loss_weight,
                                config.geometry_bridge_layer)
        tied_mapping = getattr(
            self.reasoner,
            "all_tied_weights_keys",
            None,
        )
        if isinstance(tied_mapping, dict):
            prefixed_mapping = {
                f"reasoner.{target}": f"reasoner.{source}"
                for target, source in tied_mapping.items()
            }
            self._tied_weights_keys = prefixed_mapping
            self.all_tied_weights_keys = dict(prefixed_mapping)
        else:
            tied_keys = (
                getattr(self.reasoner, "_tied_weights_keys", None) or ()
            )
            self._tied_weights_keys = [
                f"reasoner.{key}" for key in tied_keys
            ]
            self.all_tied_weights_keys = {}

    def configure_geometry(self, mode: str, loss_weight: float, bridge_layer: int):
        """Create checkpoint-owned branches after strict base-model warm start."""
        from humaniom.models.families.unified.components.geometry import (
            GeometryAuxiliaryHead, PointGeometryEncoder,
        )
        if mode not in ("off", "auxiliary", "points"):
            raise ValueError("Unknown geometry mode")
        if not 0 <= bridge_layer < len(self.bridges) or loss_weight < 0:
            raise ValueError("Invalid geometry settings")
        current = self.config.geometry_mode
        if hasattr(self, "geometry_auxiliary") or hasattr(self, "geometry_encoder"):
            if (current, self.config.geometry_loss_weight, self.config.geometry_bridge_layer) != (
                mode, float(loss_weight), int(bridge_layer)
            ):
                raise ValueError("Existing geometry checkpoint contract cannot change")
            return
        reference = next(self.bridges.parameters())
        with torch.random.fork_rng(devices=[]):
            if mode == "auxiliary":
                self.geometry_auxiliary = GeometryAuxiliaryHead(
                    self.bridges[bridge_layer].to_v.out_features
                ).to(device=reference.device, dtype=reference.dtype)
            elif mode == "points":
                if self.generator.config.vla_model_variant != "motion_parallel":
                    raise ValueError("Point geometry requires the motion-parallel generator")
                self.geometry_encoder = PointGeometryEncoder(
                    2 * self.generator.action_hidden_size
                ).to(device=reference.device, dtype=reference.dtype)
        self.config.geometry_mode = mode
        self.config.geometry_loss_weight = float(loss_weight)
        self.config.geometry_bridge_layer = int(bridge_layer)

    def encode_geometry(self, points, valid):
        """Encode current-frame points once; reuse the residual across denoising."""
        if self.config.geometry_mode != "points":
            if points is not None or valid is not None:
                raise ValueError("This checkpoint does not consume geometry points")
            return None
        if points is None or valid is None:
            raise ValueError("Point checkpoints require points and validity, including masked absence")
        return self.geometry_encoder(points, valid)

    def save_pretrained(self, save_directory, is_main_process=True, *args, **kwargs):
        """Save standard HF weights and the code needed outside this repository."""
        result = super().save_pretrained(save_directory, is_main_process, *args, **kwargs)
        if self.should_save_on_this_rank(is_main_process):
            from humaniom.models.families.unified.checkpointing.export import export_saved_model

            export_saved_model(Path(save_directory))
        return result

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        loaded = super().from_pretrained(
            pretrained_model_name_or_path,
            *args,
            **kwargs,
        )
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        if getattr(getattr(model, "config", None), "humaniom_inference_profile", None):
            from humaniom.models.families.unified.inference import inference_root

            model._inference_root = inference_root(pretrained_model_name_or_path, model.config, kwargs)
        # Transformers may restore the default trainability after module
        # construction. Reapply checkpoint-owned freeze semantics after
        # all weights have been materialized.
        model.reasoner.requires_grad_(False)
        model.reasoner.eval()
        _freeze_t5_text_conditioning(model.generator)
        freeze_motion = getattr(model.generator, "freeze_disabled_motion_expert", None)
        if freeze_motion is not None:
            freeze_motion()
        model.verify_component_identity()
        return loaded

    def example_observation(self):
        """Read the example bundled with a native humaniom policy."""
        from humaniom.models.families.unified.inference import example_observation

        return example_observation(self)

    def inference(self, observation):
        """Return one physical action chunk without connecting to hardware."""
        from humaniom.models.families.unified.inference import predict

        return predict(self, observation)

    def verify_component_identity(self) -> None:
        _validate_components(self.reasoner, self.generator)
        if len(self.bridges) != 24:
            raise ValueError("Unified checkpoint must contain 24 bridges")
        if self.config.action_token_id is None:
            raise ValueError("Unified checkpoint has no action token id")
        embedding_rows = int(
            self.reasoner.get_input_embeddings().weight.shape[0]
        )
        if int(self.config.action_token_id) >= embedding_rows:
            raise ValueError(
                "Unified action token id is outside Reasoner embeddings"
            )
        expected_map = list(range(24)) + [None] * 4
        if list(self.config.reasoner_layer_map) != expected_map:
            raise ValueError("Unified layer map identity changed")

    def forward(
        self,
        reasoner_request: JointReasonerRequest | TextReasonerRequest | None = None,
        generator_request: JointVideoActionGeneratorRequest | JointTextStateActionRequest | None = None,
    ):
        text_only = isinstance(reasoner_request, TextReasonerRequest)
        if not isinstance(reasoner_request, (JointReasonerRequest, TextReasonerRequest)):
            raise TypeError("reasoner_request must be a typed text or multimodal request")
        expected = JointTextStateActionRequest if text_only else JointVideoActionGeneratorRequest
        if not isinstance(generator_request, expected):
            raise TypeError(
                "Reasoner and generator request modalities disagree"
            )
        prefixes = self.prepare_reasoner_prefixes(reasoner_request)
        return self.forward_generator(generator_request, attention_prefixes=prefixes)

    def prepare_reasoner_prefixes(
        self,
        reasoner_request: JointReasonerRequest | TextReasonerRequest,
    ):
        """Run Qwen exactly once and materialize request-scoped LTX K/V."""

        if not isinstance(reasoner_request, (JointReasonerRequest, TextReasonerRequest)):
            raise TypeError("reasoner_request must be a typed text or multimodal request")
        backbone = getattr(self.reasoner, "model", None)
        if backbone is None:
            raise TypeError("Qwen3.5 reasoner must expose its multimodal model")
        self.reasoner.eval()
        if self.config.action_token_id is None:
            raise ValueError("Unified checkpoint is missing action_token_id")
        text_only = isinstance(reasoner_request, TextReasonerRequest)
        if reasoner_request.mm_token_type_ids is None and not text_only:
            raise ValueError(
                "Qwen3.5 multimodal requires mm_token_type_ids"
            )
        valid_counts = reasoner_request.attention_mask.to(torch.long).sum(-1)
        final_ids = reasoner_request.input_ids.gather(
            1,
            (valid_counts - 1)[:, None],
        ).squeeze(1)
        if not bool(torch.all(final_ids == int(self.config.action_token_id))):
            raise ValueError(
                "<exec_action> must be the final valid Reasoner token"
            )
        reasoner_kwargs = {
            "input_ids": reasoner_request.input_ids,
            "attention_mask": reasoner_request.attention_mask,
            "position_ids": reasoner_request.position_ids,
            "past_key_values": None,
            "use_cache": False,
            "output_hidden_states": False,
            "return_dict": True,
        }
        if not text_only:
            reasoner_kwargs.update(pixel_values=reasoner_request.pixel_values, image_grid_thw=reasoner_request.image_grid_thw)
        reasoner_kwargs["mm_token_type_ids"] = (torch.zeros_like(reasoner_request.input_ids)
            if reasoner_request.mm_token_type_ids is None else reasoner_request.mm_token_type_ids)
        if text_only and bool(reasoner_kwargs["mm_token_type_ids"].any()):
            raise ValueError("Text Reasoner requests cannot contain visual token types")
        backbone.rope_deltas = None
        try:
            with torch.no_grad():
                with capture_reasoner_pre_mixer_states(backbone) as capture:
                    backbone(**reasoner_kwargs)
                states = capture.result().states
        finally:
            backbone.rope_deltas = None
        prefixes = [
            bridge(state, reasoner_request.attention_mask)
            for bridge, state in zip(self.bridges, states)
        ]
        prefixes.extend([None] * 4)
        return tuple(prefixes)

    def forward_generator(
        self,
        generator_request: JointVideoActionGeneratorRequest | JointTextStateActionRequest,
        *,
        attention_prefixes,
    ):
        """Reuse one request's fixed prefixes across LTX denoise steps."""

        if isinstance(generator_request, JointTextStateActionRequest):
            return self.generator.forward_action_only(**generator_request.__dict__, attention_prefixes=attention_prefixes)
        if not isinstance(generator_request, JointVideoActionGeneratorRequest):
            raise TypeError(
                "generator_request must be JointVideoActionGeneratorRequest"
            )
        output = self.generator(
            **generator_request.__dict__,
            attention_prefixes=attention_prefixes,
            t5_text_conditioning_enabled=False,
            return_dict=True,
        )
        if generator_request.video_token_capture is not None:
            if self.spatial_alignment_head is None:
                raise ValueError("Spatial capture requested without a configured alignment head")
            if generator_request.video_token_capture.layers != self.spatial_alignment_head.layers:
                raise ValueError("Capture layers disagree with the checkpoint alignment head")
            output = replace(output, captured_video_tokens=None,
                spatial_alignment_features=self.spatial_alignment_head(output.captured_video_tokens))
        return output

    def configure_spatial_alignment(self, settings):
        """Construct auxiliary parameters before optimizer/distributed wrapping."""
        from humaniom.models.families.unified.conditioning.spatial_alignment import SpatialAlignmentHead

        current = self.config.spatial_alignment_config
        if self.spatial_alignment_head is not None and current == settings:
            return
        if settings is None:
            self.spatial_alignment_head = None
        else:
            if type(settings.get("format_version")) is not int or settings["format_version"] != 1:
                raise ValueError("Unsupported spatial alignment format_version; expected 1")
            target_dim = settings.get("target_dim")
            if type(target_dim) is not int or target_dim <= 0:
                raise ValueError("Invalid spatial alignment target_dim; expected a positive integer")
            layers = tuple(settings["layers"])
            depth = len(self.generator.video_model.transformer.transformer_blocks)
            if (
                not layers
                or any(type(layer) is not int for layer in layers)
                or tuple(sorted(set(layers))) != layers
                or layers[0] < 0
                or layers[-1] >= depth
            ):
                raise ValueError("Invalid spatial alignment layers")
            config = self.generator.config
            input_dim = config.transformer_num_attention_heads * config.transformer_attention_head_dim
            reference = next(self.generator.parameters())
            self.spatial_alignment_head = SpatialAlignmentHead(
                input_dim, target_dim, layers,
            ).to(device=reference.device, dtype=reference.dtype)
        self.config.spatial_alignment_config = settings

    @torch.no_grad()
    def generate_text_state_actions(
        self, *, reasoner_request: TextReasonerRequest, state: torch.Tensor,
        state_dim_mask: torch.Tensor, has_state: torch.Tensor,
        state_token_mask: torch.Tensor | None = None, action_fps: torch.Tensor | float | None = None,
        robot_names: list[str] | None = None, dataset_mlp_names: list[str] | None = None,
        action_dim_mask: torch.Tensor | None = None, num_inference_steps: int = 50,
        action_noise: torch.Tensor | None = None, generator: torch.Generator | None = None,
    ):
        """Generate motion from text and current state without visual inputs."""
        if not isinstance(reasoner_request, TextReasonerRequest):
            raise TypeError("Text/state generation requires TextReasonerRequest")
        prefixes = self.prepare_reasoner_prefixes(reasoner_request)
        return self.generator.generate_action_only(attention_prefixes=prefixes,
            state=state, state_dim_mask=state_dim_mask, has_state=has_state,
            state_token_mask=state_token_mask, action_fps=action_fps,
            robot_names=robot_names, dataset_mlp_names=dataset_mlp_names, action_dim_mask=action_dim_mask,
            num_inference_steps=num_inference_steps, action_noise=action_noise, generator=generator)

    @torch.no_grad()
    def generate_actions(
        self,
        video_values: torch.Tensor,
        *,
        reasoner_input_ids: torch.Tensor,
        reasoner_attention_mask: torch.Tensor,
        reasoner_pixel_values: torch.Tensor,
        reasoner_image_grid_thw: torch.Tensor,
        reasoner_mm_token_type_ids: torch.Tensor,
        geometry_points: torch.Tensor | None = None,
        geometry_valid: torch.Tensor | None = None,
        reasoner_position_ids: torch.Tensor | None = None,
        video_view_indices: torch.Tensor | None = None,
        video_fps: torch.Tensor | float | None = None,
        action_fps: torch.Tensor | float | None = None,
        robot_names: list[str] | None = None,
        dataset_mlp_names: list[str] | None = None,
        action_dim_mask: torch.Tensor | None = None,
        committed_action_prefix: torch.Tensor | None = None,
        committed_action_prefix_lengths: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
        state_dim_mask: torch.Tensor | None = None,
        state_token_mask: torch.Tensor | None = None,
        has_state: torch.Tensor | None = None,
        num_inference_steps: int | None = None,
        action_noise_multiplier: float | None = None,
        video_noise_multiplier: float | None = None,
        share_video_action_timestep: bool | None = None,
        true_shared_base_sigma: bool | None = None,
        action_noise: torch.Tensor | None = None,
        video_noise: torch.Tensor | None = None,
        backbone_action_noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        return_predicted_video: bool = False,
        return_dict: bool = True,
    ):
        """Run stateless Qwen once, then reuse its prefixes for LTX denoising."""

        prefixes = self.prepare_reasoner_prefixes(
            JointReasonerRequest(
                input_ids=reasoner_input_ids,
                attention_mask=reasoner_attention_mask,
                pixel_values=reasoner_pixel_values,
                image_grid_thw=reasoner_image_grid_thw,
                position_ids=reasoner_position_ids,
                mm_token_type_ids=reasoner_mm_token_type_ids,
            )
        )
        geometry_arguments = {}
        if geometry_points is not None or geometry_valid is not None:
            geometry_arguments["geometry_embedding"] = self.encode_geometry(geometry_points, geometry_valid)
        elif hasattr(self, "geometry_encoder"):
            raise ValueError("Point checkpoints require explicit same-frame geometry and validity")
        return self.generator._generate_actions_with_prefixes(
            video_values,
            text_emb=None,
            video_view_indices=video_view_indices,
            video_fps=video_fps,
            action_fps=action_fps,
            robot_names=robot_names,
            dataset_mlp_names=dataset_mlp_names,
            action_dim_mask=action_dim_mask,
            committed_action_prefix=committed_action_prefix,
            committed_action_prefix_lengths=committed_action_prefix_lengths,
            state=state,
            state_dim_mask=state_dim_mask,
            state_token_mask=state_token_mask,
            has_state=has_state,
            num_inference_steps=num_inference_steps,
            action_noise_multiplier=action_noise_multiplier,
            video_noise_multiplier=video_noise_multiplier,
            share_video_action_timestep=share_video_action_timestep,
            true_shared_base_sigma=true_shared_base_sigma,
            action_noise=action_noise,
            video_noise=video_noise,
            backbone_action_noise=backbone_action_noise,
            generator=generator,
            attention_prefixes=prefixes,
            **geometry_arguments,
            t5_text_conditioning_enabled=False,
            return_predicted_video=return_predicted_video,
            return_dict=return_dict,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.reasoner.eval()
        if getattr(self, "_keep_vae_in_eval", False):
            self.vae.eval()
        return self

    def prepare_for_inference(
        self,
        *,
        compile_vae_encode: bool = False,
    ) -> None:
        """Apply explicitly requested, numerically equivalent runtime setup."""

        if compile_vae_encode:
            self.generator.video_model._maybe_compile_vae_encode()

    @property
    def video_model(self):
        return self.generator.video_model

    @property
    def vae(self):
        return self.generator.vae

    @property
    def action_out_proj(self):
        return self.generator.action_out_proj

    def encode_video(self, video, view_indices):
        return self.generator.encode_video(video, view_indices)

    def component_manifest(self) -> dict[str, Any]:
        return {
            "schema": "humaniom.unified.components.v1",
            "family": "unified",
            "variant": self.config.unified_variant,
            "generator_variant": self.generator.config.vla_model_variant,
            "architecture_mode": self.config.architecture_mode,
            "execution_profile": self.config.execution_profile,
            "state_prefixes": {
                "reasoner": "reasoner.",
                "generator": "generator.",
                "bridges": "bridges.",
            },
            "reasoner_state": {
                "scope": "request",
                "use_cache": False,
                "persist_across_control_steps": False,
            },
            "source_mtp": {
                "active": False,
                "checkpoint_owned": False,
                "reason": "not part of the reviewed policy backbone",
            },
            "layer_map": list(self.config.reasoner_layer_map),
            "bridge_initialization": self.config.bridge_initialization,
        }


def _build_reasoner(config_values: dict[str, Any]) -> nn.Module:
    if not config_values:
        raise ValueError("Unified checkpoint is missing its Qwen child config")
    from humaniom.models.components.qwen_vl.qwen35_dependency import (
        require_qwen35_transformers,
    )
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    transformers_module = require_qwen35_transformers()
    model_type = str(config_values.get("model_type", ""))
    config_class = CONFIG_MAPPING[model_type]
    child_config = config_class.from_dict(dict(config_values))
    reasoner = transformers_module.AutoModelForMultimodalLM.from_config(child_config)
    bind_native_gated_delta(reasoner)
    return reasoner


def _validate_components(reasoner: nn.Module, generator: LTXVideoActionMoE) -> None:
    reasoner_config = getattr(reasoner, "config", None)
    if getattr(reasoner_config, "model_type", None) != "qwen3_5":
        raise ValueError("Unified requires a qwen3_5 reasoner")
    text_config = getattr(reasoner_config, "text_config", None)
    if int(getattr(text_config, "num_hidden_layers", 0)) != 24:
        raise ValueError("Unified requires 24 Qwen language layers")
    if int(getattr(text_config, "hidden_size", 0)) != 1024:
        raise ValueError("Unified requires Qwen hidden size 1024")
    if int(generator.config.transformer_num_layers) != 28:
        raise ValueError("Unified requires 28 LTX blocks")
    if int(generator.video_hidden_size) != 2048:
        raise ValueError("Unified requires LTX hidden size 2048")


def _freeze_t5_text_conditioning(generator: LTXVideoActionMoE) -> None:
    transformer = generator.video_model.transformer
    transformer.caption_projection.requires_grad_(False)
    for block in transformer.transformer_blocks:
        block.attn2.requires_grad_(False)


__all__ = ["UnifiedQwen35LTXMoEModel"]
