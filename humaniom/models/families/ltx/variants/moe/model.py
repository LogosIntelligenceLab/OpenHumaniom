"""Internal LTX video-action MoE model."""

from __future__ import annotations

from dataclasses import replace
import warnings

import torch
from torch import nn
from humaniom.models.capabilities.spatial_alignment import VideoTokenCaptureRequest
from transformers.modeling_utils import PreTrainedModel

from humaniom.models.capabilities.video_action_outputs import (
    VideoActionGenerationOutput,
)
from humaniom.models.families.ltx.action.projections import (
    LTXActionTokenMLP,
    LTXCategorySpecificLinear,
    LTXDatasetAwareTokenMLP,
    initialize_partial_identity,
)
from humaniom.models.families.ltx.backbone.coordinates import (
    build_coordinates_from_latent_layout,
)
from humaniom.models.families.ltx.backbone.ltx_video_assembly import LTXVideoBackbone
from humaniom.models.families.ltx.components.rotary import build_action_rotary_embedding, normalize_sample_fps
from humaniom.models.families.ltx.components.rtc import (
    condition_actions_on_committed_prefix,
    prepare_committed_action_prefix,
    rtc_clean_action_timestep,
)
from humaniom.models.families.ltx.configuration_ltx_video_action import (
    LTXVideoActionConfig,
)
from humaniom.models.families.ltx.components.scheduler import (
    LTXFlowMatchEulerScheduler,
    LTXSchedulerConfig,
)
from humaniom.models.families.ltx.components.transformer import (
    LTXAttentionPrefix,
)
from humaniom.models.families.ltx.conditioning.state import append_state_context, build_state_conditioning_module, encode_state
from humaniom.models.families.ltx.variants.moe.block import (
    LTXFP32LayerNorm,
    LTXMoEActionBlock,
)
from humaniom.models.families.ltx.video_action.outputs import LTXVideoActionOutput


def _materialize_for_autograd(
    tensor: torch.Tensor | None,
) -> torch.Tensor | None:
    """Clone inference-mode inputs before trainable layers save them."""

    if tensor is not None and torch.is_inference(tensor):
        return tensor.clone()
    return tensor


class LTXVideoActionMoEModel(PreTrainedModel):
    """Complete LTX MoE model behind the stable public facade."""

    config_class = LTXVideoActionConfig
    main_input_name = "future_noisy_latents"
    _no_split_modules = [
        "LTXVideoTransformerBlock",
        "LTXMoEActionBlock",
        "LTXVideoResnetBlock3d",
    ]

    def __init__(self, config: LTXVideoActionConfig) -> None:
        super().__init__(config)
        self.video_model = LTXVideoBackbone(config)
        self.video_hidden_size = int(config.transformer_num_attention_heads) * int(
            config.transformer_attention_head_dim
        )
        self.action_hidden_size = int(config.action_hidden_size)
        self.dataset_specific_mlp_enabled = bool(config.dataset_specific_mlp_enabled)
        self.dataset_mlp_vocab = list(config.dataset_mlp_vocab)
        self._dataset_mlp_name_to_idx = {
            name: index for index, name in enumerate(self.dataset_mlp_vocab)
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(config.action_initialization_seed))
            self._build_scratch_action_modules()
            if self.video_model.view_embedding is not None:
                nn.init.trunc_normal_(
                    self.video_model.view_embedding.weight,
                    std=0.02,
                )
            self.state_to_text = (
                None if (config.vla_model_variant == "motion_parallel"
                         or config.state_conditioning_mode in {"action", "action_prefix"})
                else build_state_conditioning_module(config)
            )
            self.state_to_action = (
                build_state_conditioning_module(config, output_dim=self.action_hidden_size)
                if config.vla_model_variant in {"moe_parallel", "motion_parallel"} and config.state_conditioning_mode in {"action", "action_prefix"}
                else None
            )
        # ``post_init`` would reinitialize the checkpoint-compatible LTX
        # transformer and VAE, so every module performs its own initialization.
        # Transformers 5 expects this post-init-owned mapping during
        # ``from_pretrained`` even when the model has no tied weights.
        self.all_tied_weights_keys = {}
        self._compiled_dit_forward = None
        self._gradient_checkpointing_skip_last_layers = 0
        self._joint_blocks_compiled = False

    def _build_scratch_action_modules(self) -> None:
        action_dim = int(self.config.action_dim)
        hidden = self.action_hidden_size
        if self.dataset_specific_mlp_enabled:
            categories = self.config.num_projection_rows
            self.action_to_token = LTXDatasetAwareTokenMLP(
                categories,
                action_dim,
                hidden * 4,
                hidden,
            )
            self.action_out_proj: nn.Module = LTXCategorySpecificLinear(
                categories,
                hidden,
                action_dim,
            )
        else:
            self.action_to_token = LTXActionTokenMLP(
                action_dim,
                hidden * 4,
                hidden,
            )
            self.action_out_proj = nn.Linear(hidden, action_dim)
        with torch.no_grad():
            self.action_out_proj.weight.zero_()
            if self.action_out_proj.bias is not None:
                self.action_out_proj.bias.zero_()
        self.action_t_proj: nn.Module = nn.Identity()
        if hidden != self.video_hidden_size:
            self.action_t_proj = nn.Linear(
                self.video_hidden_size,
                hidden,
                bias=False,
            )
            initialize_partial_identity(self.action_t_proj)
        self.action_timestep_norm = LTXFP32LayerNorm(
            hidden,
            eps=1e-6,
            elementwise_affine=True,
        )
        self.action_pos_emb = nn.Parameter(
            torch.empty(int(self.config.action_pos_emb_max_t), hidden)
        )
        nn.init.trunc_normal_(self.action_pos_emb, std=0.02)
        self.action_out_norm = LTXFP32LayerNorm(
            hidden,
            eps=1e-6,
            elementwise_affine=True,
        )
        self.robot_embedding = None
        if bool(self.config.robot_embed_enabled):
            # Preserve the seeded initialization sequence for downstream action blocks.
            weight = nn.Parameter(torch.empty(1, hidden))
            nn.init.normal_(weight)
            self.robot_embedding = nn.ParameterDict({"weight": weight})
            nn.init.trunc_normal_(self.robot_embedding.weight, std=0.02)
        self.action_blocks = nn.ModuleList(
            [
                LTXMoEActionBlock(
                    action_hidden_size=hidden,
                    video_hidden_size=self.video_hidden_size,
                    mlp_ratio=float(self.config.action_mlp_ratio),
                )
                for _ in range(int(self.config.action_num_layers))
            ]
        )

    @property
    def device(self) -> torch.device:
        return self.video_model.device

    @property
    def vae(self) -> nn.Module:
        """Expose the shared Trainer VAE casting contract."""

        return self.video_model.vae

    def action_initialization_manifest(self) -> dict:
        """Return the checkpoint-local action initialization provenance."""

        return {
            "schema": "humaniom.ltx_action_initialization.v1",
            "mode": str(self.config.action_initialization),
            "seed": int(self.config.action_initialization_seed),
            "initializer_version": str(self.config.action_initializer_version),
        }

    def encode_video(
        self,
        video: torch.Tensor | None,
        view_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Expose the model-neutral Trainer video encoding contract."""

        if video is None or int(video.shape[2]) == 0:
            return None, None
        return self.video_model.encode_multiview_video(video, view_indices)

    @staticmethod
    def _normalize_action_dim_mask(
        action_dim_mask: torch.Tensor | None,
        *,
        batch_size: int,
        action_dim: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if action_dim_mask is None:
            return None, None
        mask = action_dim_mask.to(device=device, dtype=torch.bool)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if tuple(mask.shape) != (int(batch_size), int(action_dim)):
            raise ValueError("action_dim_mask must be [B,D]")
        return mask, ~mask.any(dim=1)

    def _dataset_ids(
        self,
        names: list[str] | None,
        *,
        batch_size: int,
        device: torch.device,
        inactive_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if names is None or len(names) != int(batch_size):
            raise ValueError(
                "dataset_mlp_names must match the batch for dataset-specific MLP"
            )
        inactive = None
        if inactive_mask is not None:
            inactive = inactive_mask.to(
                device=device,
                dtype=torch.bool,
            ).reshape(-1)
            if int(inactive.shape[0]) != int(batch_size):
                raise ValueError(
                    "inactive_mask must match the batch for dataset-specific MLP"
                )
        fallback_index = 0 if self.dataset_mlp_vocab else None
        indices: list[int] = []
        missing: list[str] = []
        for row_index, name in enumerate(names):
            key = "" if name is None else str(name).strip()
            index = self._dataset_mlp_name_to_idx.get(key)
            if index is not None:
                indices.append(int(index))
                continue
            if (
                inactive is not None
                and bool(inactive[row_index].item())
                and fallback_index is not None
            ):
                indices.append(int(fallback_index))
                continue
            missing.append(key or "<missing>")
        if missing:
            raise ValueError(
                f"Unknown checkpoint-local dataset MLP identity: {sorted(set(missing))}"
            )
        return torch.tensor(indices, device=device, dtype=torch.long)

    def _robot_condition(
        self,
        names: list[str] | None,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if self.robot_embedding is None:
            return None
        identity = self.config.robot_identity
        if names is not None and (len(names) != batch_size or any(name != identity for name in names)):
            raise ValueError("Batch robot identity differs from the single-robot checkpoint")
        return self.robot_embedding.weight.to(device=device, dtype=dtype).expand(batch_size, -1)

    def _action_timestep_embedding(
        self,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        if timestep.ndim == 0:
            timestep = timestep.reshape(1, 1)
        elif timestep.ndim == 1:
            timestep = timestep.unsqueeze(1)
        elif timestep.ndim != 2:
            raise ValueError("action_timestep must be [B] or [B,T]")
        batch_size, steps = timestep.shape
        dtype = (
            next(self.action_t_proj.parameters()).dtype
            if any(True for _ in self.action_t_proj.parameters())
            else next(self.action_to_token.parameters()).dtype
        )
        embedding = self.video_model.transformer.time_embed.emb(
            timestep.flatten(),
            batch_size=int(batch_size),
            hidden_dtype=dtype,
        )
        embedding = embedding.reshape(
            int(batch_size),
            int(steps),
            self.video_hidden_size,
        )
        return self.action_timestep_norm(self.action_t_proj(embedding))

    def _embed_actions(
        self,
        actions: torch.Tensor,
        timestep: torch.Tensor,
        *,
        robot_names: list[str] | None,
        dataset_mlp_names: list[str] | None,
        action_dim_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if actions.ndim != 3:
            raise ValueError("future_noisy_actions must be [B,T,D]")
        batch_size, steps, action_dim = actions.shape
        if int(steps) > int(self.action_pos_emb.shape[0]):
            raise ValueError("Action horizon exceeds action_pos_emb_max_t")
        actions = actions.to(dtype=next(self.action_to_token.parameters()).dtype)
        dim_mask, inactive = self._normalize_action_dim_mask(
            action_dim_mask,
            batch_size=int(batch_size),
            action_dim=int(action_dim),
            device=actions.device,
        )
        if dim_mask is not None:
            actions = actions * dim_mask[:, None].to(actions)
        dataset_ids = None
        if self.dataset_specific_mlp_enabled:
            dataset_ids = self._dataset_ids(
                dataset_mlp_names,
                batch_size=int(batch_size),
                device=actions.device,
                inactive_mask=inactive,
            )
            tokens = self.action_to_token(actions, dataset_ids)
        else:
            tokens = self.action_to_token(actions)
        condition = self._action_timestep_embedding(
            timestep.to(device=actions.device, dtype=torch.float32)
        )
        if int(condition.shape[1]) not in (1, int(steps)):
            raise ValueError("Action timestep length must be one or action horizon")
        position = self.action_pos_emb[:steps][None].to(tokens)
        tokens = tokens + condition + position
        condition_out = condition[:, 0] if int(condition.shape[1]) == 1 else condition
        robot = self._robot_condition(
            robot_names,
            batch_size=int(batch_size),
            device=actions.device,
            dtype=condition_out.dtype,
        )
        if robot is not None:
            condition_out = (
                condition_out + robot
                if condition_out.ndim == 2
                else condition_out + robot[:, None]
            )
        if inactive is not None and bool(inactive.any()):
            tokens = tokens.masked_fill(inactive[:, None, None], 0)
            condition_out = condition_out.masked_fill(
                inactive[:, None]
                if condition_out.ndim == 2
                else inactive[:, None, None],
                0,
            )
        return tokens, condition_out, dataset_ids

    def forward_action_only(
        self, *, future_noisy_actions: torch.Tensor, action_timestep: torch.Tensor,
        attention_prefixes: tuple[LTXAttentionPrefix | None, ...] | None,
        action_fps: torch.Tensor | float | None = None,
        robot_names: list[str] | None = None, dataset_mlp_names: list[str] | None = None,
        action_dim_mask: torch.Tensor | None = None, state: torch.Tensor | None = None,
        state_dim_mask: torch.Tensor | None = None, state_token_mask: torch.Tensor | None = None,
        has_state: torch.Tensor | None = None,
    ) -> LTXVideoActionOutput:
        """Predict [B,H,A] action flow from clean state and layer prefixes.

        State validity masks exclude missing dimensions. No image, VAE, video
        tokens or video branch participate; existing checkpoint weights are reused.
        """
        if (self.config.vla_model_variant != "moe_parallel" or not self.config.state_input_enabled
                or self.config.state_conditioning_mode != "action_prefix"):
            raise ValueError("Text/state motion requires the MoE action expert and clean state prefix")
        if state is None or state_dim_mask is None or has_state is None or not bool(has_state.all()):
            raise ValueError("Text/state motion requires an explicit current state and validity mask")
        blocks = self.video_model.transformer.transformer_blocks
        if len(self.action_blocks) != len(blocks):
            raise ValueError("Action-only execution requires one action expert per shared attention layer")
        if attention_prefixes is None or len(attention_prefixes) != len(blocks):
            raise ValueError("Text/state motion requires one explicit Reasoner prefix slot per layer")
        tokens, condition, dataset_ids = self._embed_actions(future_noisy_actions, action_timestep,
            robot_names=robot_names, dataset_mlp_names=dataset_mlp_names, action_dim_mask=action_dim_mask)
        state_tokens, _ = encode_state(self, tokens, self.state_to_action, state=state,
            state_dim_mask=state_dim_mask, state_token_mask=state_token_mask, has_state=has_state,
            retain_missing_token=True)
        if condition.ndim == 3:
            if not torch.equal(action_timestep, action_timestep[:, :1].expand_as(action_timestep)):
                raise ValueError("Action-only state prefix requires one shared timestep per motion chunk")
            condition = torch.cat([condition[:, :1], condition], dim=1)
        tokens = torch.cat([state_tokens, tokens], dim=1)
        fps = normalize_sample_fps(self.config.rope_action_fps if action_fps is None else action_fps,
            batch_size=len(tokens), device=tokens.device, name="action_fps")
        rotary = build_action_rotary_embedding(self.video_model.transformer.rope, tokens,
            action_fps=fps, state_prefix_length=1)
        for index, (video_block, action_block) in enumerate(zip(blocks, self.action_blocks)):
            kwargs = dict(video_block=video_block, action_condition=condition,
                attention_prefix=attention_prefixes[index], action_rotary_embedding=rotary)
            if self._should_checkpoint_joint_layer(index):
                tokens = torch.utils.checkpoint.checkpoint(
                    action_block.forward_action_only, action_tokens=tokens, use_reentrant=False, **kwargs)
            else:
                tokens = action_block.forward_action_only(action_tokens=tokens, **kwargs)
        tokens = tokens[:, 1:]
        normalized = self.action_out_norm(tokens)
        output = (self.action_out_proj(normalized, dataset_ids)
                  if self.dataset_specific_mlp_enabled else self.action_out_proj(normalized))
        output = output.to(future_noisy_actions)
        if action_dim_mask is not None:
            mask = action_dim_mask.to(output)
            if mask.ndim == 1:
                mask = mask[None]
            output = output * mask[:, None]
        return LTXVideoActionOutput(pred_action_flow=output, action_tokens=tokens)

    @torch.no_grad()
    def generate_action_only(
        self, *, attention_prefixes: tuple[LTXAttentionPrefix | None, ...] | None,
        state: torch.Tensor, state_dim_mask: torch.Tensor, has_state: torch.Tensor,
        state_token_mask: torch.Tensor | None = None, action_fps: torch.Tensor | float | None = None,
        robot_names: list[str] | None = None, dataset_mlp_names: list[str] | None = None,
        action_dim_mask: torch.Tensor | None = None, num_inference_steps: int = 50,
        action_noise: torch.Tensor | None = None, generator: torch.Generator | None = None,
    ) -> VideoActionGenerationOutput:
        """Generate [B,H,A] motion on the action device using fixed layer prefixes.

        The checkpoint owns horizon H; the denoising step count is independent.
        Current state is clean context. Invalid action dimensions remain zero;
        no future reference or video is read, and no gradients are recorded.
        """
        if type(num_inference_steps) is not int or num_inference_steps < 1:
            raise ValueError("Action denoising requires a positive integer step count")
        parameter = next(self.action_to_token.parameters())
        batch = len(state)
        shape = (batch, int(self.config.future_action_steps), int(self.config.action_dim))
        if action_noise is None:
            noise = torch.randn(shape, device=parameter.device, dtype=torch.float32, generator=generator)
        else:
            if tuple(action_noise.shape) != shape or not bool(torch.isfinite(action_noise).all()):
                raise ValueError("Explicit motion noise differs from the checkpoint action shape")
            noise = action_noise.to(device=parameter.device, dtype=torch.float32)
        scheduler_config = LTXSchedulerConfig(num_train_timesteps=int(self.config.scheduler_num_train_timesteps),
            use_dynamic_shifting=False, shift=float(self.config.action_snr_shift), shift_terminal=0.,
            inference_sigma_endpoint="training")
        scheduler = LTXFlowMatchEulerScheduler(scheduler_config)
        scheduler.set_timesteps(num_inference_steps, image_seq_len=shape[1], device=parameter.device)
        training_schedule = LTXFlowMatchEulerScheduler(replace(scheduler_config, inference_sigma_endpoint="inverse_num_steps"))
        training_schedule.set_timesteps(scheduler_config.num_train_timesteps, image_seq_len=shape[1], device=parameter.device)
        actions = noise * float(self.config.action_noise_multiplier) * scheduler.sigmas[0]
        mask = None if action_dim_mask is None else action_dim_mask.to(device=actions.device, dtype=torch.bool)
        if mask is not None:
            if mask.ndim == 1:
                mask = mask[None].expand(batch, -1)
            actions = actions.masked_fill(~mask[:, None], 0)
        for timestep in scheduler.timesteps:
            index = (training_schedule.timesteps - timestep).abs().argmin().float().expand(batch)
            output = self.forward_action_only(future_noisy_actions=actions.to(parameter.dtype), action_timestep=index,
                attention_prefixes=attention_prefixes, state=state, state_dim_mask=state_dim_mask,
                state_token_mask=state_token_mask, has_state=has_state, action_fps=action_fps,
                robot_names=robot_names, dataset_mlp_names=dataset_mlp_names, action_dim_mask=mask)
            actions = scheduler.step(output.pred_action_flow, timestep, actions)
        return VideoActionGenerationOutput(action_values=actions)

    def _prepare_text(
        self,
        text_emb: torch.Tensor | None,
        text_attention_mask: torch.Tensor | None,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if text_emb is None:
            text_emb = torch.zeros(
                batch_size,
                1,
                int(self.config.transformer_caption_channels),
                device=device,
                dtype=dtype,
            )
        else:
            text_emb = text_emb.to(device=device, dtype=dtype)
        if text_attention_mask is None:
            text_attention_mask = text_emb.float().abs().any(dim=-1)
            empty_rows = ~text_attention_mask.any(dim=1)
            if bool(empty_rows.any()):
                text_attention_mask[empty_rows, 0] = True
        else:
            text_attention_mask = text_attention_mask.to(
                device=device,
                dtype=torch.bool,
            )
        if tuple(text_attention_mask.shape) != tuple(text_emb.shape[:2]):
            raise ValueError("text_attention_mask must match text token axes")
        return text_emb, text_attention_mask

    @staticmethod
    def _video_token_timesteps(
        timestep: torch.Tensor,
        latent_view_indices: torch.Tensor | None,
        *,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Apply the native LTX zero-timestep image-conditioning contract.

        LTX image-to-video does not merely replace the first latent after each
        scheduler update. The transformer also receives timestep zero for
        every spatial token belonging to the first latent frame of each view.
        The remaining tokens receive the sampled flow timestep.
        """

        timestep = timestep.to(device=device, dtype=torch.float32)
        tokens_per_frame = int(height) * int(width)
        token_count = int(num_frames) * tokens_per_frame
        if timestep.ndim == 0:
            timestep = timestep.expand(int(batch_size))
        if timestep.ndim == 1:
            if int(timestep.shape[0]) != int(batch_size):
                raise ValueError("future_timestep batch dimension mismatch")
            latent_timesteps = (
                timestep[:, None]
                .expand(
                    int(batch_size),
                    int(num_frames),
                )
                .clone()
            )
        elif timestep.ndim == 2:
            if int(timestep.shape[0]) != int(batch_size):
                raise ValueError("future_timestep batch dimension mismatch")
            if int(timestep.shape[1]) == 1:
                latent_timesteps = timestep.expand(
                    int(batch_size),
                    int(num_frames),
                ).clone()
            elif int(timestep.shape[1]) == int(num_frames):
                latent_timesteps = timestep.clone()
            elif int(timestep.shape[1]) == token_count:
                return timestep
            else:
                raise ValueError(
                    "future_timestep must be [B], [B,1], [B,T_latent], "
                    "or [B,T_latent*H*W]"
                )
        else:
            raise ValueError(
                "future_timestep must be scalar, one-dimensional, or two-dimensional"
            )

        condition_mask = torch.zeros(
            (int(batch_size), int(num_frames)),
            device=device,
            dtype=torch.bool,
        )
        condition_mask[:, 0] = True
        if latent_view_indices is not None:
            view_indices = latent_view_indices.to(device=device)
            if tuple(view_indices.shape) != (
                int(batch_size),
                int(num_frames),
            ):
                raise ValueError("future_latent_view_indices must match latent time")
            condition_mask[:, 1:] = view_indices[:, 1:] != view_indices[:, :-1]
        latent_timesteps.masked_fill_(condition_mask, 0.0)
        return latent_timesteps.repeat_interleave(tokens_per_frame, dim=1)

    def _maybe_compile_dit(self) -> None:
        """Compile the joint video/action block runner when requested."""

        if not bool(getattr(self.config, "compile_dit", False)):
            return
        if self._compiled_dit_forward is None:
            options = {"triton.cudagraphs": False}
            if bool(getattr(self, "_compile_dit_eager_numerics", False)):
                # These patches belong to this compiled callable, not the process.
                options.update(emulate_precision_casts=True, fallback_random=True)
            self._compiled_dit_forward = torch.compile(
                self._run_joint_dit_blocks,
                fullgraph=False,
                options=options,
            )

    def _maybe_compile_joint_blocks(self, enabled: bool) -> None:
        """Compile paired blocks without wrapping modules or checkpoint closures."""
        if not enabled or self._joint_blocks_compiled:
            return
        if bool(getattr(self.config, "compile_dit", False)):
            raise ValueError("Regional and whole-loop compilation are mutually exclusive")
        for block in self.action_blocks:
            block.forward = torch.compile(
                block.forward,
                fullgraph=False,
                options={"triton.cudagraphs": False,
                         "emulate_precision_casts": True, "fallback_random": True},
            )
        self._joint_blocks_compiled = True

    def _should_checkpoint_joint_layer(self, layer_index: int) -> bool:
        """Retain activations for an explicit training-only tail policy."""

        transformer = self.video_model.transformer
        checkpointed_layers = len(transformer.transformer_blocks) - int(
            self._gradient_checkpointing_skip_last_layers
        )
        return bool(
            self.training
            and transformer.gradient_checkpointing
            and int(layer_index) < checkpointed_layers
        )

    def _run_joint_dit_blocks(
        self,
        video_tokens: torch.Tensor,
        action_tokens: torch.Tensor | None,
        encoder_hidden_states: torch.Tensor,
        video_temb: torch.Tensor,
        action_condition: torch.Tensor | None,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        text_attention_bias: torch.Tensor | None,
        cross_view_indices: torch.Tensor | None,
        cross_view_layout_plan,
        *,
        attention_prefixes: (
            tuple[LTXAttentionPrefix | None, ...] | None
        ) = None,
        t5_text_conditioning_enabled: bool = True,
        action_fps: torch.Tensor | None = None,
        num_frames: int,
        height: int,
        width: int,
        skip_action_branch: bool,
        video_token_capture: VideoTokenCaptureRequest | None = None,
    ) -> tuple:

        """Run the jointly orchestrated DiT, action, and cross-view layers."""

        transformer = self.video_model.transformer
        captured = []

        def capture_layer(index, tokens):
            if video_token_capture is not None and index in video_token_capture.layers:
                captured.append(video_token_capture.gather(tokens))
        rotary = (rotary_cos, rotary_sin)
        action_rotary = None
        if not skip_action_branch:
            action_rotary = build_action_rotary_embedding(
                transformer.rope,
                action_tokens,
                action_fps=self.config.rope_action_fps if action_fps is None else action_fps,
                state_prefix_length=int(self.state_to_action is not None
                    and self.config.state_conditioning_mode == "action_prefix"),
            )
        for index, video_block in enumerate(transformer.transformer_blocks):
            attention_prefix = (
                None
                if attention_prefixes is None
                else attention_prefixes[index]
            )
            if index < len(self.action_blocks):
                action_block = self.action_blocks[index]
                if (
                    self._should_checkpoint_joint_layer(index)
                    and (
                        bool(skip_action_branch)
                        or (action_tokens is not None and action_condition is not None)
                    )
                ):

                    def checkpointed_block(
                        current_video_tokens,
                        current_action_tokens,
                        current_encoder_hidden_states,
                        current_video_temb,
                        current_action_condition,
                        current_rotary_cos,
                        current_rotary_sin,
                        current_action_rotary_cos,
                        current_action_rotary_sin,
                        current_attention_bias,
                        current_prefix_key,
                        current_prefix_value,
                        current_prefix_mask,
                        action_block=action_block,
                        video_block=video_block,
                        skip_action_branch=bool(skip_action_branch),
                    ):
                        current_prefix = None
                        if current_prefix_key is not None:
                            current_prefix = LTXAttentionPrefix(
                                key=current_prefix_key,
                                value=current_prefix_value,
                                attention_mask=current_prefix_mask,
                            )
                        return action_block(
                            video_block=video_block,
                            video_tokens=current_video_tokens,
                            action_tokens=current_action_tokens,
                            encoder_hidden_states=current_encoder_hidden_states,
                            video_temb=current_video_temb,
                            action_condition=current_action_condition,
                            rotary_embedding=(
                                current_rotary_cos,
                                current_rotary_sin,
                            ),
                            encoder_attention_mask=current_attention_bias,
                            skip_action_branch=skip_action_branch,
                            attention_prefix=current_prefix,
                            t5_text_conditioning_enabled=(
                                t5_text_conditioning_enabled
                            ),
                            **({"action_rotary_embedding": (
                                current_action_rotary_cos, current_action_rotary_sin
                            )} if current_action_rotary_cos is not None else {}),
                        )

                    video_tokens, action_tokens = (
                        torch.utils.checkpoint.checkpoint(
                            checkpointed_block,
                            video_tokens,
                            action_tokens,
                            encoder_hidden_states,
                            video_temb,
                            action_condition,
                            rotary_cos,
                            rotary_sin,
                            None if action_rotary is None else action_rotary[0],
                            None if action_rotary is None else action_rotary[1],
                            text_attention_bias,
                            (
                                None
                                if attention_prefix is None
                                else attention_prefix.key
                            ),
                            (
                                None
                                if attention_prefix is None
                                else attention_prefix.value
                            ),
                            (
                                None
                                if attention_prefix is None
                                else attention_prefix.attention_mask
                            ),
                            use_reentrant=False,
                        )
                    )
                else:
                    video_tokens, action_tokens = action_block(
                        video_block=video_block,
                        video_tokens=video_tokens,
                        action_tokens=action_tokens,
                        encoder_hidden_states=encoder_hidden_states,
                        video_temb=video_temb,
                        action_condition=action_condition,
                        rotary_embedding=rotary,
                        encoder_attention_mask=text_attention_bias,
                        skip_action_branch=bool(skip_action_branch),
                        attention_prefix=attention_prefix,
                        t5_text_conditioning_enabled=(
                            t5_text_conditioning_enabled
                        ),
                        **({"action_rotary_embedding": action_rotary}
                           if action_rotary is not None else {}),
                    )
            elif (
                attention_prefix is not None
                or not t5_text_conditioning_enabled
            ):
                video_tokens, _, _ = (
                    video_block.forward_with_exposed_kv(
                        hidden_states=video_tokens,
                        encoder_hidden_states=encoder_hidden_states,
                        temb=video_temb,
                        image_rotary_emb=rotary,
                        encoder_attention_mask=text_attention_bias,
                        attention_prefix=attention_prefix,
                        t5_text_conditioning_enabled=(
                            t5_text_conditioning_enabled
                        ),
                    )
                )
            else:
                video_tokens = video_block(
                    video_tokens,
                    encoder_hidden_states,
                    video_temb,
                    rotary,
                    text_attention_bias,
                )


            cross_view_position = self.video_model._cross_view_block_positions.get(
                index
            )
            if (
                cross_view_position is None
                or self.video_model.cross_view_blocks is None
            ):
                capture_layer(index, video_tokens)
                continue
            cross_view_block = self.video_model.cross_view_blocks[cross_view_position]
            if (
                self.training
                and bool(transformer.gradient_checkpointing)
                and cross_view_indices is not None
            ):

                def checkpointed_cross_view(
                    current_video_tokens,
                    current_view_indices,
                    cross_view_block=cross_view_block,
                ):
                    return cross_view_block(
                        current_video_tokens,
                        current_view_indices,
                        num_frames=int(num_frames),
                        height=int(height),
                        width=int(width),
                        layout_plan=cross_view_layout_plan,
                    )

                video_tokens = torch.utils.checkpoint.checkpoint(
                    checkpointed_cross_view,
                    video_tokens,
                    cross_view_indices,
                    use_reentrant=False,
                )
            else:
                video_tokens = cross_view_block(
                    video_tokens,
                    cross_view_indices,
                    num_frames=int(num_frames),
                    height=int(height),
                    width=int(width),
                    layout_plan=cross_view_layout_plan,
                )
            capture_layer(index, video_tokens)
        result = (video_tokens, action_tokens)
        if video_token_capture is not None:
            result += (torch.stack(captured, dim=1),)
        return result

    def _execute_joint_dit_blocks(self, *args, **kwargs):
        """Use the compiled joint runner during training with eager fallback."""

        compiled = (
            self._compiled_dit_forward
            if (
                self.training
                and torch.is_grad_enabled()
                and (
                    (
                        kwargs.get("attention_prefixes") is None
                        and kwargs.get("t5_text_conditioning_enabled", True)
                    )
                    or bool(getattr(self, "_allow_conditioned_dit_compile", False))
                )
            )
            else None
        )
        if compiled is None:
            return self._run_joint_dit_blocks(*args, **kwargs)
        try:
            return compiled(*args, **kwargs)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            warnings.warn(
                "Compiled LTX joint DiT execution failed; falling back to "
                f"eager execution for this process: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            self._compiled_dit_forward = None
            return self._run_joint_dit_blocks(*args, **kwargs)

    def forward(
        self,
        future_noisy_latents: torch.Tensor,
        future_timestep: torch.Tensor,
        future_noisy_actions: torch.Tensor,
        action_timestep: torch.Tensor,
        *,
        action_sigma: torch.Tensor | None = None,
        committed_action_prefix: torch.Tensor | None = None,
        committed_action_prefix_lengths: torch.Tensor | None = None,
        video_fps: torch.Tensor | float | None = None,
        action_fps: torch.Tensor | float | None = None,
        text_emb: torch.Tensor | None = None,
        text_attention_mask: torch.Tensor | None = None,
        future_latent_view_indices: torch.Tensor | None = None,
        robot_names: list[str] | None = None,
        dataset_mlp_names: list[str] | None = None,
        action_dim_mask: torch.Tensor | None = None,
        state: torch.Tensor | None = None,
        state_dim_mask: torch.Tensor | None = None,
        state_token_mask: torch.Tensor | None = None,
        has_state: torch.Tensor | None = None,
        retrieved_memory_tokens: torch.Tensor | None = None,
        retrieved_memory_mask: torch.Tensor | None = None,
        retrieved_memory_view_ids: torch.Tensor | None = None,
        retrieved_memory_rope_positions: torch.Tensor | None = None,
        future_cross_view_latent_indices: torch.Tensor | None = None,
        geometry_embedding: torch.Tensor | None = None,
        skip_action_branch: bool = False,
        backbone_noisy_actions: torch.Tensor | None = None,
        backbone_action_timestep: torch.Tensor | None = None,
        attention_prefixes: (
            tuple[LTXAttentionPrefix | None, ...] | None
        ) = None,
        t5_text_conditioning_enabled: bool = True,
        return_dict: bool = True,
        video_token_capture: VideoTokenCaptureRequest | None = None,
    ) -> LTXVideoActionOutput | tuple:
        """Run LTX video flow and the directional scratch action branch."""

        del (
            action_sigma,
            retrieved_memory_tokens,
            retrieved_memory_mask,
            retrieved_memory_view_ids,
            retrieved_memory_rope_positions,
        )
        # Caption attention is needed only for text or caption-space state.
        context_attention_enabled = bool(t5_text_conditioning_enabled or self.state_to_text is not None)
        latents = _materialize_for_autograd(future_noisy_latents)
        future_timestep = _materialize_for_autograd(future_timestep)
        future_noisy_actions = _materialize_for_autograd(future_noisy_actions)
        action_timestep = _materialize_for_autograd(action_timestep)
        committed_prefix = prepare_committed_action_prefix(
            future_noisy_actions,
            _materialize_for_autograd(committed_action_prefix),
            committed_action_prefix_lengths,
        )
        if committed_prefix is not None:
            if (self.config.share_video_action_timestep or self.config.true_shared_base_sigma):
                raise ValueError("LTX committed actions require the independent schedule-index time contract")
            if skip_action_branch or backbone_noisy_actions is not None or backbone_action_timestep is not None:
                raise ValueError("Committed actions require the standard active action branch")
            future_noisy_actions, action_timestep = condition_actions_on_committed_prefix(
                future_noisy_actions, action_timestep, committed_prefix,
                clean_timestep=rtc_clean_action_timestep(int(self.config.scheduler_num_train_timesteps)),
            )
        text_emb = _materialize_for_autograd(text_emb)
        text_attention_mask = _materialize_for_autograd(text_attention_mask)
        future_latent_view_indices = _materialize_for_autograd(
            future_latent_view_indices
        )
        future_cross_view_latent_indices = _materialize_for_autograd(
            future_cross_view_latent_indices
        )
        action_dim_mask = _materialize_for_autograd(action_dim_mask)
        backbone_noisy_actions = _materialize_for_autograd(backbone_noisy_actions)
        backbone_action_timestep = _materialize_for_autograd(backbone_action_timestep)
        if latents is None:
            raise ValueError("future_noisy_latents must not be None")
        if latents.ndim != 5:
            raise ValueError("future_noisy_latents must be [B,C,T,H,W]")
        batch_size, _, num_frames, height, width = latents.shape
        transformer = self.video_model.transformer
        if attention_prefixes is not None:
            if len(attention_prefixes) != len(transformer.transformer_blocks):
                raise ValueError(
                    "attention_prefixes must contain one entry per LTX block"
                )
            if not all(
                prefix is None or isinstance(prefix, LTXAttentionPrefix)
                for prefix in attention_prefixes
            ):
                raise TypeError(
                    "attention_prefixes entries must be LTXAttentionPrefix or None"
                )
        model_dtype = next(transformer.parameters()).dtype
        latents = latents.to(dtype=model_dtype)
        video_tokens, _ = self.video_model.pack_video_tokens(
            latents,
            future_latent_view_indices,
        )
        sample_action_fps = None
        sample_video_fps = normalize_sample_fps(
            self.config.video_fps if video_fps is None else video_fps,
            batch_size=int(batch_size), device=video_tokens.device, name="video_fps",
        )
        if not skip_action_branch:
            sample_action_fps = normalize_sample_fps(
                self.config.rope_action_fps if action_fps is None else action_fps,
                batch_size=int(batch_size), device=video_tokens.device, name="action_fps",
            )
        coordinates = build_coordinates_from_latent_layout(
            future_latent_view_indices,
            batch_size=int(batch_size),
            num_frames=int(num_frames),
            height=int(height),
            width=int(width),
            device=video_tokens.device,
            video_fps=int(self.config.video_fps),
            temporal_compression_ratio=int(
                self.video_model.vae.temporal_compression_ratio
            ),
            spatial_compression_ratio=int(
                self.video_model.vae.spatial_compression_ratio
            ),
            synchronize_views=True,
            sample_video_fps=sample_video_fps,
        )
        if not t5_text_conditioning_enabled:
            # Unified consumes language through Qwen prefixes, never through
            # T5 or caller-supplied text tensors. Caption-space state may use attn2.
            text_emb = torch.empty((batch_size, 0, self.config.transformer_caption_channels),
                                   device=video_tokens.device, dtype=model_dtype)
            text_attention_mask = torch.empty((batch_size, 0), device=video_tokens.device, dtype=torch.bool)
        else:
            text_emb, text_attention_mask = self._prepare_text(
                text_emb,
                text_attention_mask,
                batch_size=int(batch_size),
                device=video_tokens.device,
                dtype=model_dtype,
            )
        text_emb, text_attention_mask = append_state_context(
            self, text_emb, text_attention_mask, state=_materialize_for_autograd(state),
            state_dim_mask=_materialize_for_autograd(state_dim_mask),
            state_token_mask=_materialize_for_autograd(state_token_mask),
            has_state=_materialize_for_autograd(has_state),
        )
        video_token_timesteps = self._video_token_timesteps(
            future_timestep,
            (
                future_cross_view_latent_indices
                if future_cross_view_latent_indices is not None
                else future_latent_view_indices
            ),
            batch_size=int(batch_size),
            num_frames=int(num_frames),
            height=int(height),
            width=int(width),
            device=video_tokens.device,
        )
        (
            video_tokens,
            encoder_hidden_states,
            video_temb,
            embedded_timestep,
            rotary,
            text_attention_bias,
        ) = transformer.prepare_inputs(
            video_tokens,
            text_emb,
            video_token_timesteps,
            text_attention_mask,
            num_frames=int(num_frames),
            height=int(height),
            width=int(width),
            video_coords=coordinates,
            project_caption=context_attention_enabled,
        )
        action_input = (
            future_noisy_actions
            if backbone_noisy_actions is None
            else backbone_noisy_actions
        )
        action_time = (
            action_timestep
            if backbone_action_timestep is None
            else backbone_action_timestep
        )
        action_tokens = action_condition = dataset_ids = None
        if not bool(skip_action_branch):
            action_tokens, action_condition, dataset_ids = self._embed_actions(
                action_input,
                action_time,
                robot_names=robot_names,
                dataset_mlp_names=dataset_mlp_names,
                action_dim_mask=action_dim_mask,
            )
            if (self.config.state_input_enabled and self.config.vla_model_variant == "motion_parallel"
                    and self.state_to_action is None):
                action_tokens = self.condition_actions_on_state(
                    action_tokens, state, state_dim_mask, state_token_mask, has_state)
                if geometry_embedding is not None:
                    expected = (action_tokens.shape[0], 1, action_tokens.shape[-1])
                    if tuple(geometry_embedding.shape) != expected:
                        raise ValueError(f"Geometry residual must have shape {expected}")
                    action_tokens = action_tokens + geometry_embedding.to(action_tokens)
            if self.state_to_action is not None:
                state_prefix = self.config.state_conditioning_mode == "action_prefix"
                state_tokens, _ = encode_state(
                    self, action_tokens, self.state_to_action,
                    state=_materialize_for_autograd(state),
                    state_dim_mask=_materialize_for_autograd(state_dim_mask),
                    state_token_mask=_materialize_for_autograd(state_token_mask),
                    has_state=_materialize_for_autograd(has_state),
                    retain_missing_token=state_prefix)
                if self.config.vla_model_variant == "motion_parallel":
                    motion_state = torch.zeros_like(state_tokens) if self.config.disable_motion_expert else state_tokens
                    state_tokens = torch.cat([state_tokens, motion_state], dim=-1)
                if state_prefix:
                    if action_condition.ndim == 3:
                        # The state token keeps the suffix's denoise condition;
                        # committed action rows may already be at clean time.
                        action_condition = torch.cat(
                            [action_condition[:, -1:], action_condition], dim=1
                        )
                    action_tokens = torch.cat([state_tokens, action_tokens], dim=1)
                else:
                    action_tokens = action_tokens + state_tokens
        cross_view_indices = (
            future_cross_view_latent_indices
            if future_cross_view_latent_indices is not None
            else future_latent_view_indices
        )
        cross_view_layout_plan = self.video_model.get_cross_view_layout_plan(
            cross_view_indices
        )
        capture_options = {}
        if video_token_capture is not None:
            video_token_capture.validate(layers=len(transformer.transformer_blocks),
                batch=video_tokens.shape[0], tokens=video_tokens.shape[1])
            capture_options["video_token_capture"] = video_token_capture
        block_output = self._execute_joint_dit_blocks(
            video_tokens,
            action_tokens,
            encoder_hidden_states,
            video_temb,
            action_condition,
            rotary[0],
            rotary[1],
            text_attention_bias,
            cross_view_indices,
            cross_view_layout_plan,
            attention_prefixes=attention_prefixes,
            t5_text_conditioning_enabled=bool(
                context_attention_enabled
            ),
            action_fps=sample_action_fps,
            num_frames=int(num_frames),
            height=int(height),
            width=int(width),
            skip_action_branch=bool(skip_action_branch),
            **capture_options,
        )
        video_tokens, action_tokens = block_output[:2]
        video_tokens_out = video_tokens
        predicted_video_tokens = transformer.finalize(
            video_tokens,
            embedded_timestep,
        )
        pred_video_flow = self.video_model.unpack_video_tokens(
            predicted_video_tokens,
            num_frames=int(num_frames),
            height=int(height),
            width=int(width),
        )
        pred_action_flow = None
        action_tokens_out = None
        if not bool(skip_action_branch):
            if action_tokens is None:
                raise RuntimeError("Action branch did not return tokens")
            steps = int(future_noisy_actions.shape[1])
            state_prefix_length = int(
                self.state_to_action is not None
                and self.config.state_conditioning_mode == "action_prefix"
            )
            action_tokens_out = action_tokens[:, state_prefix_length : state_prefix_length + steps]
            normalized = self.action_out_norm(action_tokens_out)
            if self.dataset_specific_mlp_enabled:
                if dataset_ids is None:
                    raise RuntimeError("Dataset IDs are missing")
                pred_action_flow = self.action_out_proj(
                    normalized,
                    dataset_ids,
                )
            else:
                pred_action_flow = self.action_out_proj(normalized)
            if pred_action_flow is not None:
                pred_action_flow = pred_action_flow.to(future_noisy_actions)
            if action_dim_mask is not None and pred_action_flow is not None:
                mask = action_dim_mask.to(
                    device=pred_action_flow.device,
                    dtype=pred_action_flow.dtype,
                )
                if mask.ndim == 1:
                    mask = mask.unsqueeze(0)
                pred_action_flow = pred_action_flow * mask[:, None]
        output = LTXVideoActionOutput(
            pred_video_flow=pred_video_flow.to(future_noisy_latents),
            pred_action_flow=pred_action_flow,
            video_tokens=video_tokens_out,
            action_tokens=action_tokens_out,
            captured_video_tokens=block_output[2] if video_token_capture is not None else None,
        )
        return output if return_dict else output.to_tuple()

    @torch.no_grad()
    def generate_actions(
        self,
        video_values: torch.Tensor,
        *,
        text_emb: torch.Tensor | None = None,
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
    ) -> VideoActionGenerationOutput | tuple[torch.Tensor, ...]:
        """Generate actions through the public video-action contract."""

        return self._generate_actions_with_prefixes(
            video_values,
            text_emb=text_emb,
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
            attention_prefixes=None,
            t5_text_conditioning_enabled=True,
            return_predicted_video=return_predicted_video,
            return_dict=return_dict,
        )

    @torch.no_grad()
    def _generate_actions_with_prefixes(
        self,
        video_values: torch.Tensor,
        *,
        geometry_embedding: torch.Tensor | None = None,
        text_emb: torch.Tensor | None = None,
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
        attention_prefixes: (
            tuple[LTXAttentionPrefix | None, ...] | None
        ) = None,
        t5_text_conditioning_enabled: bool = True,
        return_predicted_video: bool = False,
        return_dict: bool = True,
    ) -> VideoActionGenerationOutput | tuple[torch.Tensor, ...]:
        """Run the shared solver with optional cross-model prefixes."""

        del backbone_action_noise
        shared_timestep = (
            bool(self.config.share_video_action_timestep)
            if share_video_action_timestep is None
            else bool(share_video_action_timestep)
        )
        shared_base = (
            bool(self.config.true_shared_base_sigma)
            if true_shared_base_sigma is None
            else bool(true_shared_base_sigma)
        )
        if shared_timestep or shared_base:
            raise ValueError(
                "LTX video-action supports independent video/action "
                "timestep schedules only"
            )
        if video_values.ndim != 5:
            raise ValueError("video_values must be [B,C,T,H,W]")
        device = next(self.parameters()).device
        batch_size = int(video_values.shape[0])
        committed_prefix = None
        if committed_action_prefix is not None or committed_action_prefix_lengths is not None:
            committed_prefix = prepare_committed_action_prefix(
                torch.empty(
                    (batch_size, int(self.config.future_action_steps), int(self.config.action_dim)),
                    device=device, dtype=torch.float32,
                ),
                committed_action_prefix,
                committed_action_prefix_lengths,
            )
        clean_action_timestep = (
            rtc_clean_action_timestep(int(self.config.scheduler_num_train_timesteps))
            if committed_prefix is not None else 0.0
        )
        steps = int(
            self.config.inference_num_steps
            if num_inference_steps is None
            else num_inference_steps
        )
        if steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        condition_latents, latent_view_indices = self.encode_video(
            video_values.to(device=device, dtype=torch.float32),
            video_view_indices,
        )
        if condition_latents is None:
            raise ValueError("video_values must contain at least one frame")
        condition_latents = condition_latents.to(
            device=device,
            dtype=torch.float32,
        )
        if latent_view_indices is not None:
            latent_view_indices = latent_view_indices.to(device=device)
        base_condition_mask = torch.zeros(
            (batch_size, int(condition_latents.shape[2])),
            device=device,
            dtype=torch.bool,
        )
        if latent_view_indices is None:
            base_condition_mask[:, 0] = True
        else:
            base_condition_mask[:, 0] = True
            base_condition_mask[:, 1:] = (
                latent_view_indices[:, 1:] != latent_view_indices[:, :-1]
            )
        cross_view_latent_indices = latent_view_indices
        video_scheduler = LTXFlowMatchEulerScheduler.from_model_config(self.config)
        image_seq_len = (
            int(condition_latents.shape[2])
            * int(condition_latents.shape[3])
            * int(condition_latents.shape[4])
        )
        video_scheduler.set_timesteps(
            steps,
            image_seq_len=image_seq_len,
            device=device,
        )
        action_scheduler = LTXFlowMatchEulerScheduler(
            LTXSchedulerConfig(
                num_train_timesteps=int(self.config.scheduler_num_train_timesteps),
                use_dynamic_shifting=False,
                shift=float(self.config.action_snr_shift),
                shift_terminal=0.0,
                inference_sigma_endpoint="training",
            )
        )
        action_scheduler.set_timesteps(
            steps,
            image_seq_len=int(self.config.future_action_steps),
            device=device,
        )
        full_action_scheduler = LTXFlowMatchEulerScheduler(
            replace(
                action_scheduler.config,
                inference_sigma_endpoint="inverse_num_steps",
            )
        )
        full_action_scheduler.set_timesteps(
            int(self.config.scheduler_num_train_timesteps),
            image_seq_len=int(self.config.future_action_steps),
            device=device,
        )

        if video_noise is None:
            video_noise = torch.randn(
                condition_latents.shape,
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
        else:
            video_noise = video_noise.to(device=device, dtype=torch.float32)
        video_scale = float(
            self.config.video_noise_multiplier
            if video_noise_multiplier is None
            else video_noise_multiplier
        )
        video_latents = (
            video_noise * float(video_scheduler.sigmas[0].item()) * video_scale
        )
        condition_mask = base_condition_mask
        video_latents = torch.where(
            condition_mask[:, None, :, None, None],
            condition_latents,
            video_latents,
        )

        action_shape = (
            batch_size,
            int(self.config.future_action_steps),
            int(self.config.action_dim),
        )
        if action_noise is None:
            action_noise = torch.randn(
                action_shape,
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
        else:
            action_noise = action_noise.to(device=device, dtype=torch.float32)
        action_scale = float(
            self.config.action_noise_multiplier
            if action_noise_multiplier is None
            else action_noise_multiplier
        )
        action_latents = (
            action_noise * float(action_scheduler.sigmas[0].item()) * action_scale
        )
        inactive_action_slots = None
        if action_dim_mask is not None:
            dim_mask, _ = self._normalize_action_dim_mask(
                action_dim_mask,
                batch_size=batch_size,
                action_dim=int(self.config.action_dim),
                device=device,
            )
            inactive_action_slots = ~dim_mask[:, None, :]
            action_latents = action_latents.masked_fill(inactive_action_slots, 0)
        action_dtype = next(self.action_out_proj.parameters()).dtype

        for step_index, video_timestep in enumerate(video_scheduler.timesteps):
            action_timestep = action_scheduler.timesteps[step_index]
            action_sigma = action_scheduler.sigmas[step_index]
            nearest_action_index = torch.argmin(
                (
                    full_action_scheduler.timesteps
                    - action_timestep.to(full_action_scheduler.timesteps)
                ).abs()
            ).float()
            model_actions, model_action_time = condition_actions_on_committed_prefix(
                action_latents, nearest_action_index.expand(batch_size), committed_prefix,
                clean_timestep=clean_action_timestep,
            )
            output = self(
                future_noisy_latents=video_latents,
                future_timestep=video_timestep.expand(batch_size),
                future_noisy_actions=model_actions.to(action_dtype),
                action_timestep=model_action_time,
                action_sigma=action_sigma.expand(batch_size),
                video_fps=video_fps,
                action_fps=action_fps,
                text_emb=text_emb,
                future_latent_view_indices=latent_view_indices,
                future_cross_view_latent_indices=(cross_view_latent_indices),
                robot_names=robot_names,
                dataset_mlp_names=dataset_mlp_names,
                action_dim_mask=action_dim_mask,
                state=state,
                state_dim_mask=state_dim_mask,
                state_token_mask=state_token_mask,
                geometry_embedding=geometry_embedding,
                has_state=has_state,
                attention_prefixes=attention_prefixes,
                t5_text_conditioning_enabled=bool(
                    t5_text_conditioning_enabled
                ),
            )
            video_latents = video_scheduler.step(
                output.pred_video_flow,
                video_timestep,
                video_latents,
            )
            video_latents = torch.where(
                condition_mask[:, None, :, None, None],
                condition_latents,
                video_latents,
            )
            action_latents = action_scheduler.step(
                output.pred_action_flow,
                action_timestep,
                action_latents,
            )
            if committed_prefix is not None:
                action_latents = torch.where(
                    committed_prefix[1][:, :, None], committed_prefix[0], action_latents,
                )
            if inactive_action_slots is not None:
                action_latents = action_latents.masked_fill(inactive_action_slots, 0)

        decoded = None
        if return_predicted_video:
            decoded = self.video_model.decode_multiview_latents(
                video_latents,
                video_view_indices.to(device=device)
                if video_view_indices is not None
                else None,
                target_num_frames=int(video_values.shape[2]),
                generator=generator,
            )
        result = VideoActionGenerationOutput(
            action_values=action_latents,
            video_values=decoded,
            video_latents=video_latents,
            video_view_indices=(
                video_view_indices.to(device=device)
                if video_view_indices is not None
                else latent_view_indices
            ),
        )
        return result if return_dict else result.to_tuple()
