"""LTX model with independently parameterized manipulation and motion experts."""
from __future__ import annotations

import torch
from torch import nn

from humaniom.models.families.ltx.variants.moe.model import LTXVideoActionMoEModel
from humaniom.models.families.ltx.variants.mot.block import LTXMoTActionBlock
from humaniom.models.families.ltx.variants.motion.block import LTXMotionExpertBlock
from humaniom.models.families.ltx.action.motion_layout import motion_hand_representation, motion_partition


class ManipulationInput(nn.Module):
    def __init__(self, hidden, width, indices):
        super().__init__()
        self.width = width
        self.indices = tuple(indices)
        self.proj = nn.Sequential(nn.Linear(width, hidden*4), nn.GELU(), nn.Linear(hidden*4, hidden))

    def forward(self, actions):
        return self.proj(actions[..., list(self.indices)])


class ExpertOutput(nn.Module):
    def __init__(self, hidden, manipulation, motion, indices, *, disable_motion_expert=False):
        super().__init__()
        self.disable_motion_expert = disable_motion_expert
        self.manipulation_norm = nn.LayerNorm(hidden)
        self.motion_norm = nn.LayerNorm(hidden)
        self.manipulation = nn.Linear(hidden, manipulation)
        self.motion_width = motion
        self.motion = nn.Linear(hidden, motion) if motion else nn.Identity()
        order = tuple(indices)
        self.output_order = tuple(order.index(index) for index in range(len(order)))
        for layer in (self.manipulation, self.motion):
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, tokens):
        manipulation, motion = tokens.chunk(2, dim=-1)
        if self.disable_motion_expert:
            active = self.manipulation(self.manipulation_norm(manipulation))
            output = torch.cat([active, active.new_zeros(*active.shape[:-1], self.motion_width)], dim=-1)
        else:
            output = torch.cat([self.manipulation(self.manipulation_norm(manipulation)),
                                self.motion(self.motion_norm(motion))], dim=-1)
        return output[..., list(self.output_order)]


class SharedDatasetExpertOutput(nn.Module):
    """Use one dataset projection, retaining each expert's owned output slots."""

    def __init__(self, hidden, projection, manipulation_indices, motion_indices, *, disable_motion_expert):
        super().__init__()
        self.projection = projection
        self.manipulation_norm = nn.LayerNorm(hidden)
        self.motion_norm = nn.LayerNorm(hidden)
        self.manipulation_indices = tuple(manipulation_indices)
        self.motion_indices = tuple(motion_indices)
        order = self.manipulation_indices + self.motion_indices
        self.output_order = tuple(order.index(index) for index in range(len(order)))
        self.disable_motion_expert = disable_motion_expert

    def forward(self, tokens, dataset_ids):
        manipulation, motion = tokens.chunk(2, dim=-1)
        left = self.projection(self.manipulation_norm(manipulation), dataset_ids)
        left = left[..., list(self.manipulation_indices)]
        if self.disable_motion_expert:
            right = left.new_zeros(*left.shape[:-1], len(self.motion_indices))
        else:
            right = self.projection(self.motion_norm(motion), dataset_ids)
            right = right[..., list(self.motion_indices)]
        return torch.cat([left, right], dim=-1)[..., list(self.output_order)]


class LTXVideoActionMotionModel(LTXVideoActionMoEModel):
    """Reuse the canonical flow/loss container with independent expert weights.

    The 289D Humaniom base splits into 218 manipulation and 71 motion channels.
    Dataset-aware mode shares projections across experts after slot masking.
    Both experts see video and both expert K/V; video sees only video K/V.
    """
    _no_split_modules = ['LTXVideoTransformerBlock', 'LTXMotionExpertBlock', 'LTXVideoResnetBlock3d']

    def _build_scratch_action_modules(self):
        if self.config.vla_model_variant != 'motion_parallel':
            raise ValueError('Motion experts require motion_parallel')
        self.manipulation_indices, self.motion_indices = motion_partition(
            self.config.action_dim, self.config.motion_action_layout)
        self.manipulation_dim, self.motion_dim = len(self.manipulation_indices), len(self.motion_indices)
        super()._build_scratch_action_modules()
        hidden = self.action_hidden_size
        if self.dataset_specific_mlp_enabled:
            self.motion_to_token = None
            self.motion_pos_emb = None
            self.action_out_proj = SharedDatasetExpertOutput(
                hidden, self.action_out_proj, self.manipulation_indices, self.motion_indices,
                disable_motion_expert=self.config.disable_motion_expert)
        else:
            self.action_to_token = ManipulationInput(hidden, self.manipulation_dim, self.manipulation_indices)
            self.motion_to_token = (nn.Sequential(nn.Linear(self.motion_dim, hidden*4), nn.GELU(), nn.Linear(hidden*4, hidden))
                                    if self.motion_dim else nn.Identity())
            if self.config.state_input_enabled and self.config.state_conditioning_mode == 'text':
                self.state_conditioner = nn.Sequential(nn.Linear(self.config.state_dim, hidden*2),
                                                       nn.SiLU(), nn.Linear(hidden*2, hidden*2))
            self.motion_pos_emb = nn.Parameter(torch.empty_like(self.action_pos_emb))
            nn.init.trunc_normal_(self.motion_pos_emb, std=0.02)
            self.action_out_proj = ExpertOutput(hidden, self.manipulation_dim, self.motion_dim,
                                               self.manipulation_indices + self.motion_indices,
                                               disable_motion_expert=self.config.disable_motion_expert)
        if (self.dataset_specific_mlp_enabled and self.config.state_input_enabled
                and self.config.state_conditioning_mode == 'text'):
            self.state_conditioner = nn.Sequential(nn.Linear(self.config.state_dim, hidden*2),
                                                   nn.SiLU(), nn.Linear(hidden*2, hidden*2))
        self.action_out_norm = nn.Identity()
        self.action_blocks = nn.ModuleList([
            LTXMotionExpertBlock(*[
                LTXMoTActionBlock(action_hidden_size=hidden, video_hidden_size=self.video_hidden_size,
                    mlp_ratio=float(self.config.action_mlp_ratio),
                    action_q_bias=v.attn1.to_q.bias is not None, action_k_bias=v.attn1.to_k.bias is not None,
                    action_v_bias=v.attn1.to_v.bias is not None, action_o_bias=v.attn1.to_out[0].bias is not None,
                    detach_video_kv=bool(self.config.mot_detach_video_kv)) for _ in range(2)],
                disable_motion_expert=self.config.disable_motion_expert)
            for v in self.video_model.transformer.transformer_blocks[:int(self.config.action_num_layers)]])
        self.freeze_disabled_motion_expert()

    def freeze_disabled_motion_expert(self):
        """Reapply checkpoint-owned trainability after HF materializes parameters."""
        if self.config.disable_motion_expert:
            modules = [self.action_out_proj.motion_norm, *(b.motion for b in self.action_blocks)]
            if not self.dataset_specific_mlp_enabled:
                modules.extend([self.motion_to_token, self.action_out_proj.motion])
                self.motion_pos_emb.requires_grad_(False)
            for module in modules:
                module.requires_grad_(False)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        loaded = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        model.freeze_disabled_motion_expert()
        return loaded

    def _embed_actions(self, actions, timestep, *, robot_names, dataset_mlp_names, action_dim_mask):
        if self.dataset_specific_mlp_enabled:
            return self._embed_shared_dataset_actions(actions, timestep,
                robot_names=robot_names, dataset_mlp_names=dataset_mlp_names,
                action_dim_mask=action_dim_mask)
        manipulation, condition, dataset_ids = super()._embed_actions(actions, timestep,
            robot_names=robot_names, dataset_mlp_names=dataset_mlp_names, action_dim_mask=action_dim_mask)
        if self.config.disable_motion_expert:
            return torch.cat([manipulation, torch.zeros_like(manipulation)], dim=-1), condition, dataset_ids
        motion = actions[..., list(self.motion_indices)].to(next(self.motion_to_token.parameters()).dtype)
        if action_dim_mask is not None:
            mask = action_dim_mask.to(device=motion.device, dtype=motion.dtype)
            if mask.ndim == 1:
                mask = mask[None]
            motion = motion * mask[:, None, list(self.motion_indices)]
        motion = self.motion_to_token(motion)
        time = self._action_timestep_embedding(timestep.to(device=motion.device, dtype=torch.float32))
        motion = motion + time + self.motion_pos_emb[:motion.shape[1]][None].to(motion)
        return torch.cat([manipulation, motion], dim=-1), condition, dataset_ids

    def _embed_shared_dataset_actions(self, actions, timestep, *, robot_names,
                                      dataset_mlp_names, action_dim_mask):
        # Preserve the full external slot layout and identity; only branch inputs differ.
        active = torch.ones_like(actions, dtype=torch.bool)
        if action_dim_mask is not None:
            dim_mask, _ = self._normalize_action_dim_mask(action_dim_mask,
                batch_size=actions.shape[0], action_dim=actions.shape[-1], device=actions.device)
            active = active & dim_mask[:, None]
        branches = []
        condition = dataset_ids = None
        for indices in (self.manipulation_indices, self.motion_indices):
            if branches and self.config.disable_motion_expert:
                branches.append(torch.zeros_like(branches[0]))
                break
            owned = torch.zeros(actions.shape[-1], dtype=torch.bool, device=actions.device)
            owned[list(indices)] = True
            branch = actions.masked_fill(~(active & owned), 0)
            tokens, condition, dataset_ids = super()._embed_actions(branch, timestep,
                robot_names=robot_names, dataset_mlp_names=dataset_mlp_names,
                action_dim_mask=action_dim_mask)
            branches.append(tokens)
        return torch.cat(branches, dim=-1), condition, dataset_ids

    def condition_actions_on_state(self, tokens, state, dim_mask, token_mask, has_state):
        """Condition both experts on the observed current state, never future labels."""
        expected = (tokens.shape[0], 1, self.config.state_dim)
        if state is None or tuple(state.shape) != expected:
            raise ValueError(f'Required current state shape is {expected}')
        if has_state is None or not bool(has_state.bool().all()):
            raise ValueError('Motion control conditioning requires observed state for every sample')
        if token_mask is None or not bool(token_mask.bool().all()):
            raise ValueError('Current state token must be valid')
        if dim_mask is None or tuple(dim_mask.shape) != expected:
            raise ValueError('Native state dimensions require a matching validity mask')
        if not bool(dim_mask.bool().all()):
            raise ValueError('All selected native state dimensions must be observed')
        if not bool(torch.isfinite(state).all()):
            raise ValueError('State contains nonfinite values')
        state = state.to(device=tokens.device, dtype=next(self.state_conditioner.parameters()).dtype)
        return tokens + self.state_conditioner(state).to(tokens.dtype)

    def initialize_mot_attention_from_video(self):
        for block, video in zip(self.action_blocks, self.video_model.transformer.transformer_blocks):
            for expert in (block.manipulation, block.motion):
                expert.initialize_attention_from_moe_modules(video_attention=video.attn1,
                    action_attn_in=None, action_attn_out=None)

    def set_mot_detach_video_kv(self, enabled):
        self.config.mot_detach_video_kv = bool(enabled)
        for block in self.action_blocks:
            block.set_detach_video_kv(enabled)

    def action_initialization_manifest(self):
        value = {'variant': 'motion_parallel', 'motion_expert': 'independent_scratch_mlp_video_seeded_attention',
                'disable_motion_expert': self.config.disable_motion_expert,
                'action_layout': self.config.motion_action_layout,
                'manipulation_slots': [min(self.manipulation_indices), max(self.manipulation_indices) + 1],
                'motion_slots': [min(self.motion_indices), max(self.motion_indices) + 1] if self.motion_indices else [],
                'manipulation_indices': list(self.manipulation_indices),
                'motion_indices': list(self.motion_indices),
                'attention_visibility': {'video': ['video'],
                    'action': ['video', 'action'] if self.config.disable_motion_expert else ['video', 'action', 'motion'],
                    'motion': [] if self.config.disable_motion_expert else ['video', 'action', 'motion']},
                'hand_representation': motion_hand_representation(
                    self.config.motion_action_layout, self.dataset_specific_mlp_enabled)}
        if self.dataset_specific_mlp_enabled:
            value.update(projections='shared_dataset_mlp_masked_full_width',
                         state_conditioning=self.config.state_conditioning_mode,
                         rope_mode=self.config.rope_mode)
        return value
