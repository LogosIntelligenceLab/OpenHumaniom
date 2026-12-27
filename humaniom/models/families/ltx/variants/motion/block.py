"""Mutually visible action/motion experts with video-only video attention."""
from __future__ import annotations

import torch
from torch import nn

from humaniom.models.families.ltx.variants.mot.block import LTXMoTActionBlock, _attention_core
from humaniom.models.families.ltx.variants.moe.block import LTXMoEActionBlock
from humaniom.models.families.ltx.components.transformer import apply_rotary_emb


class LTXMotionExpertBlock(nn.Module):
    """Run video once and two separately parameterized directional experts."""

    def __init__(self, manipulation: LTXMoTActionBlock, motion: LTXMoTActionBlock,
                 *, disable_motion_expert=False):
        super().__init__()
        self.manipulation = manipulation
        self.motion = motion
        self.disable_motion_expert = disable_motion_expert

    @staticmethod
    def project(expert, tokens, condition, rotary_embedding=None):
        normalized, gate = expert._modulate(tokens, condition, expert.self_norm, expert.self_modulation)
        query = expert.action_norm_q(expert.action_q(normalized))
        key = expert.action_norm_k(expert.action_k(normalized))
        if rotary_embedding is not None:
            query = apply_rotary_emb(query, rotary_embedding)
            key = apply_rotary_emb(key, rotary_embedding)
        value = expert.action_v(normalized)
        return query, key, value, gate

    @staticmethod
    def expert_forward(expert, tokens, condition, projected, expert_key, expert_value,
                       video_key, video_value, attention, attention_prefix=None):
        query, _, _, gate = projected
        if expert.detach_video_kv:
            video_key, video_value = video_key.detach(), video_value.detach()
        key = torch.cat([video_key, expert_key], dim=1)
        value = torch.cat([video_value, expert_value], dim=1)
        mask = None
        if attention_prefix is not None:
            key, value, mask = attention_prefix.prepend_to(key, value)
        attended = _attention_core(query, key, value, heads=attention.heads,
                                   head_dim=attention.head_dim, attention_mask=mask,
                                   attention_backend=attention.attention_backend)
        tokens = tokens + gate * expert.action_o(attended).to(tokens)
        normalized, gate = expert._modulate(tokens, condition, expert.mlp_norm, expert.mlp_modulation)
        return tokens + gate * expert.mlp(normalized)

    def forward(self, *, video_block, video_tokens, action_tokens, encoder_hidden_states,
                video_temb, action_condition, rotary_embedding, encoder_attention_mask,
                skip_action_branch=False, attention_prefix=None, t5_text_conditioning_enabled=True,
                action_rotary_embedding=None):
        video, key, value = LTXMoEActionBlock._forward_video_branch(
            video_block=video_block, video_tokens=video_tokens,
            encoder_hidden_states=encoder_hidden_states, video_temb=video_temb,
            rotary_embedding=rotary_embedding, encoder_attention_mask=encoder_attention_mask,
            attention_prefix=attention_prefix,
            t5_text_conditioning_enabled=t5_text_conditioning_enabled)
        if skip_action_branch:
            return video, action_tokens
        if action_tokens is None or action_condition is None:
            raise ValueError('Both expert streams require tokens and timestep conditioning')
        left, right = action_tokens.chunk(2, dim=-1)
        # Both streams read pre-update K/V from this layer, never sequential updates.
        lp = self.project(self.manipulation, left, action_condition, action_rotary_embedding)
        if self.disable_motion_expert:
            left = self.expert_forward(self.manipulation, left, action_condition, lp,
                lp[1], lp[2], key, value, video_block.attn1, attention_prefix)
            return video, torch.cat([left, right], dim=-1)
        rp = self.project(self.motion, right, action_condition, action_rotary_embedding)
        expert_key = torch.cat([lp[1], rp[1]], dim=1)
        expert_value = torch.cat([lp[2], rp[2]], dim=1)
        left = self.expert_forward(self.manipulation, left, action_condition, lp,
            expert_key, expert_value, key, value, video_block.attn1, attention_prefix)
        right = self.expert_forward(self.motion, right, action_condition, rp,
            expert_key, expert_value, key, value, video_block.attn1, attention_prefix)
        return video, torch.cat([left, right], dim=-1)

    def set_detach_video_kv(self, enabled):
        self.manipulation.set_detach_video_kv(enabled)
        self.motion.set_detach_video_kv(enabled)
