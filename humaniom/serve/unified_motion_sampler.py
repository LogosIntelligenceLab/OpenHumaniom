"""Instance-local capture specialization for Unified motion experts."""

import inspect
import textwrap
import types

import torch

from humaniom.models.families.ltx.variants.moe.model import LTXVideoActionMoEModel
from humaniom.models.families.ltx.variants.motion.model import LTXVideoActionMotionModel
from humaniom.serve.unified_sampler_graph import inference_function


def _specialize(function, replacements):
    source = textwrap.dedent(inspect.getsource(function))
    changed = source
    for before, after, count in replacements:
        if changed.count(before) != count:
            raise ValueError("Unsupported native motion sampler implementation")
        changed = changed.replace(before, after)
    return inference_function(function, source, changed, "motion sampler")


def _condition_state(owner, tokens, state, dim_mask, token_mask, has_state):
    """Run the original tensor math after native per-request state validation."""
    values = state.to(device=tokens.device, dtype=next(owner.state_conditioner.parameters()).dtype)
    return tokens + owner.state_conditioner(values).to(tokens.dtype)


class MotionSamplerExecution:
    """Retain both experts and all masks without CPU index copies in a graph.

    Plain tensor attributes exist only inside the owning sampler request.
    Parameters, buffers, checkpoint keys and model class methods stay unchanged.
    Every replay first runs the original observed-state validation outside capture.
    """

    def __init__(self, generator):
        if not isinstance(generator, LTXVideoActionMotionModel):
            raise ValueError("Motion sampling requires the canonical motion expert model")
        self.generator = generator
        # Compact action-prefix Motion uses the shared state prefix,
        # whose validation is already performed by the sampler graph.
        self.native_condition = (None if generator.config.state_conditioning_mode == "action_prefix"
                                 else generator.condition_actions_on_state)
        self.base_embed = inference_function(LTXVideoActionMoEModel._embed_actions,
            "if inactive is not None and bool(inactive.any()):", "if inactive is not None:", "embed")
        self.embed = _specialize(LTXVideoActionMotionModel._embed_actions, [
            ("super()._embed_actions(", "self._serve_base_embed(", 1),
            ("list(self.motion_indices)", "self._serve_motion_indices", 2),
        ])
        device = next(generator.parameters()).device
        self.motion_indices = torch.tensor(generator.motion_indices, device=device, dtype=torch.long)
        self.projections = []
        self.shared = None
        if getattr(generator, "dataset_specific_mlp_enabled", False):
            # humaniom routes two masked full-width inputs through one dataset projection.
            # Index tensors must remain on the capture device for graph replay.
            masks = []
            out = generator.action_out_proj
            self.output_indices = {}
            for key in ("manipulation_indices", "motion_indices", "output_order"):
                ids = torch.tensor(getattr(out, key), device=device, dtype=torch.long)
                self.output_indices[key] = ids
                if key != "output_order":
                    masks.append(torch.zeros(generator.config.action_dim, dtype=torch.bool,
                                             device=device).index_fill_(0, ids, True))
            self.ownership = tuple(masks)
            self.shared = _specialize(generator._embed_shared_dataset_actions.__func__, [
                ("super()._embed_actions(", "self._serve_base_embed(", 1),
                ("for indices in (self.manipulation_indices, self.motion_indices):",
                 "for owned in self._serve_ownership:", 1),
                ("owned = torch.zeros(actions.shape[-1], dtype=torch.bool, device=actions.device)\n"
                 "        owned[list(indices)] = True\n        branch = actions.masked_fill",
                 "branch = actions.masked_fill", 1),
            ])
            self.project = _specialize(out.forward.__func__, [
                (f"list(self.{key})", f"self._serve_{key}", 1) for key in self.output_indices
            ])
            return
        for owner, attribute in ((generator.action_to_token, "indices"),
                                 (generator.action_out_proj, "output_order")):
            indices = torch.tensor(getattr(owner, attribute), device=device, dtype=torch.long)
            forward = _specialize(owner.forward.__func__, [
                (f"list(self.{attribute})", "self._serve_sampler_indices", 1),
            ])
            self.projections.append((owner, indices, forward))

    def patch(self, replace):
        """Use the sampler's shared restoration stack and request lock."""
        generator = self.generator
        replace(generator, "_serve_base_embed", types.MethodType(self.base_embed, generator))
        replace(generator, "_serve_motion_indices", self.motion_indices)
        if self.native_condition is not None:
            replace(generator, "condition_actions_on_state", types.MethodType(_condition_state, generator))
        if self.shared is not None:
            replace(generator, "_serve_ownership", self.ownership)
            replace(generator, "_embed_shared_dataset_actions", types.MethodType(self.shared, generator))
            out = generator.action_out_proj
            for key, ids in self.output_indices.items():
                replace(out, f"_serve_{key}", ids)
            replace(out, "forward", types.MethodType(self.project, out))
        for owner, indices, forward in self.projections:
            replace(owner, "_serve_sampler_indices", indices)
            replace(owner, "forward", types.MethodType(forward, owner))

    def validate(self, values):
        """Check fresh [B,1,state_dim] values and masks before every graph replay."""
        if self.native_condition is None:
            return
        reference = values["action_latents"]
        probe = reference.new_zeros(reference.shape[0], 1, self.generator.action_hidden_size * 2)
        self.native_condition(probe, values.get("state"), values.get("state_dim_mask"),
                              values.get("state_token_mask"), values.get("has_state"))
