"""Seeded native-dimension action/state projections for model-only warm-start."""

import torch
from torch import nn

from humaniom.models.families.ltx.action.projections import (
    LTXActionTokenMLP, LTXCategorySpecificLinear, LTXDatasetAwareTokenMLP,
)
from humaniom.models.families.ltx.conditioning.state import build_state_conditioning_module

PROJECTION_PREFIXES = ("action_to_token.", "action_out_proj.", "state_to_text.", "state_to_action.")
PROJECTION_CONFIG_FIELDS = frozenset({
    "action_dim", "state_input_enabled", "state_dim", "dataset_specific_mlp_enabled",
    "state_conditioning_mode", "state_horizon",
})


def reset_action_state_projections(model):
    """Replace complete projections, including checkpoint-compatible hidden layers."""
    config = model.config
    reference = next(model.action_to_token.parameters())
    hidden, width = int(config.action_hidden_size), int(config.action_dim)
    seed = int(config.action_initialization_seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if config.dataset_specific_mlp_enabled:
            count = config.num_projection_rows
            action_in = LTXDatasetAwareTokenMLP(count, width, hidden * 4, hidden)
            action_out = LTXCategorySpecificLinear(count, hidden, width)
        else:
            action_in = LTXActionTokenMLP(width, hidden * 4, hidden)
            action_out = nn.Linear(hidden, width)
        with torch.no_grad():
            action_out.weight.zero_()
            action_out.bias.zero_()
        action_state = config.state_conditioning_mode in {"action", "action_prefix"}
        state = build_state_conditioning_module(config, output_dim=hidden if action_state else None)
    state_modules = (("state_to_text", None if action_state else state),
                     ("state_to_action", state if action_state else None))
    for name, module in (("action_to_token", action_in), ("action_out_proj", action_out), *state_modules):
        if module is not None:
            module = module.to(device=reference.device, dtype=reference.dtype)
            module.train(model.training)
        setattr(model, name, module)
    return {
        "prefixes": list(PROJECTION_PREFIXES), "seed": seed,
        "action_dim": width, "state_dim": int(config.state_dim),
        "state_input_enabled": bool(config.state_input_enabled),
        "dataset_specific_mlp_enabled": bool(config.dataset_specific_mlp_enabled),
        "initialized_parameters": sorted(name for name in model.state_dict() if name.startswith(PROJECTION_PREFIXES)),
    }
