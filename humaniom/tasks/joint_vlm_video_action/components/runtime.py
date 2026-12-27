"""State inputs for joint training."""

from __future__ import annotations

import torch


class VideoActionRuntimeMixin:
    def _state_forward_kwargs(self, model_ref, batch: dict) -> dict:
        """Return model state-input kwargs after validating required batch fields."""
        config = getattr(model_ref, "config", None)
        if not bool(getattr(config, "state_input_enabled", False)):
            return {}
        required = ("state", "state_dim_mask", "state_token_mask", "has_state")
        missing = [name for name in required if batch.get(name) is None]
        if missing:
            raise KeyError(f"state_input_enabled=True but batch is missing state fields: {missing}")
        has_state = batch["has_state"]
        if bool(getattr(self.args, "require_state_input", False)) and not bool(has_state.to(dtype=torch.bool).all().item()):
            ratio = float(has_state.to(dtype=torch.float32).mean().item())
            raise ValueError(f"require_state_input=True but batch contains samples without state; has_state_ratio={ratio:.4f}")
        return {
            "state": batch.get("state"),
            "state_dim_mask": batch.get("state_dim_mask"),
            "state_token_mask": batch.get("state_token_mask"),
            "has_state": has_state,
        }
