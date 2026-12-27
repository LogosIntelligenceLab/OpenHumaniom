"""Read the measured G1 state for Mimic Lite windows."""

import torch

from humaniom.contracts.unitree_g1_joints import BODY_STATE_DIM, STATE_KEY, STATE_LAYOUT


def build_unitree_g1_wbc_state(item):
    """Expose the recorded current 34D state with every slot valid."""
    state = torch.as_tensor(item[STATE_KEY], dtype=torch.float32)
    if state.shape == (1, BODY_STATE_DIM):
        state = state[0]
    if state.shape != (BODY_STATE_DIM,) or not bool(torch.isfinite(state).all()):
        raise ValueError("G1 observation.state requires finite current [34] values")
    item["_canonical_state"] = {
        "values": state.clone(),
        "dim_mask": torch.ones(BODY_STATE_DIM, dtype=torch.bool, device=state.device),
        "layout": STATE_LAYOUT,
    }
    return item
