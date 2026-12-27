"""Explicit humaniom extension for canonical sources without native hand angles."""
from copy import copy

import torch

from humaniom.contracts.action import HAND_JOINT_ACTION_LAYOUT, HAND_JOINT_STATE_DIM, get_action_layout
from humaniom.contracts.hand_joints import BASE_DIM
from humaniom.contracts.human_motion import STATE_DIM


def insert_hand_joint_slots(value: torch.Tensor) -> torch.Tensor:
    """Insert zero values or false masks immediately after both hand21 blocks."""
    layout = get_action_layout(HAND_JOINT_ACTION_LAYOUT)
    start = layout.left_hand_joint.start
    width = layout.right_hand_joint.stop - start
    empty = value.new_zeros((*value.shape[:-1], width))
    return torch.cat((value[..., :start], empty, value[..., start:]), dim=-1)


def expand_action_for_layout(item, layout):
    """Extend actions and both masks together before normalization."""
    action = item["action"]
    if layout == HAND_JOINT_ACTION_LAYOUT and action.shape[-1] == BASE_DIM:
        dim_mask = item.get("action_dim_mask")
        if dim_mask is None:
            dim_mask = torch.ones(action.shape[-1], dtype=torch.bool, device=action.device)
        else:
            dim_mask = torch.as_tensor(dim_mask, dtype=torch.bool, device=action.device).reshape(-1)
            if dim_mask.numel() != action.shape[-1]:
                raise ValueError("Hand joint expansion requires an action_dim_mask matching source width")
        component = item.get("action_component_mask")
        if component is not None:
            component = torch.as_tensor(component, dtype=torch.bool, device=action.device)
            if component.shape != action.shape:
                raise ValueError("action_component_mask must match source action shape")
            item["action_component_mask"] = insert_hand_joint_slots(component)
        item["action"] = insert_hand_joint_slots(action)
        item["action_dim_mask"] = insert_hand_joint_slots(dim_mask)


def extend_masked_hand_joint_packet(packet):
    """Return an extended copy; never change the source packet or training defaults."""
    action = torch.as_tensor(packet['action'])
    mask = torch.as_tensor(packet['action_component_mask'], dtype=torch.bool)
    state = packet['_canonical_state']
    if action.ndim != 2 or action.shape != mask.shape:
        raise ValueError('humaniom extension requires matching [H,D] actions and component masks')
    if action.shape[-1] != BASE_DIM or torch.as_tensor(state['values']).shape[-1] != STATE_DIM:
        raise ValueError('Masked humaniom extension requires canonical Action 225 / State 294')
    if (state.get('source_binding') or {}).get('native_hand_joint_action'):
        raise ValueError('Native hand angles must use their bound humaniom reader')
    result = copy(packet)
    result['action'] = insert_hand_joint_slots(action)
    result['action_component_mask'] = insert_hand_joint_slots(mask)
    if 'action_dim_mask' in packet:
        dimensions = torch.as_tensor(packet['action_dim_mask'])
        if dimensions.shape[-1] != BASE_DIM:
            raise ValueError('Source action dimension mask must have 225 slots')
        result['action_dim_mask'] = insert_hand_joint_slots(dimensions)
    state_values = torch.as_tensor(state['values'])
    state_mask = torch.as_tensor(state['dim_mask'], dtype=torch.bool)
    if state_values.ndim not in (1, 2) or state_values.shape != state_mask.shape or not state.get('layout'):
        raise ValueError('humaniom extension requires a named State layout and matching validity mask')
    result['_canonical_state'] = dict(state,
        values=insert_hand_joint_slots(state_values), dim_mask=insert_hand_joint_slots(state_mask),
        layout=state['layout'] + f'_hand_joints_{HAND_JOINT_STATE_DIM}')
    result['action_layout'] = HAND_JOINT_ACTION_LAYOUT
    return result
