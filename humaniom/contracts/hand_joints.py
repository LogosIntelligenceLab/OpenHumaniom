"""Versioned native hand coordinates appended to the shared geometric action."""

ACTION_LAYOUT = 'extended_body_hand_joints_289_v1'
HUMANIOM_ACTION_LAYOUT = 'extended_body_hand_joints_289'
BINDING_SCHEMA = 'native_hand_joint_action.v1'
BASE_DIM = 225
HAND_CAPACITY = 32
ACTION_DIM = BASE_DIM + 2 * HAND_CAPACITY

# Slots denote partial functional roles, not a shared mechanical zero or sign.
SHARPA = {
    'thumb_CMC_FE': 0, 'thumb_CMC_AA': 1, 'thumb_MCP_FE': 2, 'thumb_MCP_AA': 26, 'thumb_IP': 4,
    'index_MCP_AA': 6, 'index_MCP_FE': 7, 'index_PIP': 8, 'index_DIP': 9,
    'middle_MCP_AA': 11, 'middle_MCP_FE': 12, 'middle_PIP': 13, 'middle_DIP': 14,
    'ring_MCP_AA': 16, 'ring_MCP_FE': 17, 'ring_PIP': 18, 'ring_DIP': 19,
    'pinky_CMC': 25, 'pinky_MCP_AA': 21, 'pinky_MCP_FE': 22, 'pinky_PIP': 23, 'pinky_DIP': 24,
}
DEX3 = {'thumb_0': 27, 'thumb_1': 2, 'thumb_2': 4, 'index_0': 7,
        'index_1': 8, 'middle_0': 12, 'middle_1': 13}
HAND_MODELS = {"sharpa_wave": SHARPA, "unitree_dex3": DEX3}


def joint_slot(model: str, joint: str, side: str, *, layout: str = ACTION_LAYOUT) -> int:
    """Resolve an explicit model coordinate without positional fallbacks."""
    if side not in ('left', 'right') or model not in HAND_MODELS or joint not in HAND_MODELS[model]:
        raise ValueError(f'Unbound hand model/joint/side: {model}/{joint}/{side}')
    if layout not in (ACTION_LAYOUT, HUMANIOM_ACTION_LAYOUT):
        raise ValueError(f'Unsupported native hand layout: {layout}')
    from humaniom.contracts.action import get_action_layout

    slots = getattr(get_action_layout(layout), f'{side}_hand_joint')
    return slots.start + HAND_MODELS[model][joint]
