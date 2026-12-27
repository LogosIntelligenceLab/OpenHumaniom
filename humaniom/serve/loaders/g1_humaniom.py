"""Validate a G1 Trainer export and prepare its checkpoint-specific camera inputs."""
import json

import numpy as np

from humaniom.contracts.unitree_g1_camera import FLASH_CAMERA_HW, g1_image_geometry
from humaniom.contracts.unitree_g1_camera import flash_geometry as geometry
from humaniom.contracts.unitree_g1_pose import HANDS_LAYOUT
from humaniom.serve.g1_contract import STATE_LAYOUT, VIEWS
from humaniom.serve.robot_checkpoint import trainer_files


def _checkpoint_geometry(plan):
    data = plan.get('data', {})
    if data.get('reader') == 'indexed':
        expected = geometry()
    elif data.get('reader') == 'lerobot_v21':
        sources = data.get('sources')
        if (data.get('camera_hw') != FLASH_CAMERA_HW or not isinstance(sources, dict)
                or list(VIEWS) not in sources.values()):
            raise ValueError('G1 deployment requires the three recorded cameras in model order')
        expected = g1_image_geometry(FLASH_CAMERA_HW, data.get('source_scale'))
    else:
        raise ValueError('Missing or unsupported G1 camera profile')
    saved = data.get('image_geometry')
    shape = data.get('shape', {})
    if (saved != expected or expected['canvas_hw'] != [plan['height'], plan['width']]
            or expected['canvas_hw'] != [shape.get('height'), shape.get('width')]):
        raise ValueError('G1 image geometry disagrees with the training plan or model')
    return saved


def contract(root, spec):
    trainer_files(root, 'G1')
    state = json.loads((root/'norms/state44_train_only.json').read_bytes())
    if 'unitree_g1' not in state.get('by_robot', {}):
        raise ValueError('Missing G1 Trainer State44 statistics')
    stats = state['by_robot']['unitree_g1']
    values = np.asarray([stats['mean'], stats['std']], dtype=np.float32)
    if (state['meta']['state_layout'] != STATE_LAYOUT
            or values.shape != (2, 44) or not np.isfinite(values).all() or (values[1] <= 0).any()):
        raise ValueError('Invalid G1 Trainer State44 statistics')
    plan = json.loads((root/'plan.json').read_bytes())
    config = json.loads((root/'config.json').read_bytes())
    gen = config['generator_config']
    image_geometry = _checkpoint_geometry(plan)
    if not (
            plan['rtc_probability'] == .6 and plan['noise_beta'] == [7, 1]
            and gen['state_input_enabled'] and not gen['disable_motion_expert']
            and gen['state_conditioning_mode'] == 'action_prefix'
            and gen['vla_model_variant'] == 'motion_parallel' and gen['rope_mode'] == 'shared_axes_v1'):
        raise ValueError('Unexpected G1 Trainer observation or RTC settings')
    if not (plan['task'] == 'G1' and plan['rtc'] == [15, 25]
            and plan['expert_channels'] == [26, 22] and gen['dataset_mlp_vocab'] == ['G1']
            and gen['motion_action_layout'] == HANDS_LAYOUT
            and (gen['state_dim'], gen['action_dim'], gen['future_action_steps']) == (44, 48, 48)
            and tuple(spec['source_views']) == VIEWS and spec['denoise_steps'] == 2):
        raise ValueError('G1 humaniom requires the three-view Flash State44 / Pose48 profile')
    stats = json.loads((root/'norms/action48_train_only.json').read_bytes())
    mean, std = (np.asarray(stats[key], dtype=np.float32) for key in ('mean', 'std'))
    if mean.shape != (48,) or std.shape != (48,) or not np.isfinite([mean, std]).all() or (std <= 0).any():
        raise ValueError('Invalid humaniom Pose48 statistics')
    support = dict(trained=True, sampler='training_flow', action_horizon=48,
                   min_prefix_steps=15, max_prefix_steps=25)
    return mean, std, support, image_geometry


def reasoner_inputs(processor, prompt, resized):
    from humaniom.contracts.humaniom_robot_state import reasoner_images

    return processor.prepare_policy_inputs(
        instruction=prompt, images=[frame.round().byte() for frame in reasoner_images(resized)],
        image_config={'height': 256, 'width': 256, 'resize_mode': 'stretch'})
