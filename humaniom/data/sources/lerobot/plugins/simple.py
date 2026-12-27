"""Native SIMPLE AMO control targets; no TCP or motion retargeting."""
import json

import torch

from humaniom.data.action.transforms import _annotate_action_transform
from humaniom.data.sources.lerobot.plugin import LeRobotSourcePlugin


def make_simple_action_transform():
    def transform(item):
        action = torch.as_tensor(item['action'], dtype=torch.float32)
        state = torch.as_tensor(item['states'], dtype=torch.float32)
        if action.ndim != 2 or action.shape[-1] != 36 or state.shape[-1] != 32:
            raise ValueError('SIMPLE requires native action[T,36] and states[...,32]')
        if not torch.isfinite(action).all() or not torch.isfinite(state).all():
            raise ValueError('Nonfinite SIMPLE action/state')
        item.update(action=action, action_dim_mask=torch.ones(36, dtype=torch.bool),
                    action_format='simple_amo_absolute_36', action_delta_reference='absolute')
        return item
    transform = _annotate_action_transform(transform, resamples_to_target_fps=True,
                                          required_state_keys=('states',), action_frame_offset=0)
    transform._humaniom_compiled_factory_recipe = {
        'module': __name__, 'factory': 'make_simple_action_transform', 'kwargs': {}}
    return transform


def resolve_episode_instructions(dataset):
    """Resolve SIMPLE's integer episode task references before index capture."""
    inverse = {str(text): index for index, text in dataset._tasks.items()}
    for episode, value in dataset._ep_to_task.items():
        text = str(value).strip()
        if isinstance(value, int) or text.isdecimal():
            index = int(value)
            if index not in dataset._tasks:
                raise ValueError(f'Missing SIMPLE task {index} for episode {episode}')
            text = str(dataset._tasks[index]).strip()
        else:
            index = inverse.get(text, dataset._ep_to_task_index[episode])
        if not text or text.isdecimal():
            raise ValueError(f'SIMPLE episode {episode} has no natural-language task')
        dataset._ep_to_task[episode] = text
        dataset._ep_to_task_index[episode] = index


def load_simple_dataset(ctx):
    from humaniom.data.sources.lerobot.lazy import LazyLeRobotDataset
    config = ctx.data_config
    info = json.loads((ctx.data_path/'meta/info.json').read_text())
    if ctx.action_layout != 'simple_36' or float(info['fps']) != 50 or ctx.action_fps != 50:
        raise ValueError('SIMPLE AMO uses simple_36 at native 50 Hz')
    if (config.meta or {}).get('control_profile') != 'simple_amo_absolute_36':
        raise ValueError('An explicit SIMPLE AMO control profile is required')
    dataset = LazyLeRobotDataset(repo_id=config.repo_id, root=ctx.data_path,
        episodes=config.selection.episodes, image_transforms=ctx.image_transforms,
        chunk_size=ctx.chunk_size, action_chunk_extra=0,
        select_video_keys=config.select_video_keys, select_state_keys=['states'],
        select_action_keys=['action'], split=ctx.split, weight=config.selection.weight,
        target_image_size=ctx.target_image_size,
        multi_text_training=bool(getattr(config, "multi_text_training", False)),
        video_backend=ctx.video_backend,
        action_transform=make_simple_action_transform(), keep_steps_path=ctx.keep_steps_path)
    resolve_episode_instructions(dataset)
    return dataset


PLUGIN = LeRobotSourcePlugin(name='simple', load_dataset=load_simple_dataset,
                            build_action_transform=make_simple_action_transform)
