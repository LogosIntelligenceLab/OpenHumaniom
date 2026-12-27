"""Project source-bound absolute scalar joints into explicit Action/State layouts."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from humaniom.contracts.action import hand_joint_groups
from humaniom.contracts.human_motion import BODY_ACTION_LAYOUT
from humaniom.contracts.hand_joints import ACTION_DIM, ACTION_LAYOUT, BASE_DIM, BINDING_SCHEMA, HUMANIOM_ACTION_LAYOUT, joint_slot


def hand_joint_source_context(ctx):
    """Load canonical body slots before projecting native or masked hand joints."""
    if ctx.action_layout in (ACTION_LAYOUT, HUMANIOM_ACTION_LAYOUT):
        if ctx.action_dim != ACTION_DIM:
            raise ValueError(f"Native hand joint layout requires exactly {ACTION_DIM} Action dimensions")
        return replace(ctx, action_dim=BASE_DIM, action_layout=BODY_ACTION_LAYOUT)
    if (ctx.data_config.meta or {}).get("hand_joint_action"):
        raise ValueError(f"Hand joint source binding requires its explicit {ACTION_DIM} Action layout")
    return ctx


def _hand_joint_layout(config):
    return (config.meta or {}).get('hand_joint_layout', getattr(config, '_indexed_action_layout', ACTION_LAYOUT))


def observed_binding(binding):
    """Select measured feedback without interpreting commands as observations."""
    if binding is None:
        return None
    return binding.get('state_observation', binding if binding['quantity'] == 'observed' else None)


def hand_joint_semantics(config, *, layout=None):
    """Keep the inserted humaniom layout distinct from historical append-only caches."""
    meta = config.meta or {}
    layout = _hand_joint_layout(config) if layout is None else layout
    if layout not in (ACTION_LAYOUT, HUMANIOM_ACTION_LAYOUT):
        raise ValueError('Unknown source hand joint layout')
    enabled = meta.get('state_input_enabled', True)
    if type(enabled) is not bool:
        raise ValueError('Hand State input policy must be boolean')
    binding = validate_binding(meta.get('hand_joint_action'))
    if layout == ACTION_LAYOUT:
        return binding
    return dict(binding=binding, layout=layout,
                state='current_observed' if observed_binding(binding) is not None and enabled else 'masked')


def hand_joint_normalization_contract(config):
    """Retain each explicit layout's source binding and State policy in statistics."""
    return {'native_hand_joint_action': hand_joint_semantics(config)}


def hand_joint_identity(binding):
    """Use existing dataset projections to condition on the exact angle convention."""
    hands = sorted([dict(side=h['side'],model=h['model'],model_revision=h['model_revision'],
        coordinates=sorted([dict(joint=c['joint'],scale=c.get('scale',1.),offset=c.get('offset',0.))
                            for c in h['coordinates']],key=lambda c:c['joint'])) for h in binding['hands']],
        key=lambda h:h['side'])
    encoded = json.dumps(dict(hands=hands,quantity=binding['quantity']),sort_keys=True,separators=(',',':'))
    return 'hand_joint_v1_' + hashlib.blake2s(encoded.encode()).hexdigest()[:24]


def validate_binding(binding):
    """Reject ambiguous coordinate identities, roles, units and source contracts."""
    if binding is None:
        return None
    if (not isinstance(binding, dict) or binding.get('schema') != BINDING_SCHEMA
            or binding.get('target') != 'absolute'
            or binding.get('unit') != 'rad'
            or binding.get('quantity') not in ('observed', 'command', 'reference')
            or any(not isinstance(binding.get(k), str) or not binding[k] for k in ('source_id','source_version','identity'))
            or not isinstance(binding.get('hands'), list) or not binding['hands']):
        raise ValueError('Hand joints require an explicit absolute source/model/identity contract')
    sides, slots, coordinates = set(), set(), set()
    for hand in binding['hands']:
        side, model = hand.get('side'), hand.get('model')
        if (side not in ('left','right') or side in sides or not hand.get('model_revision')
                or not isinstance(hand.get('coordinates'), list) or not hand['coordinates']):
            raise ValueError('Hand joints require distinct sides and pinned named coordinates')
        sides.add(side)
        for channel in hand['coordinates']:
            if (not isinstance(channel, dict)
                    or set(channel) - {'joint','field','index','scale','offset','valid_field','valid_index'}
                    or not isinstance(channel.get('field'), str) or not channel['field']
                    or type(channel.get('index')) is not int or channel['index'] < 0):
                raise ValueError('Hand channel requires a named source field and nonnegative integer index')
            slot = joint_slot(model, channel.get('joint'), side)
            key = (channel['field'],channel['index'])
            if slot in slots or key in coordinates:
                raise ValueError('Hand joint slots and independent source coordinates must be unique')
            slots.add(slot); coordinates.add(key)
            scale, offset = channel.get('scale',1.), channel.get('offset',0.)
            if not np.isfinite([scale,offset]).all() or scale == 0:
                raise ValueError('Hand source angle decoder must be finite and invertible')
            if ('valid_field' in channel) != ('valid_index' in channel):
                raise ValueError('Hand validity requires both its source field and index')
            if 'valid_index' in channel and (type(channel['valid_index']) is not int or channel['valid_index'] < 0):
                raise ValueError('Hand validity requires a nonnegative integer index')
    observation = binding.get('state_observation')
    if observation is not None:
        if (not isinstance(observation, dict) or 'state_observation' in observation
                or observation.get('quantity') != 'observed'
                or any(observation.get(key) != binding.get(key) for key in
                       ('source_id', 'source_version', 'source_schema_path'))):
            raise ValueError('Hand State feedback must be observed and pinned to the Action source clock')
        validate_binding(observation)
        if observation['identity'] != hand_joint_identity(observation):
            raise ValueError('Hand State model or scalar coordinate identity changed')
        actions = {(hand['side'], hand['model'], hand['model_revision'], channel['joint'])
                   for hand in binding['hands'] for channel in hand['coordinates']}
        if any((hand['side'], hand['model'], hand['model_revision'], channel['joint']) not in actions
               for hand in observation['hands'] for channel in hand['coordinates']):
            raise ValueError('Hand State and Action must share the same named angle convention')
    return deepcopy(binding)


def validate_source_binding(config, binding):
    """Verify the saved hand joint mapping against the source decoder."""
    from humaniom.data.sources.lerobot.loaders.registry import resolve_lerobot_plugin

    provider=resolve_lerobot_plugin(config).build_hand_joint_binding
    if provider is None:
        raise ValueError('Native hand coordinates require a source-owned binding provider')
    expected=provider(config,source_id=binding['source_id'],source_version=binding['source_version'])
    if binding != expected:
        raise ValueError('Native hand binding differs from its pinned source/model decoder')


def configure_hand_joint_action(dataset, *, config, target_fps, layout=ACTION_LAYOUT):
    """Opt a lazy source into the new tail without replacing its existing recipe."""
    from humaniom.data.sources.lerobot.lazy.dataset import LazyLeRobotDataset

    if not isinstance(dataset,LazyLeRobotDataset) or dataset.action_transform is None:
        raise ValueError('Native hand joint layout requires a lazy canonical action transform')
    if getattr(dataset, '_episode_keep_steps_by_id', None):
        raise ValueError('Native hand joints require the original, uncompacted source clock')
    if not np.isfinite(target_fps) or target_fps <= 0:
        raise ValueError('Native hand joints require an explicit target clock')
    if layout not in (ACTION_LAYOUT, HUMANIOM_ACTION_LAYOUT) or (config.meta or {}).get('hand_joint_layout', layout) != layout:
        raise ValueError('Hand source and requested Action layout differ')
    binding = validate_binding((config.meta or {}).get('hand_joint_action'))
    if binding:
        validate_source_binding(config,binding)
        for field,shape in binding.get('virtual_fields',{}).items():
            if dataset._features.get(field,{}).get('shape')!=shape:
                raise ValueError('Native hand source-store virtual schema changed')
        if any((config.meta or {}).get(key) for key in ('frame_quality','motion_quality','command_frame_quality','observation_frame_quality')):
            if not binding.get('quality') and any('valid_field' not in c for h in binding['hands'] for c in h['coordinates']):
                raise ValueError('Published native hand QC requires explicit per-coordinate source validity bindings')
        if (binding['identity'] != hand_joint_identity(binding)
                or layout == ACTION_LAYOUT and config.dataset_mlp_name != binding['identity']):
            raise ValueError('Hand model/coordinate identity must select its exact dataset-specific projection')
        schema_path=binding.get('source_schema_path','meta/info.json')
        if schema_path not in ('meta/info.json','index.json'):
            raise ValueError('Native hand source schema path is not supported')
        if not (Path(dataset.root) / schema_path).is_file():
            raise FileNotFoundError(Path(dataset.root) / schema_path)
        dataset._parquet_columns=list(dict.fromkeys([*dataset._parquet_columns,*binding_columns(binding)]))
    dataset._hand_joint_action=dict(binding=binding,target_fps=float(target_fps))
    if layout == HUMANIOM_ACTION_LAYOUT:
        dataset._hand_joint_action.update(layout=layout, state_enabled=(config.meta or {}).get('state_input_enabled', True))
    if getattr(dataset,'_source_store_contract',None) is not None and binding:
        dataset._source_store_contract=dict(dataset._source_store_contract,
            native_hand_joint_action=hand_joint_semantics(config, layout=layout))
    dataset.strict_sample_errors=True
    return dataset


def validate_indexed_hand_joint_action(extension, config, *, verify_source=True):
    """Prevent a cached route from silently changing hand model or source columns."""
    configured=(config.meta or {}).get('hand_joint_action')
    layout = _hand_joint_layout(config)
    if extension is not None and (extension.get('layout', ACTION_LAYOUT) != layout
            or layout == HUMANIOM_ACTION_LAYOUT and extension.get('state_enabled') != (config.meta or {}).get('state_input_enabled', True)):
        raise ValueError('Hand layout or State policy changed; rebuild the source index')
    if extension is None:
        if configured:
            raise ValueError('Hand joint binding was added; rebuild the source index')
        return
    binding=validate_binding(extension.get('binding'))
    if binding != configured:
        raise ValueError('Hand joint binding changed; rebuild the source index')
    if binding and (binding['identity'] != hand_joint_identity(binding)
                    or layout == ACTION_LAYOUT and config.dataset_mlp_name != binding['identity']):
        raise ValueError('Indexed hand coordinate identity changed; rebuild the source index')
    target_fps = extension.get('target_fps')
    if (not isinstance(target_fps, (float, int)) or not np.isfinite(target_fps) or target_fps <= 0
            or target_fps != getattr(config, '_indexed_action_fps', target_fps)):
        raise ValueError('Hand joint target clock changed; rebuild the source index')
    if binding and verify_source:
        validate_source_binding(config,binding)


def binding_columns(binding):
    if not binding:
        return []
    hands = binding['hands'] + (binding.get('state_observation') or {}).get('hands', [])
    return sorted({c[key] for h in hands for c in h['coordinates']
                   for key in ('field','valid_field') if key in c}) if binding else []


def _column(arrays, key, index):
    value = np.asarray(arrays[key])
    if value.ndim == 1 and index == 0 and len(value):
        return value
    if value.ndim != 2 or index >= value.shape[1] or not len(value):
        raise ValueError(f'Hand source field has an incompatible shape: {key}[{index}]')
    return value[:,index]


def load_hand_joint_quality(dataset, binding, episode, arrays):
    if not binding or not binding.get('quality'):
        return None
    from humaniom.data.action.frame_quality import _store

    fields={c['field']for h in binding['hands']for c in h['coordinates']}
    frames=len(arrays[next(iter(fields))]);reference=binding['quality']
    quality=_store(reference['index']).scalar_observations(
        episode,str(dataset._parquet_path(episode)),frames,getattr(dataset,'source_store',None),
        unscored_shapes=tuple((field,1 if np.asarray(arrays[field]).ndim==1 else np.asarray(arrays[field]).shape[1])
                             for field in binding.get('unscored_quality_fields',[])))
    if not fields.issubset(quality):
        raise ValueError('Published QC lacks named raw hand coordinates')
    return quality


def _channel_samples(arrays, channel, ids, quality):
    raw = _column(arrays, channel['field'], channel['index'])
    if np.any(ids < 0) or np.any(ids >= len(raw)):
        raise ValueError('Hand source frame is outside its episode')
    values = raw[ids].astype(np.float64)
    valid = np.isfinite(values)
    if quality is not None:
        if channel['field'] not in quality:
            raise ValueError('Published QC lacks named raw hand coordinates')
        observed, _ = quality[channel['field']]
        if observed.shape != np.asarray(arrays[channel['field']]).shape:
            raise ValueError('Native scalar QC channel shape differs from its raw source')
        valid &= (observed if observed.ndim == 1 else observed[:, channel['index']])[ids]
    if 'valid_field' in channel:
        flags = _column(arrays, channel['valid_field'], channel['valid_index'])
        if len(flags) != len(raw) or not np.isin(flags[ids], [0, 1]).all():
            raise ValueError('Hand joint source validity must be aligned and binary')
        valid &= flags[ids].astype(bool)
    decoded = np.where(valid, values, 0) * float(channel.get('scale', 1.)) + float(channel.get('offset', 0.))
    return np.where(valid, decoded, 0), valid


def apply_hand_joint_action(dataset, item, extension=None, *, transform=None):
    """Use one extension entry for ordinary, indexed and platform windows."""
    from humaniom.data.action.transforms import get_action_transform_metadata

    extension = dataset._hand_joint_action if extension is None else extension
    binding = extension['binding']; episode = int(item['episode_index'])
    arrays = dataset._load_episode_parquet(episode) if binding else {}
    if binding and any(len(arrays[field]) != dataset._ep_to_length[episode] for field in binding_columns(binding)):
        raise ValueError('Native hand columns do not share the production episode clock')
    quality = load_hand_joint_quality(dataset, binding, episode, arrays)
    observation = observed_binding(binding)
    state_quality = (load_hand_joint_quality(dataset, observation, episode, arrays)
                     if observation is not binding else quality)
    return append_hand_joint_action(item, arrays=arrays, binding=binding, anchor=int(item['frame_index']),
        source_fps=dataset._fps, target_fps=extension['target_fps'],
        action_frame_offset=get_action_transform_metadata(transform or dataset.action_transform).action_frame_offset,
        quality=quality, state_quality=state_quality,
        **{key: extension[key] for key in ('layout', 'state_enabled') if key in extension})


def append_hand_joint_action(item, *, arrays, binding, anchor, source_fps, target_fps, action_frame_offset,
                             quality=None, state_quality=None, layout=ACTION_LAYOUT, state_enabled=True):
    """Scatter absolute targets; never use the State tail, anchor angles or bone mask."""
    if layout not in (ACTION_LAYOUT, HUMANIOM_ACTION_LAYOUT) or type(state_enabled) is not bool:
        raise ValueError('Unknown hand layout or State input policy')
    action = item['action']
    if (not torch.is_tensor(action) or action.ndim != 2 or action.shape[1] != BASE_DIM
            or type(action_frame_offset) is not int or action_frame_offset not in (0,1)
            or type(anchor) is not int or anchor < 0
            or not np.isfinite([source_fps,target_fps]).all() or min(source_fps,target_fps) <= 0):
        raise ValueError('Hand joint extension requires a legacy225 packet and its declared target clock')
    binding = validate_binding(binding)
    if binding and binding.get('quality') and quality is None:
        raise ValueError('Native hand coordinates require their published raw QC')
    quality = quality if binding and binding.get('quality') else None
    prefix_mask = item.get('action_component_mask')
    if prefix_mask is None:
        prefix_mask = torch.as_tensor(item['action_dim_mask'],device=action.device,dtype=torch.bool).expand_as(action)
    if prefix_mask.shape != action.shape:
        raise ValueError('Legacy hand-extension mask must match action [T,225]')
    geometry, joints = hand_joint_groups(layout)
    output = action.new_zeros((len(action),ACTION_DIM)); output[:,geometry] = action
    mask = torch.zeros_like(output,dtype=torch.bool); mask[:,geometry] = prefix_mask
    if binding:
        queries = anchor + (np.arange(len(action))+action_frame_offset)*source_fps/target_fps
        queries = np.where(abs(queries-np.rint(queries)) < 1e-8,np.rint(queries),queries)
        for hand in binding['hands']:
            for channel in hand['coordinates']:
                raw = _column(arrays,channel['field'],channel['index'])
                if anchor >= len(raw):
                    raise ValueError('Hand source anchor is outside its episode')
                local = np.clip(queries,0,len(raw)-1)
                lower, upper = np.floor(local).astype(int), np.ceil(local).astype(int)
                decoded, good = _channel_samples(arrays, channel, np.stack((lower, upper)), quality)
                if quality is not None:
                    _, edges = quality[channel['field']]
                    if len(edges):
                        crossed=(upper!=lower)&edges[np.minimum(lower,len(edges)-1),channel['index']]
                        good &= ~crossed
                valid = good.all(0) & (queries <= len(raw)-1+1e-8)
                weight = local-lower
                values = decoded[0]*(1-weight)+decoded[1]*weight
                slot = joint_slot(hand['model'],channel['joint'],hand['side'],layout=layout)
                output[:,slot] = torch.as_tensor(np.where(valid,values,0),device=action.device,dtype=action.dtype)
                mask[:,slot] = torch.as_tensor(valid,device=action.device)
    if 'action_is_pad' in item:
        padded = torch.as_tensor(item['action_is_pad'],device=action.device,dtype=torch.bool)
        if padded.shape != (len(action),):
            raise ValueError('Hand action padding must have shape [T]')
        mask[:,joints] &= ~padded[:,None]
        output[:,joints] = torch.where(mask[:,joints],output[:,joints],0)
    item.update(action=output,action_component_mask=mask,action_dim_mask=mask.any(0))
    if layout == HUMANIOM_ACTION_LAYOUT:
        item['action_layout'] = layout
        canonical = item.get('_canonical_state')
        if canonical is not None:
            item['_canonical_state'] = project_hand_joint_state(canonical, arrays=arrays, binding=binding,
                frames=[anchor], quality=state_quality if state_quality is not None else quality,
                state_enabled=state_enabled)
    return item


def project_hand_joint_state(canonical, *, arrays, binding, frames, quality=None, state_enabled=True):
    """Share current-only scalar decoding between individual and sparse State batches."""
    values = torch.as_tensor(canonical['values'])
    valid = torch.as_tensor(canonical['dim_mask'], dtype=torch.bool, device=values.device)
    count = 1 if values.ndim == 1 else len(values)
    if (values.ndim not in (1, 2) or values.shape[-1] != 294 or valid.shape != values.shape
            or len(frames) != count or not canonical.get('layout') or type(state_enabled) is not bool):
        raise ValueError('humaniom State requires matching original294 values, masks and current frame IDs')
    geometry, _ = hand_joint_groups(HUMANIOM_ACTION_LAYOUT, total_dim=358)
    output = values.new_zeros((*values.shape[:-1], 358)); output[...,geometry] = values
    masks = valid.new_zeros(output.shape); masks[...,geometry] = valid
    state = dict(canonical, values=output, dim_mask=masks,
        layout=canonical['layout'] + '_humaniom_hand_joints_358')
    observation = observed_binding(binding)
    if observation is not None and state_enabled:
        output = state['values'].reshape(count, 358)
        masks = state['dim_mask'].reshape(count, 358)
        observation = validate_binding(observation)
        if observation.get('quality') and quality is None:
            raise ValueError('Native hand coordinates require their published raw QC')
        for hand in observation['hands']:
            for channel in hand['coordinates']:
                angles, good = _channel_samples(arrays, channel, np.asarray(frames, dtype=np.int64),
                    quality if observation.get('quality') else None)
                slot = joint_slot(hand['model'], channel['joint'], hand['side'], layout=HUMANIOM_ACTION_LAYOUT)
                output[:, slot] = torch.as_tensor(angles, dtype=values.dtype, device=values.device)
                masks[:, slot] = torch.as_tensor(good, device=values.device)
    state['source_binding'] = dict(canonical.get('source_binding') or {},
        native_hand_joint_action=dict(binding=binding, layout=HUMANIOM_ACTION_LAYOUT,
            state='current_observed' if observation is not None and state_enabled else 'masked'))
    return state
