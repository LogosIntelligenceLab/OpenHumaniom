"""Collatable DatasetPlan buckets with source-specific spatial presets."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json

from humaniom.data.sampling import BucketSource, MixedShapeBucket


def build_mixed_resolution_buckets(shape_buckets):
    """Keep temporal/view/action contracts while allowing spatial resizing."""
    groups = defaultdict(list)
    for bucket in shape_buckets:
        if bucket.multiview_layout != 'time':
            raise ValueError('DatasetPlan mixed resolution requires time multiview layout')
        contract = deepcopy(bucket.batch_video_shape_contract)
        if not contract:
            raise ValueError('DatasetPlan mixed resolution requires resolved shape contracts')
        contract.pop('per_view_size', None)
        for field in contract['fields'].values():
            shape = field.get('shape')
            if isinstance(shape, list) and len(shape) == 4:
                shape[-2:] = ['height', 'width']
        view = bucket.view_contract or {}
        identity = {'version': 'dataset_plan_mixed_resolution_v1', 'batch': contract,
                    'views': view.get('view_counts'), 'shuffle': view.get('shuffle_policy'),
                    'action': bucket.action_contract, 'action_signature': bucket.action_signature}
        key = json.dumps(identity, sort_keys=True, separators=(',', ':'))
        groups[key].append(bucket)
    result = []
    for index, (key, buckets) in enumerate(sorted(groups.items())):
        source_indices = [b.source_index for b in buckets]
        if len(set(source_indices)) != len(source_indices):
            raise ValueError('Mixed resolution requires one repo stream per source in each bucket')
        result.append(MixedShapeBucket(
            id='mixed_plan::' + hashlib.blake2s(key.encode()).hexdigest()[:24],
            bucket_index=index, modality='video_action', training_mode='video_action',
            sources=tuple(BucketSource(source_index=b.source_index, source_id=b.source_id,
                                      repo_id=b.repo_id, indices=b.indices,
                                      height=b.height, width=b.width)
                          for b in sorted(buckets, key=lambda b: (b.source_index, b.id))),
        ))
    return tuple(result)
