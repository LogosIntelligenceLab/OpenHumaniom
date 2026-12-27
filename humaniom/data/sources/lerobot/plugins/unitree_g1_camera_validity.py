"""Published recorded-camera exclusions without changing action windows."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from humaniom.data.path_aliases import resolve_portable_path


class CameraWindowValidity:
    """Replace unavailable view blocks with declared padding, preserving actions."""

    def __init__(self, reference, labels, *, selected_view_ids, recorded_camera_keys):
        path = Path(resolve_portable_path(reference['index']))
        raw = path.read_bytes()
        policy = json.loads(raw)
        if policy.get('schema') != 'unitree_g1_camera_validity_v1':
            raise ValueError('Unsupported recorded-camera validity schema')
        self.segments = {int(row['episode_index']): row for row in labels['segments']}
        self.view_ids = dict(selected_view_ids)
        recorded = set(recorded_camera_keys)
        lengths = {}
        for row in self.segments.values():
            original = int(row['source_episode_index'])
            lengths[original] = max(lengths.get(original, 0), int(row['source_end_frame_exclusive']))
        self.ranges = {}
        for episode, cameras in policy.get('episodes', {}).items():
            original = int(episode)
            if original not in lengths:
                raise ValueError('Camera validity references an unknown source episode')
            checked = {}
            for key, intervals in cameras.items():
                if key not in recorded or 'wrist' not in key:
                    raise ValueError('Camera exclusions require an explicitly recorded wrist view')
                end = 0
                for interval in intervals:
                    if (not isinstance(interval, list) or len(interval) != 2
                            or any(type(value) is not int for value in interval)
                            or not end <= interval[0] < interval[1] <= lengths[original]):
                        raise ValueError('Camera validity intervals must be ordered half-open source frames')
                    end = interval[1]
                checked[key] = intervals
            self.ranges[original] = checked

    def __call__(self, output, *, episode_index, frame_index, frame_span, history_frame_indices=None):
        segment = self.segments[int(episode_index)]
        begin = int(segment['source_start_frame']) + int(frame_index)
        end = min(int(segment['source_end_frame_exclusive']), begin + int(frame_span))
        if not int(segment['source_start_frame']) <= begin < end:
            raise ValueError('Camera validity window is outside its physical control interval')
        original = int(segment['source_episode_index'])
        excluded = {
            int(self.view_ids[key]) for key, intervals in self.ranges.get(original, {}).items()
            if key in self.view_ids and any(start < end and stop > begin for start, stop in intervals)
        }
        history_excluded = excluded
        if history_frame_indices is not None:
            first, last = int(segment['source_start_frame']), int(segment['source_end_frame_exclusive'])
            history = [first + int(index) for index in history_frame_indices]
            if any(not first <= index < last for index in history):
                raise ValueError('Camera validity history is outside its physical control interval')
            history_excluded = {
                int(self.view_ids[key]) for key, intervals in self.ranges.get(original, {}).items()
                if key in self.view_ids and any(start <= index < stop for start, stop in intervals for index in history)
            }
        if not excluded and not history_excluded:
            return output
        result = dict(output)
        if excluded and '_reasoner_current_images' in result:
            result['_reasoner_current_images'] = [
                {**image, 'pixels': torch.zeros_like(image['pixels']), 'is_pad': True}
                if int(image['view_id']) in excluded else image
                for image in result['_reasoner_current_images']
            ]
        for video, views, pad, loss in (
            ('current_video', 'current_view_indices', 'current_video_is_pad', None),
            ('sparse_history_video', 'sparse_history_view_indices', 'sparse_history_video_is_pad', None),
            ('future_video', 'future_view_indices', 'future_video_is_pad', 'future_video_loss_mask'),
        ):
            if video not in result:
                continue
            indices = torch.as_tensor(result[views])
            positions = torch.zeros_like(indices, dtype=torch.bool)
            block_excluded = history_excluded if video == 'sparse_history_video' else excluded
            for view_id in block_excluded:
                positions |= indices == view_id
            if not bool(positions.any()):
                continue
            value = result[video]
            if value.ndim != 4 or int(value.shape[1]) != int(indices.numel()):
                raise ValueError('Recorded-camera validity requires unbatched time-concatenated views')
            if bool(positions.all()):
                raise ValueError('Camera validity cannot remove every observed view')
            value = value.clone()
            value[:, positions] = 0
            result[video] = value
            padding = torch.as_tensor(result[pad]).clone()
            padding[positions] = True
            result[pad] = padding
            if loss is not None:
                weights = torch.as_tensor(result[loss]).clone()
                weights[positions] = 0
                result[loss] = weights
        return result
