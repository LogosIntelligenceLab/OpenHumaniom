"""Replay candidate for the G1 ROS-camera JPEG transport."""
import math
from types import SimpleNamespace

import numpy as np

from deployment.robots.unitree_g1.ros_observations import decode_image
from humaniom.contracts.unitree_g1_camera import CAMERAS
from humaniom.serve.g1_images import board_half_observation

KEY = 'source_camera_jpeg_v1'
MAX_JPEG_BYTES = 8 * 1024 * 1024
LAYOUTS = frozenset(('left', 'stereo-left', 'stereo'))

def camera_keys(geometry):
    return tuple(CAMERAS[item['source_key']][0] for item in geometry['cameras'])

def prepare_request(observation, *, fallback, geometry):
    bundle = observation.get(KEY)
    if bundle is None:
        return fallback(observation)
    keys = camera_keys(geometry)
    if not isinstance(bundle, dict) or not isinstance(bundle.get('frames'), dict):
        raise ValueError('Invalid camera JPEG bundle')
    if set(bundle['frames']) != set(keys)-{'head_right'}:
        # Older board versions and non-ROS sources keep the proven FP32 path.
        value = dict(observation)
        value.pop(KEY, None)
        return fallback(value)
    request = {k: v for k,v in observation.items()
               if k not in {*keys, 'head_right', 'head_stereo_jpeg', 'head_sensor', 'prepared_image_geometry'}}
    return request

def decode_request(observation, *, geometry, keep_sensor_pair, image_executor=None):
    bundle = observation[KEY]
    if not isinstance(bundle, dict) or set(bundle) != {'head_layout','frames'}:
        raise ValueError('Invalid source JPEG observation')
    layout = bundle['head_layout']
    keys = camera_keys(geometry)
    if layout not in LAYOUTS or ((keep_sensor_pair or 'head_right' in keys) and layout=='left'):
        raise ValueError('Source JPEG layout does not contain the required stereo pair')
    frames = bundle['frames']
    if not isinstance(frames, dict) or set(frames)!=set(keys)-{'head_right'}:
        raise ValueError('Source JPEG set differs from required model views')
    stamps = {}
    for key, frame in frames.items():
        if not isinstance(frame,dict) or set(frame)!={'data','capture_s'}:
            raise ValueError('Invalid source JPEG frame fields')
        payload,stamp = frame['data'],frame['capture_s']
        if (not isinstance(payload,bytes) or not 0 < len(payload) <= MAX_JPEG_BYTES
                or not isinstance(stamp,(int,float)) or not math.isfinite(stamp) or stamp<=0):
            raise ValueError('Invalid source JPEG payload or capture time')
        stamps[key]=stamp
    if stamps['head']!=observation.get('image_capture_s') or max(stamps.values())-min(stamps.values())>.1:
        raise ValueError('Source JPEG stamps differ from the selected observation')
    def decode(key):
        wanted = ('stereo' if keep_sensor_pair or 'head_right' in keys else layout) if key=='head' else 'left'
        return key, decode_image(SimpleNamespace(format='jpeg',data=frames[key]['data']),wanted)
    present=[key for key in keys if key!='head_right']
    images=dict(image_executor.map(decode,present)) if image_executor is not None else dict(map(decode,present))
    if keep_sensor_pair or 'head_right' in keys:
        head=images['head']
        if head.shape[1]%2:
            raise ValueError('Unequal eyes in the source head JPEG')
        images['head'], images['head_right']=(np.ascontiguousarray(x) for x in np.split(head,2,axis=1))
        expected={key:repr(float(stamps['head'])) for key in ('left','right')}
        if keep_sensor_pair and observation.get('geometry_frame_ids')!=expected:
            raise ValueError('Source JPEG does not match the committed stereo frame identity')
    value={k:v for k,v in observation.items() if k!=KEY}
    value.update(images)
    return board_half_observation(value,geometry=geometry,keep_sensor_pair=keep_sensor_pair,image_executor=image_executor)
