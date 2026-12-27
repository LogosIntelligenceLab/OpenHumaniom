"""G1 checkpoint image grids, without camera IO or model initialization."""

import numpy as np

from humaniom.contracts.image_geometry import SOURCE_SCALE_POLICIES


def prepared_camera_rgb(image, geometry):
    """Read preprocessed FP32 pixels without resizing or quantization."""
    value = np.asarray(image)
    if (geometry.get('schema') not in SOURCE_SCALE_POLICIES
            or value.shape != (*geometry['canvas_hw'], 3)
            or value.dtype != np.float32 or not np.isfinite(value).all()):
        raise ValueError('Prepared image differs from its pixel contract')
    return np.ascontiguousarray(value)


def board_half_observation(observation, *, geometry, keep_sensor_pair=False, source_jpeg=False,
                           image_executor=None):
    """Apply the training resize and padding on the sending host."""
    import torch
    from humaniom.contracts.unitree_g1_camera import CAMERAS
    from humaniom.data.vision.image_geometry import resize_and_pad_frames

    result = dict(observation)
    if 'prepared_image_geometry' in result:
        if result['prepared_image_geometry'] != geometry:
            raise ValueError('Prepared pixels belong to another checkpoint geometry')
        for camera in geometry['cameras']:
            key = CAMERAS[camera['source_key']][0]
            prepared_camera_rgb(result[key], geometry)
        return result
    packet = result.pop('head_stereo_jpeg', None)
    if keep_sensor_pair:
        result['head_sensor'] = np.asarray(observation['head']).copy()
        identities = observation.get('geometry_frame_ids')
        capture = observation.get('image_capture_s')
        right = observation.get('head_right')
        if (source_jpeg and isinstance(packet, dict) and packet.get('capture_s') == capture
                and isinstance(capture, (int, float)) and np.isfinite(capture) and capture > 0
                and isinstance(packet.get('data'), bytes)
                and 0 < len(packet['data']) <= 8 * 1024 * 1024
                and identities == {'left': repr(float(capture)), 'right': repr(float(capture))}
                and isinstance(right, np.ndarray) and right.dtype == np.uint8
                and right.shape == result['head_sensor'].shape):
            import hashlib
            result['head_stereo_jpeg'] = dict(schema='humaniom.source_stereo_jpeg.v1',
                data=packet['data'], capture_s=capture, frame_ids=dict(identities),
                sensor_hw=list(right.shape[:2]), rgb_sha256={
                    'left': hashlib.sha256(result['head_sensor'].tobytes()).hexdigest(),
                    'right': hashlib.sha256(np.ascontiguousarray(right).tobytes()).hexdigest()})
            del result['head_sensor'], result['head_right']
    def prepare_view(camera):
        key = CAMERAS[camera['source_key']][0]
        raw = task_camera_rgb(observation[key], {'output_hw': camera['source_hw']})
        pixels = resize_and_pad_frames(
            torch.from_numpy(raw).permute(2, 0, 1),
            source_hw=camera['source_hw'], canvas_hw=geometry['canvas_hw'],
            scale_denominator=geometry['scale_denominator'], scale_numerator=geometry.get('scale_numerator', 1),
        )
        return key, pixels.permute(1, 2, 0).contiguous().numpy()

    cameras = geometry['cameras']
    if image_executor is not None and len(cameras) > 1:
        queued = [image_executor.submit(prepare_view, camera) for camera in cameras[1:]]
        result.update([prepare_view(cameras[0]), *(work.result() for work in queued)])
    else:
        result.update(map(prepare_view, cameras))
    result['prepared_image_geometry'] = geometry
    return result


def source_jpeg_pair(packet, *, frame_ids, sensor_hw):
    """Restore the original camera RGB only when its hashes and frame identity match."""
    import hashlib
    import io
    from PIL import Image

    data = packet.get('data') if isinstance(packet, dict) else None
    capture = packet.get('capture_s') if isinstance(packet, dict) else None
    if (not isinstance(packet, dict) or packet.get('schema') != 'humaniom.source_stereo_jpeg.v1'
            or not isinstance(data, bytes) or not 0 < len(data) <= 8 * 1024 * 1024
            or packet.get('sensor_hw') != list(sensor_hw)
            or not isinstance(capture, (int, float)) or not np.isfinite(capture) or capture <= 0
            or frame_ids != {'left': repr(float(capture)), 'right': repr(float(capture))}
            or packet.get('frame_ids') != frame_ids):
        raise ValueError('Source stereo JPEG grid or frame identity differs')
    with Image.open(io.BytesIO(data)) as image:
        if image.format != 'JPEG' or image.size != (sensor_hw[1] * 2, sensor_hw[0]):
            raise ValueError('Source stereo JPEG dimensions differ')
        rgb = np.asarray(image.convert('RGB'))
    pair = (np.ascontiguousarray(rgb[:, :sensor_hw[1]]),
            np.ascontiguousarray(rgb[:, sensor_hw[1]:]))
    if packet.get('rgb_sha256') != {
            key: hashlib.sha256(value.tobytes()).hexdigest()
            for key, value in zip(('left', 'right'), pair)}:
        raise ValueError('Source stereo JPEG decoded RGB digest differs')
    return pair


def _rgb(image: np.ndarray) -> np.ndarray:
    value = np.asarray(image)
    if (value.ndim != 3 or value.shape[2] != 3 or value.dtype != np.uint8
            or min(value.shape[:2]) < 1):
        raise ValueError("G1 image must be nonempty HWC uint8 RGB")
    return np.ascontiguousarray(value)


def resize_rgb(image: np.ndarray, width: int, height: int,
               interpolation: str = "BILINEAR") -> np.ndarray:
    """Resize HWC uint8 RGB with FFmpeg swscale, matching decoder-side sampling.

    Use bilinear interpolation by default without lossy re-encoding.
    """
    import av

    value = _rgb(image)
    if (value.shape[1], value.shape[0]) == (width, height):
        return value.copy()
    frame = av.VideoFrame.from_ndarray(value, format="rgb24")
    return frame.reformat(width=width, height=height, format="rgb24",
                          interpolation=interpolation).to_ndarray(format="rgb24")


def task_camera_rgb(image: np.ndarray, camera: dict) -> np.ndarray:
    """Preserve raw pixels. The checkpoint geometry owns all resizing and padding."""
    value = _rgb(image)
    if tuple(camera["output_hw"]) != value.shape[:2]:
        raise ValueError("G1 camera dimensions differ from the checkpoint source grid")
    return value.copy()
