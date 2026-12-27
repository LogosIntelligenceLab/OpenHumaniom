"""Shared offline/online estimated stereo inputs for isolated geometry policies.

Coordinates use the recorded left camera, with unknown metric scale removed
by each frame's median valid depth. The same rectifier, teacher and confidence
rules must be used by cache generation and B serving. This is estimated geometry,
not camera calibration. Original policy RGB and state/action tensors are untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from humaniom.contracts.artifacts import artifact_digest


TEACHER_WEIGHT_SHA256 = '7aee85948373da62b0503c2542507129a3e7cab9d97d10e6790d89512a7db214'
GEOMETRY_CONTRACT = 'estimated_left_camera_relative_v1'
TARGET_CONTRACT = 'log_median_relative_inverse_depth_left_half_pad8_v1'
MULTIVIEW_TARGET_CONTRACT = 'log_median_relative_inverse_depth_source_half_center_pad_v2'


def auxiliary_target_grid(numerator, denominator, canvas_hw=(416, 480)):
    """Project original-left half-size supervision onto its actual policy canvas."""
    if numerator.shape != denominator.shape or numerator.ndim != 2:
        raise ValueError('Geometry numerator and confidence must share a 2D image grid')
    if len(canvas_hw) != 2 or any(type(x) is not int or x % 32 for x in canvas_hw):
        raise ValueError('Geometry policy canvas must align to32')
    dh, dw = np.asarray(canvas_hw) - np.asarray(numerator.shape)
    if min(dh, dw) < 0:
        raise ValueError('Geometry canvas must contain the unchanged half-size head image')
    padding = (int(dh // 2), int(dh - dh // 2), int(dw // 2), int(dw - dw // 2))
    numerator = cv2.copyMakeBorder(numerator, *padding, cv2.BORDER_CONSTANT)
    denominator = cv2.copyMakeBorder(denominator, *padding, cv2.BORDER_CONSTANT)
    num = cv2.resize(numerator, (32, 32), interpolation=cv2.INTER_AREA)
    den = cv2.resize(denominator, (32, 32), interpolation=cv2.INTER_AREA)
    return num / np.maximum(den, 1e-6), den.clip(0, 1)


def restore_teacher_runtime_args(model):
    """Migrate the pinned older serialized runtime args using upstream defaults.

    The official source's make_plugin_onnx.py uses normalize=True when older
    checkpoints lack this field; both cost-volume builders have the same default.
    Keep this compatibility at the loader boundary, without modifying vendor code.
    """
    if 'normalize' not in model.args:
        model.args.normalize = True
    if type(model.args.normalize) is not bool:
        raise ValueError('Stereo cost-volume normalize must be a boolean')
    model.args.max_disp = 192
    model.args.valid_iters = 4


@dataclass(frozen=True)
class GeometryFrame:
    """Fixed-shape frame cache; false validity means retain the RGB-only sample."""
    target: np.ndarray
    weight: np.ndarray
    points: np.ndarray
    valid: np.ndarray

    @classmethod
    def empty(cls):
        return cls(np.zeros((1, 32, 32), np.float32), np.zeros((1, 32, 32), np.float32),
                   np.zeros((1024, 7), np.float32), np.zeros(1024, bool))


class StereoRectifier:
    """Fixed fit, signed eye convention, and exact original-left projection."""
    size = (464, 400)

    def __init__(self, fit_record: dict):
        fit = fit_record['fit']
        old_width, old_height = fit_record['processing_size']
        scale = np.diag([self.size[0] / old_width, self.size[1] / old_height, 1.])
        self.camera = scale @ np.asarray(fit['camera_matrix_assumed_estimated'], np.float64)
        self.projection = scale @ np.asarray(fit['rectified_projection'], np.float64)
        rotation = np.asarray(fit['rotation_estimated'], np.float64)
        translation = np.asarray(fit['translation_unit_baseline'], np.float64).reshape(3, 1)
        self.left_rotation, right_rotation, *_ = cv2.stereoRectify(
            self.projection, np.zeros(5), self.projection, np.zeros(5), self.size,
            rotation, translation, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
        )
        baseline_x = float((right_rotation @ translation)[0, 0])
        if abs(baseline_x) < .8:
            raise ValueError('Estimated rig does not support horizontal stereo')
        self.flip = baseline_x > 0
        width, height = self.size
        self.q = np.asarray([[1., 0, 0, -width / 2], [0, 1., 0, -height / 2],
                             [0, 0, 0, self.projection[0, 0]], [0, 0, -1 / baseline_x, 0]])
        self.maps = [cv2.fisheye.initUndistortRectifyMap(
            self.camera, np.zeros(4), r, self.projection, self.size, cv2.CV_32FC1
        ) for r in (self.left_rotation, right_rotation)]
        self.fit_quality = .5 if fit['selected']['focal_grid_boundary'] else 1.

    def rectify(self, left_bgr, right_bgr):
        pair = []
        for image, maps in zip((left_bgr, right_bgr), self.maps):
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError('Stereo images must be synchronized HWC BGR arrays')
            image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
            image = cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            pair.append(image)
        return pair

    def artifacts(self, left_bgr, right_bgr, forward, reverse, *, include_target=True,
                  target_canvas_hw=(416, 480)):
        """Convert positive teacher disparities into left-frame sparse geometry.

        forward is for convention-corrected left/right; reverse is a positive
        disparity inferred from horizontally flipped right/left then unflipped.
        Both are [400,464]. No nearest-time frame or metric baseline is inferred.
        """
        width, height = self.size
        if forward.shape != (height, width) or reverse.shape != forward.shape:
            raise ValueError('Teacher disparity size does not match the fixed rectifier')
        work_left = np.fliplr(left_bgr).copy() if self.flip else left_bgr
        work_right = np.fliplr(right_bgr).copy() if self.flip else right_bgr
        yy, xx = np.indices((height, width), dtype=np.float32)
        xr = xx - forward
        sampled = cv2.remap(reverse.astype(np.float32), xr, yy, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=-999)
        error = np.abs(forward - sampled)
        gray = cv2.cvtColor(work_left, cv2.COLOR_BGR2GRAY).astype(np.float32)
        texture = cv2.boxFilter(gray * gray, -1, (7, 7)) - cv2.boxFilter(gray, -1, (7, 7)) ** 2
        right_luma = cv2.remap(work_right.max(2), xr, yy, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT)
        valid = np.isfinite(forward) & (forward > 1) & (forward < 189) & (error <= 1.5)
        valid &= (texture > 4) & (work_left.max(2) > 15) & (right_luma > 15) & (xr > 3) & (xr < width - 4)
        quality = np.exp(-error / 1.5).astype(np.float32) * self.fit_quality
        disparity = forward.astype(np.float32)
        if self.flip:
            disparity = -np.fliplr(disparity).copy()
            valid = np.fliplr(valid).copy()
            quality = np.fliplr(quality).copy()
        xyz = cv2.reprojectImageTo3D(disparity, self.q) @ self.left_rotation
        valid &= np.isfinite(xyz).all(2) & (xyz[..., 2] > 0)
        if valid.sum() < 128:
            return GeometryFrame.empty()
        median = float(np.median(xyz[..., 2][valid]))
        relative = xyz / median
        valid &= (np.abs(relative) <= 8).all(2) & (relative[..., 2] >= 1 / 8)
        indices = np.flatnonzero(valid)
        if len(indices) < 128:
            return GeometryFrame.empty()
        selected = indices[np.linspace(0, len(indices) - 1, min(1024, len(indices))).astype(np.int64)]
        result = GeometryFrame.empty()
        count = len(selected)
        result.points[:count, :3] = relative.reshape(-1, 3)[selected]
        result.points[:count, 3:6] = left_bgr[..., ::-1].reshape(-1, 3)[selected] / 255.
        result.points[:count, 6] = quality.ravel()[selected]
        result.valid[:count] = True
        if not include_target:
            return result
        normalized = (xyz[valid, :2] / xyz[valid, 2:3]).reshape(-1, 1, 2)
        pixels = cv2.fisheye.distortPoints(normalized, self.camera, np.zeros(4)).reshape(-1, 2)
        pixels = np.rint(pixels).astype(np.int32)
        inside = (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        pixels = pixels[inside]
        confidence = quality[valid][inside]
        target = np.log(median / xyz[..., 2][valid][inside]).clip(-3, 3)
        numerator = np.zeros((height, width), np.float32)
        denominator = np.zeros_like(numerator)
        np.add.at(numerator, (pixels[:, 1], pixels[:, 0]), target * confidence)
        np.add.at(denominator, (pixels[:, 1], pixels[:, 0]), confidence)
        result.target[0], result.weight[0] = auxiliary_target_grid(
            numerator, denominator, target_canvas_hw)
        return result


class FastStereoGeometry:
    """Load the pinned official teacher once; online requests supply paired frames."""

    def __init__(self, *, source_root, weights, source_manifest, fit_record, device='cuda'):
        self.device = torch.device(device)
        source_root = Path(source_root).resolve()
        manifest = json.loads(Path(source_manifest).read_text())
        if manifest['git_commit'] != '476f4249561f7c79ca707326954f9255643412a6':
            raise ValueError('Unexpected stereo source revision')
        for name, expected in manifest['files'].items():
            path = (source_root / name).resolve()
            if not path.is_relative_to(source_root) or artifact_digest(path) != expected:
                raise ValueError(f'Stereo source integrity failed: {name}')
        weights = Path(weights)
        if artifact_digest(weights) != TEACHER_WEIGHT_SHA256:
            raise ValueError('Unexpected official stereo weights')
        existing = sys.modules.get('core')
        if existing is not None and not Path(existing.__file__).resolve().is_relative_to(source_root):
            raise RuntimeError('Stereo vendor module namespace is already occupied')
        sys.path.insert(0, str(source_root))
        from core import foundation_stereo
        from core.utils.utils import InputPadder
        self.padder_class = InputPadder
        self.model = torch.load(weights, map_location='cpu', weights_only=False).to(self.device).eval()
        restore_teacher_runtime_args(self.model)
        self.rectifier = StereoRectifier(fit_record)
        self.target_canvas_hw = tuple(fit_record.get('image_geometry', {}).get('canvas_hw', (416, 480)))

    def with_fit(self, fit_record):
        """Share one read-only teacher across sequential offline recording rigs."""
        result = object.__new__(type(self))
        result.device, result.model = self.device, self.model
        result.padder_class = self.padder_class
        result.rectifier = StereoRectifier(fit_record)
        result.target_canvas_hw = tuple(fit_record.get('image_geometry', {}).get('canvas_hw', (416, 480)))
        return result

    @torch.inference_mode()
    def _disparity(self, left, right):
        pair = [torch.from_numpy(np.ascontiguousarray(image[..., ::-1])).to(self.device).float().permute(2, 0, 1)[None]
                for image in (left, right)]
        padder = self.padder_class(pair[0].shape, divis_by=32, force_square=False)
        first, second = padder.pad(*pair)
        with torch.amp.autocast(self.device.type, enabled=self.device.type == 'cuda', dtype=torch.float16):
            result = self.model(first, second, iters=4, test_mode=True, optimize_build_volume='pytorch1')
        return padder.unpad(result.float()).cpu().numpy().reshape(self.rectifier.size[::-1])

    def __call__(self, left_bgr, right_bgr, *, include_target=False):
        if right_bgr is None:
            return GeometryFrame.empty()
        if left_bgr.shape != right_bgr.shape:
            raise ValueError('Stereo frames must have the same sensor size and capture identity')
        left, right = self.rectifier.rectify(left_bgr, right_bgr)
        first, second = (np.fliplr(left).copy(), np.fliplr(right).copy()) if self.rectifier.flip else (left, right)
        forward = self._disparity(first, second)
        reverse = np.fliplr(self._disparity(np.fliplr(second).copy(), np.fliplr(first).copy())).copy()
        return self.rectifier.artifacts(left, right, forward, reverse, include_target=include_target,
            target_canvas_hw=self.target_canvas_hw)
