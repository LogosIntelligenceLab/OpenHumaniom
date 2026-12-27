# Copyright 2025 Humaniom Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import random
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from lerobot.datasets.transforms import RandomSubsetApply
from PIL import Image
from torchvision.transforms import v2
from torchvision.transforms import functional as TF
from torchvision.transforms.v2 import Transform
from torchvision.transforms.v2._utils import query_size



class RandomScaleCrop:
    """Randomly crop the image according to the scale parameter, keeping the original aspect ratio.
    Args:
        scale: The range of size (as a fraction of the original size) to sample from.
    """

    def __init__(self, scale: tuple[float, float]):
        self.scale = scale

    def __call__(self, img: Any) -> Any:
        if isinstance(img, Image.Image):
            w, h = img.size
        elif torch.is_tensor(img):
            h, w = int(img.shape[-2]), int(img.shape[-1])
        else:
            h, w = query_size(img)

        area = h * w
        target_area = random.uniform(self.scale[0], self.scale[1]) * area

        aspect_ratio = w / h
        crop_h = int(round(math.sqrt(target_area / aspect_ratio)))
        crop_w = int(round(target_area / crop_h))

        crop_w = min(crop_w, w)
        crop_h = min(crop_h, h)

        i = random.randint(0, h - crop_h)
        j = random.randint(0, w - crop_w)
        return v2.functional.crop(img, i, j, crop_h, crop_w)


class _PrimaryGeometry(Transform):
    """Apply both SIMPLE geometry transforms in randomized order."""

    def __init__(self) -> None:
        super().__init__()
        self.tf = RandomSubsetApply(
            transforms=[RandomScaleCrop(scale=(0.95, 1.0)), v2.RandomRotation(degrees=(-3, 3))],
            p=[1.0, 1.0],
            n_subset=2,
            random_order=True,
        )

    def forward(self, *inputs: Any) -> Any:
        out = self.tf(*inputs)
        # LeRobot images are float in [0,1]. Some torchvision transforms may output values outside
        # this range; clamp to avoid downstream uint8 conversion wrap-around (e.g., for PIL).
        if torch.is_tensor(out) and out.is_floating_point():
            out = out.clamp(0.0, 1.0)
        return out


@dataclass(frozen=True)
class LowLightBranch:
    brightness: tuple[float, float]
    contrast: tuple[float, float]
    saturation: tuple[float, float]
    gamma: tuple[float, float]
    noise_sigma: tuple[float, float]
    blur_radius: tuple[float, float]
    blur_prob: float


_LOWLIGHT_BRANCHES: dict[str, LowLightBranch] = {
    "normal_light": LowLightBranch(
        brightness=(0.80, 1.20),
        contrast=(0.80, 1.20),
        saturation=(0.50, 1.50),
        gamma=(0.90, 1.10),
        noise_sigma=(0.0, 0.006),
        blur_radius=(0.0, 0.20),
        blur_prob=0.10,
    ),
    "night_mid": LowLightBranch(
        brightness=(0.60, 0.85),
        contrast=(0.78, 1.00),
        saturation=(0.75, 1.00),
        gamma=(1.20, 1.45),
        noise_sigma=(0.006, 0.016),
        blur_radius=(0.0, 0.40),
        blur_prob=0.25,
    ),
    "night_dark": LowLightBranch(
        brightness=(0.50, 0.68),
        contrast=(0.70, 0.88),
        saturation=(0.65, 0.85),
        gamma=(1.45, 1.65),
        noise_sigma=(0.012, 0.024),
        blur_radius=(0.25, 0.55),
        blur_prob=0.35,
    ),
    "gain_mid": LowLightBranch(
        brightness=(1.15, 1.35),
        contrast=(0.85, 1.00),
        saturation=(0.75, 0.95),
        gamma=(0.75, 0.90),
        noise_sigma=(0.012, 0.024),
        blur_radius=(0.20, 0.45),
        blur_prob=0.35,
    ),
    "gain_strong": LowLightBranch(
        brightness=(1.35, 1.75),
        contrast=(0.68, 0.88),
        saturation=(0.58, 0.78),
        gamma=(0.50, 0.72),
        noise_sigma=(0.024, 0.040),
        blur_radius=(0.45, 0.75),
        blur_prob=0.45,
    ),
    "gain_ultra": LowLightBranch(
        brightness=(1.75, 2.05),
        contrast=(0.58, 0.72),
        saturation=(0.50, 0.65),
        gamma=(0.42, 0.55),
        noise_sigma=(0.036, 0.050),
        blur_radius=(0.65, 0.90),
        blur_prob=0.55,
    ),
}

_LOWLIGHT_BRANCH_PROBS: dict[str, float] = {
    # Keep aggressive branches rare: per-camera probabilities compound across multiview samples.
    "normal_light": 0.72,
    "night_mid": 0.14,
    "night_dark": 0.05,
    "gain_mid": 0.06,
    "gain_strong": 0.02,
    "gain_ultra": 0.01,
}


class LowLightImageTransform(Transform):
    """Camera exposure/noise augmentation for day-night robustness."""

    def __init__(
        self,
        branches: dict[str, LowLightBranch] | None = None,
        branch_probs: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.branches = branches or _LOWLIGHT_BRANCHES
        probs = branch_probs or _LOWLIGHT_BRANCH_PROBS
        self.branch_names = [name for name in probs if name in self.branches and probs[name] > 0.0]
        self.branch_weights = [float(probs[name]) for name in self.branch_names]
        if not self.branch_names:
            raise ValueError("LowLightImageTransform requires at least one positive-probability branch.")

    @staticmethod
    def _sample_range(bounds: tuple[float, float]) -> float:
        lo, hi = float(bounds[0]), float(bounds[1])
        return random.uniform(lo, hi)

    def _sample_params(self) -> dict[str, float | str]:
        branch_name = random.choices(self.branch_names, weights=self.branch_weights, k=1)[0]
        branch = self.branches[branch_name]
        blur_radius = 0.0
        if random.random() < float(branch.blur_prob):
            blur_radius = self._sample_range(branch.blur_radius)
        return {
            "branch": branch_name,
            "brightness": self._sample_range(branch.brightness),
            "contrast": self._sample_range(branch.contrast),
            "saturation": self._sample_range(branch.saturation),
            "gamma": self._sample_range(branch.gamma),
            "noise_sigma": self._sample_range(branch.noise_sigma),
            "blur_radius": blur_radius,
        }

    @staticmethod
    def _to_tensor(img: Any) -> tuple[torch.Tensor, str, torch.dtype | None, bool]:
        if isinstance(img, Image.Image):
            return TF.pil_to_tensor(img).float().div(255.0), "pil", None, False
        if not torch.is_tensor(img):
            raise TypeError(f"LowLightImageTransform expects PIL image or tensor, got {type(img)}")
        tensor = img
        was_hwc = bool(tensor.ndim >= 3 and tensor.shape[-1] in (1, 3, 4) and tensor.shape[-3] not in (1, 3, 4))
        if was_hwc:
            tensor = tensor.movedim(-1, -3)
        dtype = tensor.dtype
        tensor = tensor.float()
        if not torch.is_floating_point(img):
            tensor = tensor.div(float(torch.iinfo(dtype).max))
        return tensor.clamp(0.0, 1.0), "tensor", dtype, was_hwc

    @staticmethod
    def _from_tensor(tensor: torch.Tensor, kind: str, dtype: torch.dtype | None, was_hwc: bool) -> Any:
        tensor = tensor.clamp(0.0, 1.0)
        if kind == "pil":
            return TF.to_pil_image(tensor)
        if dtype is not None and not torch.is_floating_point(torch.empty((), dtype=dtype)):
            tensor = tensor.mul(float(torch.iinfo(dtype).max)).round().to(dtype)
        else:
            tensor = tensor.to(dtype=dtype or torch.float32)
        if was_hwc:
            tensor = tensor.movedim(-3, -1)
        return tensor

    @staticmethod
    def _adjust_contrast(tensor: torch.Tensor, factor: float) -> torch.Tensor:
        mean = tensor.mean(dim=(-3, -2, -1), keepdim=True)
        return (tensor - mean).mul(float(factor)).add(mean)

    @staticmethod
    def _adjust_saturation(tensor: torch.Tensor, factor: float) -> torch.Tensor:
        if tensor.shape[-3] < 3:
            return tensor
        rgb = tensor[..., :3, :, :]
        gray = (
            rgb[..., 0:1, :, :] * 0.299
            + rgb[..., 1:2, :, :] * 0.587
            + rgb[..., 2:3, :, :] * 0.114
        )
        adjusted = (rgb - gray).mul(float(factor)).add(gray)
        if tensor.shape[-3] == 3:
            return adjusted
        return torch.cat([adjusted, tensor[..., 3:, :, :]], dim=-3)

    @staticmethod
    def _apply_blur(tensor: torch.Tensor, radius: float) -> torch.Tensor:
        if radius <= 0.0:
            return tensor
        kernel = max(3, int(math.ceil(float(radius) * 4.0)) * 2 + 1)
        return v2.functional.gaussian_blur(tensor, kernel_size=[kernel, kernel], sigma=[float(radius), float(radius)])

    @staticmethod
    def _content_seed(tensor: torch.Tensor) -> int:
        flat = tensor.detach().float().reshape(-1)
        if flat.numel() == 0:
            return 0
        sample_count = min(int(flat.numel()), 1024)
        step = max(1, int(flat.numel()) // sample_count)
        sampled = flat[::step][:sample_count]
        mean = int(float(sampled.mean().item()) * 1_000_000)
        std = int(float(sampled.std(unbiased=False).item()) * 1_000_000)
        first = int(float(flat[0].item()) * 1_000_000)
        last = int(float(flat[-1].item()) * 1_000_000)
        seed = 0x9E3779B97F4A7C15
        for value in (*tensor.shape, mean, std, first, last):
            seed ^= int(value) + 0x9E3779B97F4A7C15 + ((seed << 6) & 0xFFFFFFFFFFFFFFFF) + (seed >> 2)
            seed &= 0xFFFFFFFFFFFFFFFF
        return int(seed % (2**63 - 1))

    @classmethod
    def _make_noise(cls, tensor: torch.Tensor, sigma: float) -> torch.Tensor:
        generator = torch.Generator(device=tensor.device)
        generator.manual_seed(cls._content_seed(tensor))
        return torch.randn(
            tensor.shape,
            generator=generator,
            device=tensor.device,
            dtype=tensor.dtype,
        ) * float(sigma)

    def forward(self, img: Any) -> Any:
        params = self._sample_params()
        tensor, kind, dtype, was_hwc = self._to_tensor(img)
        tensor = tensor.mul(float(params["brightness"]))
        tensor = self._adjust_contrast(tensor, float(params["contrast"]))
        tensor = self._adjust_saturation(tensor, float(params["saturation"]))
        tensor = self._apply_blur(tensor.clamp(0.0, 1.0), float(params["blur_radius"]))
        tensor = tensor.clamp(0.0, 1.0).pow(float(params["gamma"]))
        noise_sigma = float(params["noise_sigma"])
        if noise_sigma > 0.0:
            tensor = tensor.add(self._make_noise(tensor, noise_sigma))
        return self._from_tensor(tensor, kind, dtype, was_hwc)


def camera_defaults(key: str) -> tuple[int | None, str]:
    """Return the fallback view ID and augmentation role for an unmapped camera."""
    name = key.lower()
    if "stereo_left" in name:
        return 2, "primary"
    if "stereo_right" in name:
        return 3, "primary"
    for index, side in enumerate(("left", "right")):
        if any(marker in name for marker in (
            f"{side}_wrist", f"wrist_{side}", f"{side}_hand", f"hand_{side}", f"{side}_gripper",
        )):
            return index, "wrist"
    if any(marker in name for marker in ("wrist_image", ".wrist", "eye_in_hand", "hand_camera")):
        return 1, "wrist"
    if name in {"observation.images.image", "observation.images.front", "observation.images.cam_high_rgb"} or "agentview" in name:
        return 2, "primary"
    return None, "wrist" if "wrist" in name or "hand" in name else "primary"


@dataclass(frozen=True)
class CameraAwareImageTransforms:
    primary: Transform
    wrist: Transform
    roles: dict[str, str] = field(default_factory=dict)

    def __call__(self, img: Any, *, key: str) -> Any:
        role = self.roles.get(key) or camera_defaults(key)[1]
        transform = self.wrist if role == "wrist" else self.primary
        return transform(img)


def source_transforms(transforms, metadata):
    """Bind augmentation overrides without mutating shared worker transforms."""
    roles = (metadata or {}).get("camera_augmentation_roles", {})
    if not isinstance(roles, dict) or any(role not in ("primary", "wrist") for role in roles.values()):
        raise ValueError("camera_augmentation_roles must map camera keys to primary or wrist")
    if roles and isinstance(transforms, CameraAwareImageTransforms):
        return replace(transforms, roles=dict(roles))
    return transforms


def build_vla_image_transforms(mode: str | None) -> CameraAwareImageTransforms | None:
    """Use geometry on primary views only and low-light augmentation on both."""
    from humaniom.data.config.runtime import canonical_video_transform

    if canonical_video_transform(mode) == "none":
        return None
    return CameraAwareImageTransforms(
        primary=v2.Compose([_PrimaryGeometry(), LowLightImageTransform()]),
        wrist=LowLightImageTransform(),
    )
