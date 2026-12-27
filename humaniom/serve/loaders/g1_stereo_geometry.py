"""Checkpoint-owned same-frame stereo inputs for optional G1 point policies.

Policy RGB and state are never replaced, rectified or normalized here. The
existing stereo component owns all geometry math. Missing/invalid pairing
produces explicit false validity, preserving an otherwise valid RGB example.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import numpy as np

from humaniom.contracts.artifacts import artifact_digest


SCHEMA = "humaniom.stereo_geometry_runtime.v1"
COORDINATES = "estimated_left_camera_relative_v1"


def _artifact(root: Path, record: dict, name: str) -> Path:
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Stereo {name} must be checkpoint-local")
    if artifact_digest(path) != record["sha256"]:
        raise ValueError(f"Stereo {name} SHA differs from its serving contract")
    return path


def _frame_id(value) -> bool:
    return (type(value) is int and value >= 0) or (type(value) is str and bool(value))


class G1StereoGeometry:
    """Convert paired raw RGB to float32 [1024,7] and bool [1024].

    Input observations retain their original head-left RGB and state. A present
    right eye requires explicit equal integer/string capture IDs and the exact
    saved sensor grid. No nearest-frame or previous-request geometry is reused.
    Only the bounded per-fit teacher objects are cached. Calls are serialized
    because the native teacher/vendor module namespace is process-local.
    """

    def __init__(self, root: Path, *, device: str, estimator_factory=None):
        self.root = Path(root).resolve()
        values = json.loads((self.root / "stereo_geometry_runtime.json").read_text())
        if (values.get("schema") != SCHEMA or values.get("coordinate_contract") != COORDINATES
                or values.get("metric_scale_known") is not False
                or values.get("points") != 1024 or values.get("point_fields") != 7
                or values.get("policy_rgb") != "head_left"):
            raise ValueError("Unsupported checkpoint stereo runtime contract")
        self.sensor_hw = tuple(values["sensor_hw"])
        if (len(self.sensor_hw) != 2 or any(type(size) is not int or size <= 0 for size in self.sensor_hw)):
            raise ValueError("Stereo sensor dimensions must be positive integers")
        artifacts = values["artifacts"]
        self.fits_path = _artifact(self.root, artifacts["fits"], "fits")
        self.weights = _artifact(self.root, artifacts["weights"], "weights")
        self.source_manifest = _artifact(self.root, artifacts["source_manifest"], "source manifest")
        self.source_root = (self.root / values["source_root"]).resolve()
        if not self.source_root.is_relative_to(self.root) or not self.source_root.is_dir():
            raise ValueError("Stereo source must be checkpoint-local")
        fits = json.loads(self.fits_path.read_text())
        if (fits.get("complete") is not True or fits.get("metric_scale_known") is not False
                or fits.get("calibration_available") is not False):
            raise ValueError("Stereo fits must be complete relative train-only estimates")
        self.fits = fits["datasets"]
        self.allowed = tuple(values["fit_keys"])
        if (not self.allowed or len(self.allowed) > 3 or len(set(self.allowed)) != len(self.allowed)
                or any(key not in self.fits for key in self.allowed)):
            raise ValueError("Stereo fit keys must be a bounded explicit subset")
        self.prompt_fits = values.get("prompt_fit_keys", {})
        if not isinstance(self.prompt_fits, dict) or any(
                not isinstance(prompt, str) or key not in self.allowed
                for prompt, key in self.prompt_fits.items()):
            raise ValueError("Prompt fit bindings must reference the serving subset")
        self.default_fit = values["default_fit_key"]
        if self.default_fit not in self.allowed:
            raise ValueError("Default stereo fit is outside the serving contract")
        self.device, self.factory = device, estimator_factory
        self.estimators = {}
        self.lock = threading.Lock()
        self.last_metadata = None
        self.warmup_seconds = None

    def _estimator(self, key):
        if key not in self.estimators:
            factory = self.factory
            if factory is None:
                from humaniom.models.components.stereo_geometry import FastStereoGeometry
                factory = FastStereoGeometry
            self.estimators[key] = factory(source_root=self.source_root, weights=self.weights,
                source_manifest=self.source_manifest, fit_record=self.fits[key], device=self.device)
        return self.estimators[key]

    def arrays(self, observation: dict) -> tuple[np.ndarray, np.ndarray]:
        """Estimate only this pair; return zero/false arrays for absent geometry."""
        started = time.perf_counter()
        points, valid = np.zeros((1024, 7), np.float32), np.zeros(1024, bool)
        packet = observation.get('head_stereo_jpeg')
        if packet is not None:
            from humaniom.serve.g1_images import source_jpeg_pair
            left, right = source_jpeg_pair(packet, frame_ids=observation.get('geometry_frame_ids'),
                                          sensor_hw=self.sensor_hw)
        else:
            left = np.asarray(observation.get("head_sensor", observation["head"]))
            right = observation.get("head_right")
        if left.shape != (*self.sensor_hw, 3) or left.dtype != np.uint8:
            raise ValueError("Point policy requires raw head-left RGB on the saved sensor grid")
        fit = observation.get("geometry_fit_key",
            self.prompt_fits.get(observation.get("prompt"), self.default_fit))
        if fit not in self.allowed:
            raise ValueError("Requested stereo fit is outside the checkpoint contract")
        reason = "missing_right_eye"
        if right is not None:
            right = np.asarray(right)
            identities = observation.get("geometry_frame_ids")
            paired = (isinstance(identities, dict) and set(identities) == {"left", "right"}
                      and _frame_id(identities["left"]) and _frame_id(identities["right"])
                      and type(identities["left"]) is type(identities["right"])
                      and identities["left"] == identities["right"])
            if right.shape != left.shape or right.dtype != np.uint8:
                reason = "invalid_right_eye_grid_or_dtype"
            elif not paired:
                reason = "missing_or_mismatched_pair_identity"
            else:
                with self.lock:
                    # Collection caches use BGR. Convert raw RGB exactly once,
                    # retaining the original arrays for the left-eye policy.
                    result = self._estimator(fit)(np.ascontiguousarray(left[..., ::-1]),
                        np.ascontiguousarray(right[..., ::-1]), include_target=False)
                points = np.array(result.points, dtype=np.float32, copy=True)
                valid = np.array(result.valid, dtype=bool, copy=True)
                if points.shape != (1024, 7) or valid.shape != (1024,):
                    raise ValueError("Stereo teacher returned a different point contract")
                if not np.isfinite(points[valid]).all():
                    raise ValueError("Valid stereo points contain non-finite values")
                points[~valid] = 0
                reason = "estimated_same_frame" if valid.any() else "no_valid_geometry"
        self.last_metadata = {"fit_key": fit, "reason": reason, "valid_points": int(valid.sum()),
                              "geometry_ms_including_cold_teacher_load": (time.perf_counter() - started) * 1000,
                              "metric_scale_known": False}
        return points, valid

    def warmup(self):
        """Load/warm all allowed teachers before READY, with no real observation."""
        started = time.perf_counter()
        blank = np.zeros((*self.sensor_hw, 3), np.uint8)
        for key in self.allowed:
            self.arrays({"head": blank, "head_right": blank,
                         "geometry_frame_ids": {"left": "setup-only", "right": "setup-only"},
                         "geometry_fit_key": key})
        self.warmup_seconds = time.perf_counter() - started
        self.reset()

    def input_metadata(self):
        """Declare auxiliary input capability without changing policy RGB views."""
        return {"schema": SCHEMA, "mode": "points", "policy_rgb": "head_left",
                "cameras": ["head", "head_right"], "sensor_hw": list(self.sensor_hw),
                "metric_scale_known": False, "missing_geometry": "masked",
                "teacher_warmed_up": len(self.estimators) == len(self.allowed),
                "sensor_pair_encoding": "source_jpeg_rgb_sha256_v1",
                "geometry_setup_seconds": self.warmup_seconds}

    def tensors(self, observation: dict, *, device):
        """Return explicit point/validity kwargs, including masked absence."""
        import torch
        points, valid = self.arrays(observation)
        return {"geometry_points": torch.from_numpy(points)[None].to(device),
                "geometry_valid": torch.from_numpy(valid)[None].to(device)}

    def reset(self):
        """Clear request diagnostics; no frame geometry is retained."""
        self.last_metadata = None


def load_stereo_geometry(root: Path, *, mode: str, device: str):
    """Off/A never read geometry assets or initialize a stereo teacher."""
    if mode in ("off", "auxiliary"):
        return None
    if mode != "points":
        raise ValueError("Unsupported Unified geometry mode")
    return G1StereoGeometry(root, device=device)
