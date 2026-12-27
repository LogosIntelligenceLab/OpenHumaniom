"""Humaniom G1 observation and physical action contracts, without hardware IO."""

from dataclasses import dataclass
import math

import numpy as np

BACKEND = "unified_humaniom_g1"
STATE_LAYOUT = "unitree_g1_household_state44_v1"
VIEWS = ("observation.images.head_left", "observation.images.left_wrist_rgb",
         "observation.images.right_wrist_rgb")


@dataclass(frozen=True)
class Profile:
    """Physical body and hand references on the policy clock."""

    backend: str
    horizon: int
    fps: int
    kind: str
    model_state_dim: int = 34
    hand_dim: int = 0
    views: tuple = ()
    task_contract: None = None  # Reserved null field in the board identity.
    source_views: tuple = ()

    def __post_init__(self):
        if self.kind != "pose36" or self.task_contract is not None:
            raise ValueError("Expected the G1 Humaniom pose36 body profile")

    @property
    def image_keys(self):
        return self.views or (("head", "wrist_l", "wrist_r") if self.hand_dim else ("head",))

    @property
    def dimension(self):
        return self.body_dimension + self.hand_dim

    @property
    def body_dimension(self):
        return 36

    def validate(self, actions):
        value = np.asarray(actions, dtype=np.float32)
        if value.shape != (self.horizon, self.dimension) or not np.isfinite(value).all():
            raise ValueError(f"Expected finite {self.horizon}x{self.dimension} {self.kind} actions")
        return value.copy()


PROFILES = {
    BACKEND: Profile(BACKEND, 48, 30, "pose36", model_state_dim=44, hand_dim=12, source_views=VIEWS),
}


def validate_observation(obs, profile=None, *, borrow_head=False):
    """Require raw finite native34 state, RGB head image and a local clock anchor."""
    state = np.asarray(obs["state"], dtype=np.float32)
    image = np.asarray(obs["head"])
    if state.shape != (34,) or not np.isfinite(state).all():
        raise ValueError("G1 state must be finite raw native34")
    if np.any(state[[7, 15]]):
        raise ValueError("Body-only G1 gripper input slots 7/15 must be zero")
    prepared = obs.get('prepared_image_geometry')
    if prepared is not None:
        from .g1_images import prepared_camera_rgb
        prepared_camera_rgb(image, prepared)
    elif image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("G1 head image must be HWC uint8 RGB")
    if not isinstance(obs["prompt"], str) or not obs["prompt"].strip():
        raise ValueError("G1 prompt must be nonempty")
    if not math.isfinite(float(obs["anchor_s"])):
        raise ValueError("Observation anchor_s must be finite")
    result = {**obs, "state": state.copy(), "head": image if borrow_head else image.copy()}
    if profile is not None and profile.model_state_dim != 34:
        model_state = np.asarray(obs["model_state"], dtype=np.float32)
        mask = np.asarray(obs["model_state_mask"])
        if (model_state.shape != (profile.model_state_dim,) or mask.shape != model_state.shape
                or mask.dtype != np.bool_ or not np.isfinite(model_state[mask]).all()):
            raise ValueError(f"Expected a finite G1 model state and boolean mask of width {profile.model_state_dim}")
        result.update(model_state=np.where(mask, model_state, 0).astype(np.float32),
                      model_state_mask=mask.copy())
        for key in profile.image_keys:
            frame = np.asarray(obs[key])
            if prepared is not None:
                prepared_camera_rgb(frame, prepared)
            elif frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                raise ValueError(f"G1 {key} must be HWC uint8 RGB")
            result[key] = frame.copy()
    return result


def warmup_observation(profile, prompt, *, image_geometry=None):
    """Create throwaway inputs on the exact image grids for the selected profile."""
    observation = {"state": np.zeros(34, np.float32), "head": np.zeros((224, 224, 3), np.uint8),
                   "prompt": prompt, "anchor_s": 0.0}
    if image_geometry is None:
        raise ValueError("G1 warmup requires checkpoint image geometry")
    from humaniom.serve.loaders.g1_policy import geometry_cameras

    cameras = geometry_cameras(profile, image_geometry)
    if profile.model_state_dim != 34:
        observation.update(model_state=np.zeros(profile.model_state_dim, np.float32),
                           model_state_mask=np.ones(profile.model_state_dim, bool))
    observation.update({camera["runtime_key"]: np.zeros((*camera["output_hw"], 3), np.uint8)
                        for camera in cameras})
    return validate_observation(observation, profile)
