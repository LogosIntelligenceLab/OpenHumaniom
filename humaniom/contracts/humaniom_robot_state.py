"""Map measured ACone and Sharpa states to the humaniom policy input layouts."""
from dataclasses import dataclass
import json

import numpy as np

INDICES = (*range(6), *range(28, 34), 56, 57)
ARMS = ((0, 0, 16), (28, 8, 23))
TCP_FEEDBACK = np.r_[0:6, 18:40, 6:12, 46:68]


VIEW_IDS = (0, 64, 65)
ACTION_STEPS = 48
ACTION_FPS = 30
VIDEO_FPS = 10
VIDEO_STRIDE = ACTION_FPS // VIDEO_FPS
VIDEO_FRAMES = 1 + ACTION_STEPS // VIDEO_STRIDE


def validate_robot_clock(generator):
    """Require the same time grid for robot data, policy weights and action decoding."""
    expected = {
        "rope_mode": "shared_axes_v1", "rope_action_fps": ACTION_FPS, "video_fps": VIDEO_FPS,
        "future_action_steps": ACTION_STEPS, "future_video_num_frames": VIDEO_FRAMES - 1,
    }
    for key, value in expected.items():
        if generator.get(key) != value:
            raise ValueError(f"Expected robot {key}={value!r}, got {generator.get(key)!r}")


def reasoner_images(frames):
    """Present left wrist, scene, right wrist for a complete three-camera input."""
    return (frames[1], frames[0], frames[2]) if len(frames) == len(VIEW_IDS) else tuple(frames)


def global_instruction(text):
    return json.dumps({"global_task": text}, separators=(",", ":"))


@dataclass(frozen=True)
class RobotInputs:
    cameras: tuple[str, str, str]
    raw_width: int
    slots: tuple[int, ...]
    identity_quaternions: tuple[int, ...] = ()
    structured_prompt: bool = False

    def example_state(self):
        state = np.zeros(self.raw_width, dtype=np.float32)
        for slot in self.identity_quaternions:
            state[slot] = 1.0
        return state

    def policy_prompt(self, instruction):
        return global_instruction(instruction) if self.structured_prompt else instruction

    def processor_instruction(self, prompt):
        return prompt if self.structured_prompt else global_instruction(prompt)


ACONE = RobotInputs(("head", "wrist_l", "wrist_r"), 30, INDICES, identity_quaternions=(3, 11))
SHARPA = RobotInputs(("top", "wrist_l", "wrist_r"), 68, tuple(range(56)), structured_prompt=True)
ROBOT_INPUTS = {"acone_tcp14": ACONE, "sharpa_tcp56": SHARPA}


def raw_state_vector(value, width):
    try:
        state = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Expected numeric state with shape ({width},)") from error
    if state.shape != (width,):
        raise ValueError(f"Expected raw state shape ({width},), got {state.shape}")
    finite = np.isfinite(state)
    if not finite.all():
        raise ValueError(f"Non-finite state at indices {np.flatnonzero(~finite).tolist()}")
    return state


def validate_rgb_images(images, cameras, *, require_arrays=False):
    if not isinstance(images, dict) or set(images) != set(cameras):
        actual = tuple(images) if isinstance(images, dict) else type(images).__name__
        raise ValueError(f"Expected RGB camera keys {cameras}, got {actual}")
    for key in cameras:
        image = images[key]
        if require_arrays and not isinstance(image, np.ndarray):
            raise ValueError(f"{key} must be a uint8 RGB NumPy array, got {type(image).__name__}")
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f"{key} must be a non-empty uint8 RGB image [H,W,3], "
                             f"got {image.dtype} {image.shape}")


def relative_targets(state, targets):
    """Express absolute TCP targets in the observed tool frames."""
    from scipy.spatial.transform import Rotation

    actions = targets.copy()
    for offset, _, _ in ARMS:
        rot = slice(offset + 3, offset + 6)
        xyz = slice(offset, offset + 3)
        inv = Rotation.from_rotvec(state[..., rot]).inv()
        actions[:, xyz] = inv.apply(actions[:, xyz] - state[..., xyz])
        actions[:, rot] = (inv * Rotation.from_rotvec(actions[:, rot])).as_rotvec()
    return actions


def normalization(layout, stats):
    """Select identical state and action statistics for checkpoint export and serving."""
    slots = ROBOT_INPUTS[layout].slots
    if tuple(np.flatnonzero(stats["mask"])) != slots:
        raise ValueError(f"Invalid {layout} normalization slots")
    mean, std = [np.asarray(stats[k], np.float32)[:, slots] for k in ("mean", "std")]
    if (mean.shape != (2, len(slots)) or std.shape != mean.shape or not np.isfinite([mean, std]).all()
            or (std <= 0).any()):
        raise ValueError(f"Invalid {layout} state or action statistics")
    return mean, std


def pack(raw):
    """Map ACone raw30 poses and grippers into the shared 58-slot representation."""
    from scipy.spatial.transform import Rotation

    rows = np.asarray(raw, dtype=np.float32).reshape(-1, ACONE.raw_width)
    packed = np.zeros((len(rows), 58), dtype=np.float32)
    for slot, tcp, _ in ARMS:
        packed[:, slot:slot+3] = rows[:, tcp:tcp+3]
        quat = rows[:, tcp+3:tcp+7]
        norms = np.linalg.norm(quat, axis=1)
        if not np.allclose(norms, 1., atol=.01):
            raise ValueError(f"ACone state[{tcp+3}:{tcp+7}] must be a WXYZ quaternion with unit norm, "
                             f"got norm {norms[np.argmax(abs(norms - 1.))]:.6g}")
        packed[:, slot+3:slot+6] = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_rotvec()
    packed[:, 56:] = rows[:, [7, 15]]
    return packed
