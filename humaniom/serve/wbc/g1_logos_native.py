"""Typed, SDK-free Python boundary to the pinned LogosDeploy C++ runtime."""

import ctypes as ct
from pathlib import Path
import weakref

import numpy as np

from .g1_wbc_common import REVISION, verify_source


BUILD = Path(__file__).resolve().parents[3] / 'work_dirs/logos_native_v1_3'
FLOATS = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')


def library(repo):
    verify_source(repo)
    path = BUILD / 'libhumaniom_logos.so'
    if not path.is_file():
        raise FileNotFoundError(f'Build the native Logos adapter before launch: {path}')
    lib = ct.CDLL(str(path))
    signatures = {
        'logos_error': (ct.c_char_p, []), 'logos_revision': (ct.c_char_p, []),
        'logos_velocity_create': (ct.c_void_p, [ct.c_char_p, ct.c_char_p]),
        'logos_velocity_destroy': (None, [ct.c_void_p]),
        'logos_velocity_enter': (None, [ct.c_void_p, FLOATS]),
        'logos_velocity_step': (ct.c_int, [ct.c_void_p, FLOATS, FLOATS, FLOATS]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    if lib.logos_revision().decode() != REVISION:
        raise ValueError('Native adapter was built for a different LogosDeploy revision')
    return lib


def checked(lib, status):
    if status < 0:
        raise RuntimeError(lib.logos_error().decode())
    return status


def array(value, shape):
    result = np.ascontiguousarray(value, dtype=np.float32)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'Expected finite native array with shape {shape}')
    return result


class NativeVelocity:
    """Upstream VelocityPolicy, including its observation, gains and entry reset."""

    def __init__(self, repo, assets):
        import yaml
        assets = Path(assets)
        self.config = yaml.safe_load((assets / 'policy.yaml').read_text())
        self.lib = library(repo)
        self.handle = self.lib.logos_velocity_create(str(assets / 'policy.yaml').encode(),
                                                      str(assets / 'policy.onnx').encode())
        if not self.handle:
            checked(self.lib, -1)
        self.close = weakref.finalize(self, self.lib.logos_velocity_destroy, self.handle)

    @staticmethod
    def feedback(values):
        return np.concatenate([array(values[key], shape) for key, shape in
            (('joint_pos', (29,)), ('joint_vel', (29,)), ('root_quat_w', (4,)), ('root_ang_vel_b', (3,)))])

    def enter(self, feedback):
        # Upstream restarts the gait clock and retains its own previous action.
        self.lib.logos_velocity_enter(self.handle, self.feedback(feedback))

    def step(self, feedback, axes):
        output = np.empty(185, np.float32)
        checked(self.lib, self.lib.logos_velocity_step(self.handle, self.feedback(feedback),
            array(axes, (2, 2)), output))
        return {'joint_target': output[:29].copy(), 'kp': output[29:58].copy(),
                'kd': output[58:87].copy(), 'observation': output[87:].copy()}
