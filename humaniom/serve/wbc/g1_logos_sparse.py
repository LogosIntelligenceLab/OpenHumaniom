"""Numerical G1 tracking with the pinned LogosDeploy v1.3 Sparse Relocate release."""

import ctypes as ct
from pathlib import Path
import weakref

import numpy as np

from humaniom.contracts.unitree_g1_pose import REFERENCE_STEPS
from humaniom.contracts.unitree_g1_joints import REAL_JOINT_NAMES
from humaniom.data.action.unitree_g1_pose import validate_poses

from .g1_logos_native import FLOATS, array
from .g1_wbc_common import REVISION, verify_source


BUILD = Path(__file__).resolve().parents[3] / 'work_dirs/logos_native_v1_3'


def library(repo):
    verify_source(repo)
    path = BUILD / 'libhumaniom_logos_sparse.so'
    if not path.is_file():
        raise FileNotFoundError(f'Build the LogosDeploy v1.3 numeric adapter: {path}')
    lib = ct.CDLL(str(path))
    signatures = {
        'error': (ct.c_char_p, []), 'revision': (ct.c_char_p, []),
        'create': (ct.c_void_p, [ct.c_char_p]), 'destroy': (None, [ct.c_void_p]),
        'reset': (None, [ct.c_void_p]), 'parameters': (None, [ct.c_void_p, FLOATS]),
        'step': (ct.c_int, [ct.c_void_p, FLOATS, FLOATS, FLOATS]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, 'logos_sparse_' + name)
        function.restype, function.argtypes = result, arguments
    if lib.logos_sparse_revision().decode() != REVISION:
        raise ValueError('Sparse adapter was built from another LogosDeploy revision')
    return lib


class LogosSparseWbc:
    """Use the eight upstream reference offsets and its additional t-20 ms anchor."""

    release = 'logos_v1_3'
    runtime_revision = REVISION
    reference_steps = (*REFERENCE_STEPS, -1)
    names = tuple(REAL_JOINT_NAMES)
    to_real = list(range(29))

    def __init__(self, repo, assets, variant, provider='cpu'):
        if variant != self.release:
            raise ValueError('Sparse policy variant differs from the selected release')
        if provider != 'cpu':
            raise ValueError('The native Sparse adapter uses CPU ONNX Runtime')
        self.lib = library(repo)
        self.handle = self.lib.logos_sparse_create(str(Path(assets) / 'policy.yaml').encode())
        if not self.handle:
            raise RuntimeError(self.lib.logos_sparse_error().decode())
        self.close = weakref.finalize(self, self.lib.logos_sparse_destroy, self.handle)
        parameters = np.empty((3, 29), dtype=np.float32)
        self.lib.logos_sparse_parameters(self.handle, parameters)
        if not np.isfinite(parameters).all():
            raise ValueError('Sparse policy returned nonfinite standing targets or gains')
        self.default, self.kps, self.kds = parameters
        self.reset()

    def reset(self):
        self.last_timestamp_s = None
        self.lib.logos_sparse_reset(self.handle)

    def step(self, reference, *, joint_pos, joint_vel, root_quat_w, root_ang_vel_b, timestamp_s):
        target = array(validate_poses(reference), (len(self.reference_steps), 36))
        orientation = array(root_quat_w, (4,))
        if abs(np.linalg.norm(orientation) - 1.) > 1e-3:
            raise ValueError('Measured root quaternion must be normalized')
        if not np.isfinite(timestamp_s) or (self.last_timestamp_s is not None and
                abs(timestamp_s - self.last_timestamp_s - .02) > 1e-5):
            raise ValueError('Sparse measured histories require consecutive 50 Hz ticks')
        feedback = np.concatenate((array(joint_pos, (29,)), array(joint_vel, (29,)),
                                   orientation, array(root_ang_vel_b, (3,))))
        output = np.empty(29, dtype=np.float32)
        if self.lib.logos_sparse_step(self.handle, target, feedback, output) < 0:
            raise RuntimeError(self.lib.logos_sparse_error().decode())
        if not np.isfinite(output).all():
            raise ValueError('Sparse policy returned nonfinite joint targets')
        self.last_timestamp_s = float(timestamp_s)
        return {'joint_target': output, 'kp': self.kps, 'kd': self.kds}
