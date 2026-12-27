"""ACone TCP14 kinematics using the checkpoint's 58 normalization slots."""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from humaniom.contracts.humaniom_robot_state import ARMS, INDICES as INDICES, pack
from humaniom.serve.acone_actions import bound_acone_grippers
from humaniom.serve.loaders.sharpa_compact import tcp_delta


def encode(prefix, state):
    if (not np.array_equal(bound_acone_grippers(prefix), prefix)
            or not np.array_equal(prefix[:, [7, 15]], prefix[:, [22, 29]])):
        raise ValueError('Inconsistent committed ACone grippers')
    values = pack(prefix)
    anchor = pack(state)[0]
    for slot, _, _ in ARMS:
        arm = slice(slot, slot+6)
        values[:, arm] = tcp_delta(values[:, arm], anchor[arm])
    return values


class AConeKinematics:
    """Solve each suffix continuously from the final committed joint position."""

    def __init__(self, urdf):
        import mujoco as mj
        self.mj = mj
        tree = ET.parse(urdf)
        for link in tree.findall('link'):
            for element in list(link):
                if element.tag in ('visual', 'collision'):
                    link.remove(element)
        self.model = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding='unicode'))
        if self.model.nq != 6 or self.model.nv != 6:
            raise ValueError('Expected the six-axis ACone X5 URDF')
        self.data = mj.MjData(self.model)
        self.link = self.model.body('link6').id
        self.jac = np.empty((6, 6))
        self.damping = np.eye(6) * 1.e-5
        # Logos ACone publishes link6 relative to its zero-joint origin.
        self.origin = self.forward(np.zeros(6))[0]
        if not np.allclose(self.origin, [.0952, .0010004114, .1564999927], atol=1.e-6):
            raise ValueError('X5 zero pose differs from ACone TCP calibration')

    def forward(self, joints):
        self.data.qpos[:] = joints
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_comPos(self.model, self.data)
        return self.data.xpos[self.link].copy(), self.data.xquat[self.link].copy()

    def encode_prefix(self, prefix, state):
        # NativeDirect can smooth small joint reversals before committing a row.
        # Recompute the corresponding TCP on a copy. Echo the original rows.
        measured = prefix.copy()
        for _, tcp, joint in ARMS:
            for row in measured:
                position, quat = self.forward(row[joint:joint+6])
                row[tcp:tcp+3] = position - self.origin
                row[tcp+3:tcp+7] = quat
        return encode(measured, state)

    def solve(self, q, position, quat):
        mj = self.mj
        error = np.empty(6)
        target = position + self.origin
        for _ in range(14):
            pos, current = self.forward(q)
            error[:3] = target - pos
            mj.mju_subQuat(error[3:], quat, current)
            # mju_subQuat gives a local difference, mj_jacBody uses world axes.
            error[3:] = self.data.xmat[self.link].reshape(3, 3) @ error[3:]
            if np.linalg.norm(error[:3]) < .00002 and np.linalg.norm(error[3:]) < .0001:
                break
            mj.mj_jacBody(self.model, self.data, self.jac[:3], self.jac[3:], self.link)
            step = np.linalg.solve(self.jac.T @ self.jac + self.damping, self.jac.T @ error)
            q = q + step / max(1., np.max(np.abs(step)) / .10)
        else:
            raise ValueError(f'ACone inverse kinematics failed, residual={error}')
        if not np.isfinite(q).all() or np.any(q < self.model.jnt_range[:, 0]) or np.any(q > self.model.jnt_range[:, 1]):
            raise ValueError('ACone inverse kinematics outside URDF limits')
        return q

    def decode(self, physical, state, prefix):
        start = 0 if prefix is None else len(prefix)
        rows = np.empty((len(physical), 30), dtype=np.float32)
        if start:
            rows[:start] = prefix
        anchor = pack(state)[0]
        suffix = rows[start:]
        for side, (slot, tcp, joint) in enumerate(ARMS):
            arm = slice(slot, slot+6)
            poses = tcp_delta(physical[start:, arm], anchor[arm], inverse=True)
            quats = Rotation.from_rotvec(poses[:, 3:]).as_quat()[:, [3, 0, 1, 2]]
            suffix[:, tcp:tcp+3] = poses[:, :3]
            suffix[:, tcp+3:tcp+7] = quats
            suffix[:, tcp+7] = suffix[:, joint+6] = physical[start:, 56+side]
            previous = prefix[-1] if start else state
            q = previous[joint:joint+6].astype(np.float64)
            for index, (pose, quat) in enumerate(zip(poses, quats)):
                q = self.solve(q, pose[:3], quat)
                suffix[index, joint:joint+6] = q
        return bound_acone_grippers(rows)
