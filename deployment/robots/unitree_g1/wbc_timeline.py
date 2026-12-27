"""Continuous physical references with committed preview and explicit settling."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from humaniom.contracts.unitree_g1_pose import REFERENCE_STEPS
from humaniom.data.action.unitree_g1_pose import sample_poses, world_reference


@dataclass(frozen=True)
class OnlineSettings:
    chunk_mode: str = 'replan'
    rtc_prefix_steps: int = 0
    rtc_wait: bool = False
    rtc_execution_steps: int | None = None
    replan_steps: int = 12
    blend_s: float = .2
    settle_s: float = .8
    hold_root_height_m: float = .78
    inference_timeout_s: float = 5.
    camera_max_age_s: float = .2
    state_max_age_s: float = .1
    max_tick_lateness_s: float = .06

    @classmethod
    def from_config(cls, value):
        settings = cls(**value)
        if type(settings.rtc_wait) is not bool or (settings.rtc_wait and settings.chunk_mode != 'rtc'):
            raise ValueError('rtc_wait requires an RTC-trained chunk mode')
        if settings.chunk_mode not in ('replan', 'sequential', 'rtc'):
            raise ValueError('G1 chunk_mode must be replan, sequential or rtc')
        if (type(settings.rtc_prefix_steps) is not int
                or (settings.chunk_mode == 'rtc' and not 4 <= settings.rtc_prefix_steps < 48)
                or (settings.chunk_mode != 'rtc' and settings.rtc_prefix_steps != 0)):
            raise ValueError('RTC prefix must cover the native preview and leave a suffix')
        steps = settings.rtc_execution_steps
        if steps is not None and (settings.chunk_mode != 'rtc' or type(steps) is not int or steps < 1):
            raise ValueError('A fixed execution window requires a positive number of fresh RTC rows')
        if type(settings.replan_steps) is not int or not 1 <= settings.replan_steps <= 24:
            raise ValueError('G1 replan_steps must be an integer in [1,24]')
        for name, number in vars(settings).items():
            if name in ('chunk_mode', 'rtc_prefix_steps', 'rtc_wait', 'rtc_execution_steps') or (name == 'blend_s' and settings.chunk_mode in ('sequential', 'rtc') and number == 0):
                continue
            if not math.isfinite(number) or number <= 0:
                raise ValueError(f'G1 online {name} must be finite and positive')
        if settings.chunk_mode in ('sequential', 'rtc') and settings.blend_s != 0:
            raise ValueError('Sequential chunks must disable cross-chunk blending')
        if settings.chunk_mode == 'replan' and (settings.blend_s < .08 or settings.settle_s < settings.blend_s):
            raise ValueError('The blend must cover preview and settling must cover the blend')
        if any(abs(getattr(settings, name) * 50 - round(getattr(settings, name) * 50)) > 1e-7
               for name in ('blend_s', 'settle_s')):
            raise ValueError('Reference transitions must use complete 20ms control intervals')
        return settings


def yaw(pose):
    matrix = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def blend_rows(first, second, alpha):
    """Interpolate physical body poses and hand joint targets."""
    first, second = np.asarray(first), np.asarray(second)
    alpha = np.asarray(alpha)
    output = first + alpha[:, None] * (second - first)
    rotations = Rotation.from_quat(first[:, [4, 5, 6, 3]])
    delta = rotations.inv() * Rotation.from_quat(second[:, [4, 5, 6, 3]])
    output[:, 3:7] = (rotations * Rotation.from_rotvec(delta.as_rotvec() * alpha[:, None])).as_quat()[:, [3, 0, 1, 2]]
    return output.astype(np.float32)


class ReferenceTimeline:
    """Keep committed samples, blend future revisions, and retain bounded history.

    XY is a continuous reference gauge, not measured robot odometry. The initial
    heading is measured once; subsequent model windows use the reference frame
    captured at their observation anchor. World height is never rebased.
    """

    def __init__(self, default_joint_pos, hand_dim, initial_yaw, settings, initial_hands=None):
        self.settings = settings
        self.width = 36 + hand_dim
        self.standing = np.zeros(self.width, np.float32)
        self.standing[2] = settings.hold_root_height_m
        self.standing[3:7] = Rotation.from_euler('z', initial_yaw).as_quat()[[3, 0, 1, 2]]
        self.standing[7:36] = np.asarray(default_joint_pos)
        if hand_dim:
            hands = np.asarray(initial_hands, np.float32)
            if hands.shape != (hand_dim,) or not np.isfinite(hands).all():
                raise ValueError('Hand references require explicit finite initial measured fingers')
            self.standing[36:] = hands
        if self.standing[7:36].shape != (29,) or not np.isfinite(self.standing).all():
            raise ValueError('Expected the pinned native default body29')
        self.times = np.array([-.32, 0.])
        self.values = np.stack((self.standing, self.standing))
        self.accepted = 0
        self.last_accept_s = None

    def sample(self, times):
        times = np.asarray(times, np.float64)
        bounded = np.clip(times, self.times[0], self.times[-1])
        body = sample_poses(self.values[:, :36], self.times, bounded)
        hands = np.column_stack([np.interp(bounded, self.times, column)
                                 for column in self.values[:, 36:].T]) if self.width > 36 else np.empty((len(times), 0))
        return np.concatenate((body, hands), axis=1)

    def frame(self, stamp):
        row = self.sample([stamp])[0]
        return row[:2].copy(), yaw(row)

    def _install(self, times, values, now):
        keep = self.times < times[0] - 1e-9
        keep &= self.times >= now - .36
        self.times = np.r_[self.times[keep], times]
        self.values = np.concatenate((self.values[keep], values))

    def _terminal(self, row):
        target = self.standing.copy()
        target[:2] = row[:2]
        target[3:7] = Rotation.from_euler('z', yaw(row)).as_quat()[[3, 0, 1, 2]]
        target[36:] = row[36:]
        return target

    def accept(self, actions, anchor_s, anchor_xy, anchor_yaw, now_s):
        actions = np.asarray(actions, np.float32)
        if actions.shape != (48, self.width) or not np.isfinite(actions).all():
            raise ValueError(f'G1 requires finite [48,{self.width}] predictions')
        source = anchor_s + np.arange(48) / 30
        switch = math.ceil((now_s + .08) * 50 - 1e-8) / 50
        if switch + self.settings.blend_s > source[-1]:
            raise ValueError('Prediction has insufficient unexpired reference for a transition')
        world = world_reference(actions, anchor_xy, anchor_yaw)
        # A 50Hz representation is enough for every native reference offset.
        count = int(math.floor((source[-1] - switch) * 50 + 1e-8)) + 1
        times = switch + np.arange(count) / 50
        body = sample_poses(world[:, :36], source, times)
        hands = np.column_stack([np.interp(times, source, column) for column in world[:, 36:].T]) if self.width > 36 else np.empty((count, 0))
        predicted = np.concatenate((body, hands), axis=1)
        alpha = np.clip((times - switch) / self.settings.blend_s, 0, 1)
        alpha = alpha * alpha * (3 - 2 * alpha)
        predicted = blend_rows(self.sample(times), predicted, alpha)
        terminal = self._terminal(predicted[-1])
        tail_times = times[-1] + np.arange(1, round(self.settings.settle_s * 50) + 1) / 50
        alpha = np.clip((tail_times - times[-1]) / self.settings.settle_s, 0, 1)
        alpha = alpha * alpha * (3 - 2 * alpha)
        tail = blend_rows(np.tile(predicted[-1], (len(alpha), 1)), np.tile(terminal, (len(alpha), 1)), alpha)
        self._install(np.r_[times, tail_times], np.concatenate((predicted, tail)), now_s)
        self.accepted += 1
        self.last_accept_s = now_s

    def settle(self, now_s):
        switch = math.ceil((now_s + .08) * 50 - 1e-8) / 50
        start = self.sample([switch])[0]
        times = switch + np.arange(round(self.settings.settle_s * 50) + 1) / 50
        alpha = np.clip((times - switch) / self.settings.settle_s, 0, 1)
        alpha = alpha * alpha * (3 - 2 * alpha)
        values = blend_rows(np.tile(start, (len(alpha), 1)), np.tile(self._terminal(start), (len(alpha), 1)), alpha)
        self._install(times, values, now_s)

    def window(self, now_s):
        return self.sample(now_s + np.asarray(REFERENCE_STEPS) / 50)

    def recover(self, now_s, duration_s, initial_pose=None):
        """Replace unsafe future motion with a gradual reset from the current reference.

        Keep past samples and the current hand target. This exceptional reset
        does not alter ordinary chunk playback or operator reset timing.
        """
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError('Recovery duration must be positive and finite')
        start = self.sample([now_s])[0]
        if initial_pose is not None:
            initial_pose = np.asarray(initial_pose)
            if initial_pose.shape != (36,) or not np.isfinite(initial_pose).all():
                raise ValueError('Recovery entry must contain a finite measured pose36')
            start[:36] = initial_pose
        times = now_s + np.linspace(0., duration_s, round(duration_s * 50) + 1)
        alpha = (times - now_s) / duration_s
        alpha = alpha * alpha * (3 - 2 * alpha)
        values = blend_rows(np.tile(start, (len(alpha), 1)),
                            np.tile(self._terminal(start), (len(alpha), 1)), alpha)
        self._install(times, values, now_s)


class SequentialReferenceTimeline(ReferenceTimeline):
    """Play whole chunks from row zero, then hold the last reference until replaced.

    Separate segments prevent interpolation across chunk boundaries or rewriting
    the history seen by the persistent WBC. Explicit operator settling is retained.
    """

    def __init__(self, default_joint_pos, hand_dim, initial_yaw, settings, initial_hands=None):
        super().__init__(default_joint_pos, hand_dim, initial_yaw, settings, initial_hands)
        self.segments = [(self.times, self.values)]
        self.execution_end_s = -math.inf

    def sample(self, times):
        times = np.asarray(times, np.float64)
        owners = np.maximum(0, np.searchsorted([t[0] for t, _ in self.segments], times, side='right') - 1)
        result = np.empty((len(times), self.width), np.float32)
        for owner in np.unique(owners):
            source, values = self.segments[owner]
            mask = owners == owner
            bounded = np.clip(times[mask], source[0], source[-1])
            result[mask, :36] = sample_poses(values[:, :36], source, bounded)
            if self.width > 36:
                result[mask, 36:] = np.column_stack([np.interp(bounded, source, col) for col in values[:, 36:].T])
        return result

    def _install(self, times, values, now):
        self.segments = [(t, v) for t, v in self.segments if t[0] < times[0]]
        self.segments.append((times, values))
        while len(self.segments) > 1 and self.segments[1][0][0] <= now - .36:
            self.segments.pop(0)
        self.times, self.values = times, values

    def accept(self, actions, anchor_s, anchor_xy, anchor_yaw, now_s):
        actions = np.asarray(actions, np.float32)
        if actions.shape != (48, self.width) or not np.isfinite(actions).all():
            raise ValueError(f'G1 requires finite [48,{self.width}] predictions')
        world = world_reference(actions, anchor_xy, anchor_yaw)
        self._install(now_s + np.arange(48) / 30, world, now_s)
        self.execution_end_s = now_s + 48 / 30
        self.accepted += 1
        self.last_accept_s = now_s

    def settle(self, now_s):
        super().settle(now_s)
        self.execution_end_s = now_s


class RTCReferenceTimeline(SequentialReferenceTimeline):
    """Replace only an uncommitted suffix on the observation's physical clock."""

    def __init__(self, default_joint_pos, hand_dim, initial_yaw, settings, initial_hands=None, *, horizon=48):
        super().__init__(default_joint_pos, hand_dim, initial_yaw, settings, initial_hands)
        self.horizon = horizon

    def execution_rows(self, actions):
        actions = np.asarray(actions, np.float32)
        if actions.shape != (self.horizon, self.width) or not np.isfinite(actions).all():
            raise ValueError(f'G1 requires finite [{self.horizon},{self.width}] predictions')
        fresh = self.settings.rtc_execution_steps
        return actions if fresh is None else actions[:self.settings.rtc_prefix_steps + fresh]

    def accept(self, actions, anchor_s, anchor_xy, anchor_yaw, now_s):
        actions = self.execution_rows(actions)
        start = self.settings.rtc_prefix_steps - 1
        times = anchor_s + np.arange(len(actions)) / 30
        if now_s + .08 > times[start] + 1e-8:
            raise ValueError('RTC response cannot rewrite the committed native preview')
        world = world_reference(actions, anchor_xy, anchor_yaw)
        # Retain the last committed row as the suffix interpolation endpoint.
        # Historical samples and every earlier future reference stay untouched.
        self._install(times[start:], world[start:], now_s)
        self.execution_end_s = anchor_s + len(actions) / 30
        self.accepted += 1
        self.last_accept_s = now_s


    def accept_held(self, actions, anchor_s, anchor_xy, anchor_yaw, now_s):
        actions = self.execution_rows(actions)
        if anchor_s < self.execution_end_s - 1e-8:
            raise ValueError('RTC wait requires an observation after the previous motion ends')
        start = self.settings.rtc_prefix_steps - 1
        world = world_reference(actions, anchor_xy, anchor_yaw)
        switch = math.ceil((now_s + .08) * 50 - 1e-8) / 50
        held = self.sample([switch])[0]
        committed = world[:start + 1].copy()
        opposite = np.sum(committed[:, 3:7] * held[None, 3:7], axis=1) < 0
        committed[opposite, 3:7] *= -1
        if not np.allclose(committed, held[None], atol=2e-5, rtol=0):
            raise ValueError('RTC wait prefix must match the held physical reference')
        world[start] = held
        duration = (len(actions) - 1 - start) / 30
        ramp = min(.2, duration)
        elapsed = np.r_[np.arange(0., duration + ramp, .02), duration + ramp]
        progress = elapsed - ramp / 2
        accelerating = elapsed < ramp
        u = elapsed[accelerating] / ramp
        progress[accelerating] = ramp * (u ** 3 - .5 * u ** 4)
        decelerating = elapsed > duration
        u = (elapsed[decelerating] - duration) / ramp
        progress[decelerating] = duration - ramp / 2 + ramp * (u - u ** 3 + .5 * u ** 4)
        source = np.arange(len(actions) - start) / 30
        progress = np.clip(progress, 0., duration)
        body = sample_poses(world[start:, :36], source, progress)
        hands = (np.column_stack([np.interp(progress, source, col) for col in world[start:, 36:].T])
                 if self.width > 36 else np.empty((len(progress), 0)))
        values = np.concatenate((body, hands), axis=1)
        values[0], values[-1] = held, world[-1]
        self._install(switch + elapsed, values, now_s)
        self.execution_end_s = switch + duration + ramp
        self.accepted += 1
        self.last_accept_s = now_s


class RTCWaitReferenceTimeline(RTCReferenceTimeline):
    """Infer at rest, then play the entire RTC suffix without catching up time.

    The fixed prefix describes the held reference. Two 200ms time ramps start
    and stop at zero speed, never advancing the model clock faster than 30Hz.
    The native 80ms preview remains committed while a returned chunk is queued.
    """

    def settle(self, now_s):
        super().settle(now_s)
        # A moving operator reset must finish before a held RTC prefix exists.
        # Reuse the prefix equality tolerance; an already-held pose stays ready.
        if not np.allclose(self.values, self.values[-1], atol=2e-5, rtol=0):
            self.execution_end_s = float(self.times[-1])

    def accept(self, actions, anchor_s, anchor_xy, anchor_yaw, now_s):
        self.accept_held(actions, anchor_s, anchor_xy, anchor_yaw, now_s)
