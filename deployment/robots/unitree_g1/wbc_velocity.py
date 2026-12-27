"""Keyboard VelocityPolicy beside the unchanged VLA reference timeline."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .wbc_live import WbcLiveMode


@dataclass(frozen=True)
class VelocitySettings:
    assets: str
    forward_m_s: float = .3
    backward_m_s: float = .2
    turn_rad_s: float = .5
    key_timeout_s: float = .6

    @classmethod
    def from_config(cls, values):
        result = cls(**values)
        if not result.assets or any(not math.isfinite(v) or v <= 0
                                   for k, v in vars(result).items() if k != 'assets'):
            raise ValueError('Velocity settings require assets and positive finite values')
        return result


class KeyboardVelocity:
    """Physical speed presets mapped to the policy's original joystick contract."""

    def __init__(self, settings, policy_config):
        self.settings = settings
        self.ranges = np.asarray(policy_config['velocity']['ranges'], np.float32)
        self.deadband = float(policy_config['velocity']['deadband'])
        self.clear()

    def clear(self):
        self.command = np.zeros(3, np.float32)
        self.pressed = set()
        self.tap_key = None
        self.stamp = -math.inf
        self.last_terminal_probe = -math.inf

    def probe_terminal(self, now):
        if self.pressed and now - self.last_terminal_probe >= .1:
            print('\x1b[5n', end='', flush=True)
            self.last_terminal_probe = now

    def axes(self, event, now):
        # The Workbench publishes a held-key snapshot at 10 Hz with a 250 ms lease.
        if now - self.stamp >= min(.25, self.settings.key_timeout_s):
            self.clear()
        directions = {'forward', 'backward', 'strafe_left', 'strafe_right', 'left', 'right'}
        if isinstance(event, tuple):
            key, kind = event
            if key == 'halt' and kind != 'release':
                self.clear()
            elif key in directions:
                if kind == 'release':
                    self.pressed.discard(key)
                elif kind == 'press' or (kind == 'repeat' and key in self.pressed):
                    self.pressed.add(key)
                    self.tap_key = None
                    self.stamp = now
        elif event in ('halt', 'terminal_focus_lost'):
            self.clear()
        elif event == 'terminal_alive' and self.pressed:
            self.stamp = now
        elif event in directions:
            # Plain terminals report bytes without key-up. Keep one short-lived tap.
            self.pressed.clear()
            self.tap_key = event
            self.stamp = now

        keys = {self.tap_key} if self.tap_key else self.pressed
        self.command[:] = [('forward' in keys) - ('backward' in keys),
                           ('strafe_left' in keys) - ('strafe_right' in keys),
                           ('left' in keys) - ('right' in keys)]
        # With the G1 checkpoint, a quarter-scale reverse or lateral key yields
        # 0.092 m/s, below the native 0.1 gait threshold. 30% gives 0.120 m/s.
        values = .25 * self.command
        if self.command[0] < 0:
            values[0] = .30 * self.command[0]
        values[1] = .30 * self.command[1]
        # Respect narrower physical limits in existing route configurations.
        for i, limit in ((0, self.settings.forward_m_s if values[0] >= 0 else self.settings.backward_m_s),
                         (2, self.settings.turn_rad_s)):
            bound = self.ranges[i, 1] if values[i] >= 0 else -self.ranges[i, 0]
            if bound > 0:
                cap = self.deadband + (1 - self.deadband) * limit / bound
                values[i] = np.clip(values[i], -cap, cap)
        return np.array([[-values[1], values[0]], [-values[2], 0]], np.float32)


class VelocityMode(WbcLiveMode):
    """Native policy handoff; original initialization, settling and locking remain."""

    def __init__(self, controller, settings, velocity, keyboard):
        super().__init__(controller, settings)
        self.velocity, self.keyboard = velocity, keyboard
        self.control_source = 'velocity'

    @property
    def task_mode(self):
        return self.mode == 'wbc' and self.control_source == 'vla'

    def reference_quat(self, now):
        reference = super().reference_quat(now)
        if reference is not None and self.control_source == 'velocity':
            return np.array([1., 0., 0., 0.])
        return reference

    def stop(self, now):
        self.keyboard.clear()
        super().stop(now)

    def recover(self, now, feedback=None):
        if self.mode == 'recovering':
            return
        from_velocity = self.control_source == 'velocity'
        if from_velocity:
            if feedback is None:
                raise ValueError('Velocity recovery requires current measured feedback')
            self._enter('vla', now, feedback, None)
        self.keyboard.clear()
        super().recover(now, feedback)
        if from_velocity:
            # The task codec was dormant. Start its reset reference at measured
            # posture and blend PD targets from the last velocity command.
            self.recovery_origin = self.target.copy()
            pose = self.controller.timeline.sample([now])[0, :36].copy()
            pose[3:7], pose[7:] = feedback['root_quat_w'], feedback['joint_pos']
            self.controller.timeline.recover(now, self.settings.init_blend_s, initial_pose=pose)

    def _enter(self, source, now, feedback, measured_hands):
        controller = self.controller
        controller.pause(now)  # Invalidates responses from the previous VLA session.
        self.keyboard.clear()
        if measured_hands is not None:
            self.hand_target = np.asarray(measured_hands).copy()
        if source == 'velocity':
            self.velocity.enter(feedback)
        else:
            accepted = controller.timeline.accepted
            yaw = Rotation.from_quat(feedback['root_quat_w'][[1, 2, 3, 0]]).as_euler('xyz')[2]
            controller.timeline = controller.new_timeline(yaw, self.hand_target)
            controller.timeline.accepted = accepted
            # Current standing reference starts at the actual handoff time.
            controller.timeline.settle(now)
            controller.codec.reset()  # Controller entry fills measured history and aligns yaw.
        self.control_source = source

    def step(self, now, feedback, observation, *, feedback_stamp_s, event=None, measured_hands=None):
        if self.mode == 'recovering':
            self.keyboard.clear()
            return self.recovery_step(now, feedback, feedback_stamp_s=feedback_stamp_s, event=event)
        controller = self.controller
        if event == 'stop':
            self.stop(now)
        if self.stopping is None:
            if event == 'mode' and self.mode == 'locked':
                self._enter('velocity', now, feedback, measured_hands)
                # Fixed standing has completed its ramp before accepting M.
                self.mode, self.since = 'wbc', now
            elif event == 'mode' and self.mode == 'wbc':
                self._enter('vla' if self.control_source == 'velocity' else 'velocity',
                            now, feedback, measured_hands)
                print('MIMIC_CONTROL_MODE: ' + self.control_source, flush=True)
                event = None
            elif event == 'lock' and self.mode == 'wbc':
                controller.pause(now)
                self.keyboard.clear()
                self.mode, self.since = 'settling', now
            elif self.task_mode:
                if event == 'right' and not controller.enabled and controller.error is None:
                    controller.enable(now)
                elif event in {'left', 'home'}:
                    controller.pause(now)

        gains = {}
        if self.mode in {'entering', 'wbc', 'settling'}:
            if self.control_source == 'velocity':
                active_event = event if self.mode == 'wbc' and self.stopping is None else None
                output = self.velocity.step(feedback, self.keyboard.axes(active_event, now))
                gains = {key: output[key] for key in ('kp', 'kd')}
            else:
                output = controller.step(now, feedback, observation if self.task_mode else None,
                                         feedback_stamp_s=feedback_stamp_s)
                self.hand_target = output['hand_target'].copy()
            self.target = output['joint_target'].copy()
        if self.mode in {'entering', 'locking'}:
            alpha = min(max((now - self.since) / self.settings.init_blend_s, 0.), 1.)
            alpha = alpha * alpha * (3. - 2. * alpha)
            destination = self.target if self.mode == 'entering' else self.default
            self.target = self.origin + alpha * (destination - self.origin)
            if now - self.since >= self.settings.init_blend_s - 1e-8:
                self.mode = 'wbc' if self.mode == 'entering' else 'locked'
        elif self.mode == 'settling' and now - self.since >= self.settings.stop_settle_s - 1e-8:
            self.origin = self.target.copy()
            self.mode, self.since = 'locking', now
        elif self.mode == 'locked':
            self.target = self.default.copy()
        return {'joint_target': self.target.copy(), 'hand_target': self.hand_target.copy(), **gains}
