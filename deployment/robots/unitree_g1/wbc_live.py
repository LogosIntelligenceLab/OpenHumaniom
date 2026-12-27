"""Explicit motor ownership for continuous G1 control, with an owned watchdog bridge."""

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, replace
import fcntl
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .wbc_online import G1OnlineController
from .wbc_timeline import OnlineSettings, ReferenceTimeline
from .task_sequence import TaskSequence, print_task_status


@dataclass(frozen=True)
class LiveSettings:
    state_port: int = 5590
    command_port: int = 5591
    bridge_watchdog_s: float = .1
    init_blend_s: float = 3.
    init_max_joint_delta_rad: float = .35
    max_base_tilt_rad: float = .35
    max_task_tilt_rad: float = math.radians(40.)
    max_tracking_tilt_error_rad: float = .35
    tilt_confirmation_s: float = .1
    stop_settle_s: float = 1.2
    tilt_recovery_enabled: bool = True

    @classmethod
    def from_config(cls, value):
        settings = cls(**value)
        if type(settings.tilt_recovery_enabled) is not bool:
            raise ValueError('tilt_recovery_enabled must be an explicit boolean')
        for key, value in vars(settings).items():
            if key == 'tilt_recovery_enabled':
                continue
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Live settings must be positive and finite: ' + key)
        if any(type(getattr(settings, key)) is not int or not 1024 <= getattr(settings, key) <= 65535
               for key in ('state_port', 'command_port')) or settings.state_port == settings.command_port:
            raise ValueError('Select two distinct unprivileged native bridge ports')
        if not .04 <= settings.bridge_watchdog_s <= .2 or settings.init_blend_s < 3.:
            raise ValueError('Use a 40-200ms watchdog and at least three seconds of initialization')
        if abs(settings.init_blend_s * 50 - round(settings.init_blend_s * 50)) > 1e-7:
            raise ValueError('Initialization/recovery must use complete 20ms control intervals')
        if not settings.max_base_tilt_rad <= settings.max_task_tilt_rad <= math.radians(40.):
            raise ValueError('Task tilt ceiling must cover initialization and remain at most 40 degrees')
        if settings.max_tracking_tilt_error_rad > settings.max_base_tilt_rad:
            raise ValueError('Tracking tilt error must not exceed the initialization tilt limit')
        return settings


class TiltViolation(ValueError):
    """A posture violation with otherwise valid, fresh measured feedback."""

    def __init__(self, diagnostic, feedback):
        super().__init__('G1 base tilt guard: ' + json.dumps(diagnostic))
        self.diagnostic, self.feedback = diagnostic, feedback


class FreshFeedback:
    """Native state tick freshness is independent of camera and VLA progress."""

    def __init__(self, max_age_s, max_tilt_rad, max_task_tilt_rad=math.radians(40.),
                 max_tracking_tilt_error_rad=.35, tilt_confirmation_s=0., *, tilt_recovery_enabled=True):
        self.max_age, self.max_tilt = max_age_s, max_tilt_rad
        self.max_task_tilt, self.max_tracking_tilt = max_task_tilt_rad, max_tracking_tilt_error_rad
        self.last_tick, self.stamp = None, -math.inf
        self.tilt_confirmation_s = tilt_confirmation_s
        self.tilt_over_since = None
        self.tilt_status = None
        self.tilt_recovery_enabled = tilt_recovery_enabled

    def read(self, state, now, reference_quat=None, *, locking=False):
        if state is None:
            raise TimeoutError('Native G1 measured state is unavailable')
        qpos, qvel = np.asarray(state.qpos), np.asarray(state.qvel)
        if qpos.shape != (36,) or qvel.shape != (35,) or not np.isfinite(np.r_[qpos, qvel]).all():
            raise ValueError('Native G1 measured state is malformed')
        if state.tick != self.last_tick:
            self.last_tick, self.stamp = state.tick, now
        if not 0 <= now - self.stamp <= self.max_age:
            raise TimeoutError('Native G1 measured state tick is stale')
        if abs(np.linalg.norm(qpos[3:7]) - 1.) > .01:
            raise ValueError('Measured G1 quaternion is not normalized')
        rotation = Rotation.from_quat(qpos[[4, 5, 6, 3]])
        gravity = rotation.as_matrix()[2]
        tilt = float(np.arccos(np.clip(gravity[2], -1, 1)))
        # A return-to-lock blend is still a runtime transition, not a fresh INIT.
        # Fixed standing retains the stricter limit after the blend completes.
        reference_tilt, tracking_error = 0., tilt
        limit = self.max_task_tilt if locking else self.max_tilt
        if reference_quat is not None:
            reference = np.asarray(reference_quat)
            if (reference.shape != (4,) or not np.isfinite(reference).all()
                    or abs(np.linalg.norm(reference) - 1.) > .01):
                raise ValueError('Guard reference quaternion is malformed')
            expected = Rotation.from_quat(reference[[1, 2, 3, 0]]).as_matrix()[2]
            reference_tilt = float(np.arccos(np.clip(expected[2], -1, 1)))
            # Body-frame gravity ignores world yaw but detects leaning opposite
            # to the reference, unlike subtracting scalar tilt magnitudes.
            tracking_error = float(np.arccos(np.clip(gravity @ expected, -1, 1)))
            limit = self.max_task_tilt
        invalid_tracking = reference_quat is not None and tracking_error > self.max_tracking_tilt
        over_limit = tilt > limit
        if (self.tilt_recovery_enabled and over_limit and reference_quat is not None and reference_tilt <= limit
                and not invalid_tracking and self.tilt_confirmation_s > 0.):
            if self.tilt_over_since is None:
                self.tilt_over_since = now
                print('MIMIC_TILT_PENDING: ' + json.dumps({'measured_rad': tilt,
                      'reference_rad': reference_tilt, 'tracking_error_rad': tracking_error,
                      'confirmation_s': self.tilt_confirmation_s}), flush=True)
            over_limit = now - self.tilt_over_since >= self.tilt_confirmation_s - 1e-9
        else:
            self.tilt_over_since = None
        self.tilt_status = {'tick': int(state.tick),
                'measured_rad': tilt, 'reference_rad': reference_tilt,
                'tracking_error_rad': tracking_error, 'absolute_limit_rad': limit,
                'tracking_limit_rad': self.max_tracking_tilt,
                'tilt_recovery_enabled': self.tilt_recovery_enabled,
                'root_quat_w': qpos[3:7].tolist(), 'root_ang_vel_b': qvel[3:6].tolist()}
        feedback = dict(joint_pos=qpos[7:].copy(), joint_vel=qvel[6:].copy(),
                    root_quat_w=qpos[3:7].copy(), root_ang_vel_b=qvel[3:6].copy())
        if self.tilt_recovery_enabled and (over_limit or reference_tilt > limit or invalid_tracking):
            raise TiltViolation(self.tilt_status, feedback)
        return feedback


class TickSchedule:
    """Reanchor a late schedule without skipping native policy history ticks."""

    def __init__(self, max_lateness_s):
        self.started = time.monotonic()
        self.max_lateness_s = max_lateness_s
        self.reanchors = 0

    def wait(self, tick):
        nominal = tick / 50
        time.sleep(max(0., self.started + nominal - time.monotonic()))
        actual = time.monotonic()
        lateness = actual - self.started - nominal
        if lateness > self.max_lateness_s:
            self.started = actual - nominal
            self.reanchors += 1
            return actual, lateness
        return actual, 0.


class VlaDiagnostics:
    """Report operator acknowledgements and stalled inference without controlling it."""

    def __init__(self):
        self.enabled, self.error, self.phase = False, None, None
        self.last_emit, self.accepted_on_start, self.dropped = -math.inf, 0, 0

    def report(self, now, event, session, controller, observation, *, hand_error=None, late=False,
               camera_error=None, observation_requested=None):
        accepted = controller.timeline.accepted
        if controller.enabled and not self.enabled:
            self.accepted_on_start = accepted
        if hand_error:
            phase = 'hand_fault_latched'
        elif controller.error:
            phase = 'model_error_latched'
        elif not session.task_mode:
            phase = 'not_in_vla_mode'
        elif not controller.enabled:
            phase = 'timing_pause' if late else 'paused'
        elif getattr(controller, 'rtc_retry_after_s', None) is not None:
            phase = 'rtc_retry_current_observation'
        elif accepted > self.accepted_on_start:
            phase = 'receiving_actions'
        elif controller.pending is not None:
            phase = 'waiting_for_model'
        else:
            phase = 'waiting_for_fresh_image'
        changed_error = controller.error != self.error
        dropped = controller.dropped > self.dropped and now - self.last_emit >= 1.
        first_actions = phase in {'receiving_actions', 'rtc_retry_current_observation'} and self.phase != phase
        heartbeat = controller.enabled and now - self.last_emit >= 5.
        if event is not None or changed_error or dropped or first_actions or heartbeat:
            age = now - controller.last_request if math.isfinite(controller.last_request) else None
            print('MIMIC_VLA_STATUS ' + json.dumps(dict(event=event, phase=phase,
                mode=session.mode, vla_enabled=controller.enabled, image_available=observation is not None,
                observation_requested=observation_requested, camera_input_error=camera_error,
                pending=controller.pending is not None, request_age_s=age, accepted_chunks=accepted,
                dropped_chunks=controller.dropped, last_response_age_s=controller.last_response_age_s,
                last_drop_reason=controller.last_drop_reason,
                request_timing=getattr(controller, 'last_client_timing', {}),
                error=controller.error, hand_error=hand_error)), flush=True)
            self.last_emit = now
        self.enabled, self.error, self.phase, self.dropped = controller.enabled, controller.error, phase, controller.dropped


class HandFaultRecovery:
    """Latch hand-only faults without releasing the independent body motor owner."""

    errors = (TimeoutError, RuntimeError, ValueError)

    def __init__(self):
        self.error = None
        self.recoveries = 0

    def trip(self, error, now, session, feedback, hands):
        if self.error is not None:
            return
        self.error = f'{type(error).__name__}: {error}'
        previous = session.recoveries
        session.recover(now, feedback)
        self.recoveries = session.recoveries - previous
        # Replace any queued hand target with hold; never wait for hand feedback.
        try:
            hands.hold()
        except self.errors as hold_error:
            print('MIMIC_HAND_HOLD_UNAVAILABLE: ' + str(hold_error), flush=True)
        print('MIMIC_HAND_FAULT: VLA paused; hand output disabled; body WBC retained; '
              'returning to reset. Task keys are latched off for this session; Q exits. ' +
              json.dumps({'error': self.error, 'reset_s': session.settings.init_blend_s}), flush=True)

    def read(self, hands, now, session, feedback):
        if self.error is not None:
            return None
        try:
            return hands.read()
        except self.errors as error:
            self.trip(error, now, session, feedback, hands)
            return None

    def publish(self, hands, target, now, session, feedback):
        if self.error is not None:
            return
        try:
            hands.publish(target)
        except self.errors as error:
            # Feedback can expire between the pre-tick read and the hand send.
            self.trip(error, now, session, feedback, hands)

    def event(self, event):
        return event if self.error is None or event == 'stop' else None


class WbcLiveMode:
    """Keep fixed joint targets until M explicitly selects the learned WBC.

    One existing bridge owns the motors throughout. Mode transitions retain
    native gains and blend targets using the native INIT duration; they do not
    imply dynamic-balance qualification or a compliant manual-movement mode.
    """

    def __init__(self, controller, settings):
        self.controller, self.settings = controller, settings
        self.default = controller.codec.default[controller.codec.to_real].copy()
        self.hand_target = controller.timeline.sample([0.])[0, 36:].copy()
        self.target = self.default.copy()
        self.mode, self.since, self.stopping = 'locked', 0., None
        self.recoveries = 0
        self.recovery_stable_since = None
        self.recovery_origin = None
        self.recovery_notice_s = -math.inf

    @property
    def task_mode(self):
        return self.mode == 'wbc'

    def reference_quat(self, now):
        if self.mode in {'entering', 'wbc', 'settling', 'recovering'}:
            return self.controller.timeline.sample([now])[0, 3:7]
        return None

    def read_feedback(self, fresh, state, feedback_time_s, now_s):
        """Handle posture recovery only; stale or malformed feedback still propagates."""
        try:
            return fresh.read(state, feedback_time_s, self.reference_quat(now_s), locking=self.mode == 'locking')
        except TiltViolation as error:
            if self.mode != 'recovering':
                print('MIMIC_TILT_RECOVERY ' + json.dumps({'mode': self.mode,
                    'reset_s': self.settings.init_blend_s, **error.diagnostic}), flush=True)
                self.recover(now_s, error.feedback)
            return error.feedback

    def recover(self, now, feedback=None):
        """Pause VLA once and retain powered WBC until measured reset is reached."""
        if self.mode == 'recovering':
            return
        inactive = self.mode in {'locked', 'locking'}
        self.recovery_origin = self.target.copy() if inactive or self.mode == 'entering' else None
        if inactive:
            # An inactive policy has no consecutive history. Resume it just as
            # M does, blending from the last commanded target, never a step.
            self.controller.codec.reset()
        self.controller.pause(now)
        self.controller.timeline.recover(now, self.settings.init_blend_s)
        self.mode, self.since = 'recovering', now
        self.recovery_stable_since = None
        self.recovery_notice_s = now
        self.recoveries += 1

    def observe_recovery(self, now, diagnostic, *, resume_blocked=False):
        """Require measured recovery; a generated upright target alone is insufficient."""
        if self.mode != 'recovering' or self.stopping is not None:
            return
        healthy = (diagnostic['measured_rad'] <= self.settings.max_base_tilt_rad
                   and diagnostic['tracking_error_rad'] <= self.settings.max_tracking_tilt_error_rad)
        if healthy:
            if self.recovery_stable_since is None:
                self.recovery_stable_since = now
        else:
            self.recovery_stable_since = None
        elapsed = now - self.since
        if (elapsed >= self.settings.init_blend_s - 1e-8
                and self.recovery_stable_since is not None
                and now - self.recovery_stable_since >= self.settings.tilt_confirmation_s - 1e-8):
            self.mode = 'wbc'
            instruction = ('Hand fault remains latched; task keys disabled; Q exits.' if resume_blocked else
                           'D/Right explicitly resumes; M selects the configured non-task mode.')
            print('MIMIC_RECOVERY_READY: measured reset reached; WBC active; VLA paused. ' + instruction, flush=True)
        elif now - self.recovery_notice_s >= 5.:
            print('MIMIC_RECOVERY_WAITING: WBC active; VLA paused; measured reset not reached; ' +
                  json.dumps({'elapsed_s': elapsed, **diagnostic}), flush=True)
            self.recovery_notice_s = now

    def recovery_step(self, now, feedback, *, feedback_stamp_s, event=None):
        if event == 'stop':
            self.stop(now)
        output = self.controller.step(now, feedback, None, feedback_stamp_s=feedback_stamp_s)
        self.target = output['joint_target'].copy()
        self.hand_target = output['hand_target'].copy()
        if self.recovery_origin is not None:
            alpha = np.clip((now - self.since) / self.settings.init_blend_s, 0., 1.)
            alpha = alpha * alpha * (3. - 2. * alpha)
            self.target = self.recovery_origin + alpha * (self.target - self.recovery_origin)
        return {'joint_target': self.target.copy(), 'hand_target': self.hand_target.copy()}

    def stop(self, now):
        if self.stopping is None:
            self.stopping = now
            if self.mode in {'entering', 'wbc', 'settling'}:
                self.controller.pause(now)

    def step(self, now, feedback, observation, *, feedback_stamp_s, event=None, measured_hands=None):
        if self.mode == 'recovering':
            return self.recovery_step(now, feedback, feedback_stamp_s=feedback_stamp_s, event=event)
        controller = self.controller
        if event == 'stop':
            self.stop(now)
        if self.stopping is None:
            if event == 'mode' and self.mode == 'locked':
                controller.pause(now)  # Invalidate any old response before rebuilding the reference frame.
                accepted = controller.timeline.accepted
                yaw = Rotation.from_quat(feedback['root_quat_w'][[1, 2, 3, 0]]).as_euler('xyz')[2]
                if measured_hands is not None:
                    self.hand_target = np.asarray(measured_hands).copy()
                controller.timeline = controller.new_timeline(yaw, self.hand_target)
                controller.timeline.accepted = accepted
                controller.codec.reset()
                self.origin = self.target.copy()
                self.mode, self.since = 'entering', now
            elif event == 'mode' and self.mode == 'wbc':
                controller.pause(now)
                self.mode, self.since = 'settling', now
            elif self.mode == 'wbc':
                if event == 'right' and not controller.enabled and controller.error is None:
                    controller.enable(now)
                elif event in {'left', 'home'}:
                    controller.pause(now)

        output = None
        if self.mode in {'entering', 'wbc', 'settling'}:
            output = controller.step(now, feedback, observation if self.mode == 'wbc' else None,
                                     feedback_stamp_s=feedback_stamp_s)
            self.target = output['joint_target'].copy()
            self.hand_target = output['hand_target'].copy()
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
        return {'joint_target': self.target.copy(), 'hand_target': self.hand_target.copy()}


@contextmanager
def owned_bridge(args, settings, config):
    """Start only our bridge, after the command endpoint is exclusively bound."""
    from .application import absolute, ROOT
    from .live import native_environment
    environment = native_environment('')
    environment.update(PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    environment['G1_MIMIC_OWNER_PID'] = str(os.getpid())
    environment['G1_MIMIC_BRIDGE_REPO'] = str(absolute('third_party/logosdeploy'))
    command = [str(absolute(config['wbc']['python'])), '-B', '-m',
        'deployment.robots.unitree_g1.wbc_bridge', '--execute', '--nic', args.nic,
        '--state-port', str(settings.state_port), '--command-port', str(settings.command_port),
        '--watchdog', str(settings.bridge_watchdog_s)]
    ready_read, ready_write = os.pipe()
    environment['G1_MIMIC_READY_FD'] = str(ready_write)
    process = None
    try:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, start_new_session=True,
                                   pass_fds=(ready_write,))
        os.close(ready_write)
        ready_write = None
        wait_for_bridge_ready(process, ready_read)
        yield process
    finally:
        os.close(ready_read)
        if ready_write is not None:
            os.close(ready_write)
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(3)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(3)


def wait_for_bridge_ready(process, ready_fd):
    """Wait for native DDS/socket construction before the first-state deadline.

    No command is queued while construction is pending. Ctrl-C still unwinds
    the owned child; child failure is distinct from missing measured feedback.
    """
    started = time.monotonic()
    next_notice = started
    while True:
        status = process.poll()
        if status is not None:
            raise RuntimeError(f'Native bridge initialization exited with status {status}')
        now = time.monotonic()
        if now >= next_notice:
            print('MIMIC_BRIDGE_STARTING: waiting for native DDS initialization; '
                  f'elapsed_s={now - started:.1f}; Ctrl-C cancels.', flush=True)
            next_notice = now + 5.
        if select.select([ready_fd], [], [], .2)[0]:
            if os.read(ready_fd, 32) != b'ready\n':
                raise RuntimeError('Native bridge closed readiness channel before initialization completed')
            print('MIMIC_BRIDGE_READY: DDS initialized; waiting for first measured state.', flush=True)
            return


def preflight(args, config):
    """Pure validation, without importing or constructing hardware transports."""
    from humaniom.serve.loaders.g1_humaniom import contract
    from humaniom.serve.g1_contract import PROFILES
    if 'online' not in config or 'live' not in config:
        raise ValueError('Physical launch requires the humaniom online and live settings')
    settings = LiveSettings.from_config(config['live'])
    online = OnlineSettings.from_config(config['online'])
    if settings.stop_settle_s < online.settle_s + .08 or online.max_tick_lateness_s >= settings.bridge_watchdog_s:
        raise ValueError('Shutdown must cover settling; controller lateness must fit the bridge watchdog')
    if args.reference_only or getattr(args, 'reference_bootstrap', False):
        raise ValueError('Recorded references and bootstrap flags belong only to offline qualification')
    if (not args.nic or Path(args.nic).name != args.nic or args.nic in {'.', '..'}
            or not (Path('/sys/class/net') / args.nic).is_dir()):
        raise ValueError('Select the explicit existing robot DDS interface with --nic')
    if args.camera_source == 'ros' and args.head_layout not in {'left', 'stereo-left'}:
        raise ValueError('Select --head-layout left or stereo-left for the left-eye-only profile')
    if args.teleop or args.episodes not in (None, 0):
        raise ValueError('The continuous G1 manual session does not accept planner or episode flags')
    seconds = 0. if args.seconds is None else args.seconds
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Session duration must be finite and non-negative')
    from .remote import selected_checkpoint
    checkpoint = selected_checkpoint(args, config['models'][args.backend])
    if not getattr(args, 'client_contract', None):
        contract(checkpoint, config['models'][args.backend])
    if getattr(args, 'body_only', False) and PROFILES[args.backend].model_state_dim != 34:
        raise ValueError('--body-only requires a pose48/state34 checkpoint')
    if args.execute:
        import importlib.util
        from importlib.machinery import PathFinder
        from .application import absolute
        from .logos_imports import python_root
        sdk_path = python_root(absolute('third_party/logosdeploy'))
        if (PathFinder.find_spec('unitree_sdk2py', [str(sdk_path)]) is None
                or importlib.util.find_spec('cyclonedds') is None):
            raise RuntimeError('Verify the bundled Unitree SDK2 and the native runtime CycloneDDS installation')
    return settings, online, {'checkpoint': str(checkpoint), 'hardware_io': False,
        'explicit_execute_required': True, 'control_hz': 50, 'live': vars(settings),
        'online': vars(online), 'native_bridge_started': False,
        'startup_mode': 'locked_standing', 'wbc_mode_key': 'm',
        'hand_control': 'disabled_explicit_body_only' if getattr(args, 'body_only', False) else 'checkpoint_output'}


@contextmanager
def _frozen_startup_gc():
    """Keep startup graphs out of cyclic scans while collecting new objects normally."""
    import gc
    if not gc.isenabled() or gc.get_freeze_count():
        yield
        return
    gc.collect()
    gc.freeze()
    try:
        print('MIMIC_CONTROL_GC_READY ' + json.dumps(dict(
            frozen_objects=gc.get_freeze_count(), new_object_gc_enabled=True)), flush=True)
        yield
    finally:
        gc.unfreeze()


def live(args, config, *, codec_factory=None):
    """Start locked. The split profile enters velocity mode before VLA mode."""
    from .application import absolute
    from .launch import owned_server
    from .live import LiveObservations, conflicting_controllers, measured_observation
    from .ros_camera import owned_ros_camera, geometry_pair_capture
    from .revo2_bridge import OwnedRevo2
    from deployment.control.keyboard import Keyboard
    from deployment.recording.video import NoVideo, VideoEpisode
    from humaniom.serve.g1_contract import PROFILES

    settings, online, result = preflight(args, config)
    if not args.execute:
        return result
    if not sys.stdin.isatty():
        raise RuntimeError('--execute requires an interactive TTY')
    conflicts = conflicting_controllers()
    if conflicts:
        raise RuntimeError('Conflicting robot controllers must be released before execution: ' + str(conflicts))
    profile = PROFILES[args.backend]
    from .logos_imports import install
    install(absolute('third_party/logosdeploy'))
    if codec_factory is None:
        raise ValueError("An explicit humaniom controller is required")
    codec = codec_factory()
    kp, kd = codec.kps, codec.kds
    velocity = velocity_keyboard = None
    if 'velocity' in config:
        from .wbc_velocity import KeyboardVelocity, VelocityMode, VelocitySettings
        from humaniom.serve.wbc.g1_logos_native import NativeVelocity
        velocity_settings = VelocitySettings.from_config(config['velocity'])
        velocity = NativeVelocity(absolute('third_party/logosdeploy'), absolute(velocity_settings.assets))
        velocity_keyboard = KeyboardVelocity(velocity_settings, velocity.config)
    default = codec.default[codec.to_real]
    from sim2real.config.robots.g1 import G1_CFG
    from .native_io import latest_state_io
    from humaniom.contracts.unitree_g1_joints import REAL_JOINT_NAMES
    if tuple(G1_CFG.joint_names) != tuple(REAL_JOINT_NAMES):
        raise ValueError('Native bridge joint order differs from the declared hardware ABI')
    zero = np.zeros(29)
    warmup = ReferenceTimeline(default, 0, 0., online)
    offsets = getattr(codec, 'reference_steps', None)
    reference = warmup.window(0.) if offsets is None else warmup.sample(np.asarray(offsets) / 50)
    codec.step(reference[:, :36], timestamp_s=0., joint_pos=default, joint_vel=zero,
               root_quat_w=np.array([1., 0., 0., 0.]), root_ang_vel_b=np.zeros(3))
    codec.reset()
    result.update(hardware_io=True, native_bridge_started=True)
    with ExitStack() as stack:
        from .ownership import motor_owner
        stack.enter_context(motor_owner(args.nic))
        # Binding the native command socket also excludes other ZMQ command publishers.
        owner_lock = absolute(config['wbc'].get('motor_owner_lock', 'work_dirs/mimiclite_runtime_py310/motor-owner.lock'))
        owner_lock.parent.mkdir(parents=True, exist_ok=True)
        lock = stack.enter_context(owner_lock.open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        client = stack.enter_context(owned_server(args, config, request_timeout_s=online.inference_timeout_s))
        args.geometry_head_pair = geometry_pair_capture(client.metadata, profile)
        args.compact_source_jpeg = (args.no_video and getattr(args, 'source_camera_jpeg', False)
                                    and not args.geometry_head_pair and 'head_right' not in profile.image_keys
                                    and args.head_layout in ('left','stereo-left'))
        stack.enter_context(owned_ros_camera(args))
        cameras = stack.enter_context(LiveObservations(args.camera_host, args.camera_port, args.state_port,
                                                       config['prompt'], args.camera_source, profile,
                                                       geometry_head_pair=args.geometry_head_pair, compact_source_jpeg=args.compact_source_jpeg))
        body_only = getattr(args, 'body_only', False)
        hands = stack.enter_context(OwnedRevo2(args)) if profile.hand_dim and not body_only else None
        video = NoVideo() if args.no_video else VideoEpisode(
            absolute(args.video_dir) / args.backend, profile.image_keys, 30,
            wait_for_fresh_images=True, encoder_threads=1, encoder_preset='ultrafast')
        stack.callback(video.discard)
        hand_deadline = time.monotonic() + 10.
        while True:
            try:
                if hands:
                    hands.read()
                break
            except TimeoutError:
                if time.monotonic() > hand_deadline:
                    raise
                time.sleep(.02)
        video.start(cameras.read_camera_images, wait_for_first_frame=False)
        io = latest_state_io(replace(G1_CFG, low_state_host='127.0.0.1', low_state_port=settings.state_port,
                              low_cmd_bind_addr='127.0.0.1', low_cmd_port=settings.command_port))
        stack.callback(io.close)
        stack.enter_context(_frozen_startup_gc())
        bridge_stack = stack.enter_context(ExitStack())
        process = bridge_stack.enter_context(owned_bridge(args, settings, config))
        extra_keys = {b'm': 'mode', b'M': 'mode'}
        if velocity is not None:
            extra_keys.update({b'a': 'strafe_left', b'A': 'strafe_left',
                               b'd': 'strafe_right', b'D': 'strafe_right', b'w': 'forward', b'W': 'forward', b's': 'backward', b'S': 'backward',
                              b'\x1b[A': 'forward', b'\x1b[B': 'backward', b' ': 'halt',
                              b'l': 'lock', b'L': 'lock'})
        keyboard = stack.enter_context(Keyboard(extra_keys=extra_keys, nonblocking_escape=True, report_key_events=True))
        task_actions = {'strafe_left': 'left', 'strafe_right': 'right'}
        fresh = FreshFeedback(online.state_max_age_s, settings.max_base_tilt_rad,
                              settings.max_task_tilt_rad, settings.max_tracking_tilt_error_rad,
                              settings.tilt_confirmation_s, tilt_recovery_enabled=settings.tilt_recovery_enabled)

        def read(reference_quat=None, *, locking=False, session=None, now=None):
            if process.poll() is not None:
                raise RuntimeError('Owned native watchdog bridge exited')
            state, stamp = io.read_state(), time.monotonic()
            if session is not None:
                return session.read_feedback(fresh, state, stamp, now)
            return fresh.read(state, stamp, reference_quat, locking=locking)

        control_diagnostics = {'phase': 'initialization', 'last_complete_tick': None}

        def send(target, position_gain=kp, damping_gain=kd, *, velocity_target=False):
            nonlocal last_command
            target = np.asarray(target)
            if target.shape != (29,) or not np.isfinite(target).all():
                raise ValueError('Native policy target must contain 29 finite values')
            if last_command is not None and time.monotonic() - last_command >= settings.bridge_watchdog_s:
                print('MIMIC_COMMAND_GAP_DIAGNOSTIC ' + json.dumps(dict(
                    gap_s=time.monotonic()-last_command,watchdog_s=settings.bridge_watchdog_s,
                    **control_diagnostics)),flush=True)
                raise TimeoutError('Native command gap reached the bridge watchdog; refusing to rearm latched control')
            # The native controller submits unmodified PD targets; these are not measured angles.
            write = io.write_velocity_command if velocity_target else io.write_command
            write(target, zero, zero, position_gain, damping_gain)
            last_command = time.monotonic()

        last_command = None
        try:
            deadline = time.monotonic() + 10.
            while True:
                try:
                    feedback = read()
                    fingers = hands.read() if hands else None
                    break
                except TimeoutError:
                    if time.monotonic() > deadline:
                        raise
                    io.write_command(zero, zero, zero, zero, np.full(29, 2.))
                    time.sleep(.02)
            if (not getattr(args, 'native_init_blend', False)
                    and np.max(np.abs(feedback['joint_pos'] - default)) > settings.init_max_joint_delta_rad):
                raise ValueError('Measured joints are too far from the native default pose for initialization')
            initial = feedback['joint_pos'].copy()
            initialization = TickSchedule(online.max_tick_lateness_s)
            for index in range(round(settings.init_blend_s * 50) + 1):
                _, lateness = initialization.wait(index)
                if lateness:
                    print('MIMIC_INIT_TIMING_RECOVERED: ' + json.dumps({'tick': index,
                          'lateness_s': lateness}), flush=True)
                read()
                alpha = min(index / (settings.init_blend_s * 50), 1.)
                alpha = alpha * alpha * (3 - 2 * alpha)
                send(initial + alpha * (default - initial))
            feedback = read()
            print('MIMIC_INIT_FEEDBACK ' + json.dumps({key: value.tolist()
                  for key, value in feedback.items()}), flush=True)
            yaw = Rotation.from_quat(feedback['root_quat_w'][[1, 2, 3, 0]]).as_euler('xyz')[2]
            hand_start_error = None
            if hands:
                try:
                    fingers = hands.read()
                except HandFaultRecovery.errors as error:
                    # Use the last validated startup snapshot for hand references
                    # only; the body is already powered and must keep its owner.
                    hand_start_error = error
            # Body-only references retain the model width; these slots never reach hardware.
            initial_hands = (np.r_[fingers[0, 0], fingers[1, 0]] if hands else
                             np.zeros(profile.hand_dim, np.float32) if body_only else None)
            controller = G1OnlineController(client, codec, profile, online, config['max_response_age_s'], yaw, initial_hands)
            session = (WbcLiveMode(controller, settings) if velocity is None else
                       VelocityMode(controller, settings, velocity, velocity_keyboard))
            hand_recovery = HandFaultRecovery()
            vla_diagnostics = VlaDiagnostics()
            task_sequence = TaskSequence.from_config(config)
            if task_sequence is not None:
                print_task_status(task_sequence.status('waiting_for_right'))
            if hand_start_error is not None:
                hand_recovery.trip(hand_start_error, 0., session, feedback, hands)
            mode_messages = {
                'locked': 'MIMIC_LOCKED: fixed standing targets; M enters WBC; arrows/D/A/H ignored; Q exits.',
                'entering': 'MIMIC_ENTERING_WBC: blending control targets; task keys ignored until MIMIC_WBC_READY.',
                'wbc': 'MIMIC_WBC_READY: D/Right starts; A/Left/H resets and pauses; M returns to locked standing; Q exits.',
                'settling': 'MIMIC_SETTLING: task paused; settling before fixed standing; task keys ignored.',
                'locking': 'MIMIC_LOCKING: blending to fixed standing targets; task keys ignored.',
                'recovering': 'MIMIC_RECOVERING: VLA paused; WBC returning gradually to reset; task keys ignored; Q exits.',
            }
            if velocity is not None:
                mode_messages.update({
                    'locked': 'MIMIC_LOCKED: fixed standing; M enters zero-speed velocity; task keys ignored; Q exits.',
                    'entering': 'MIMIC_ENTERING: blending control targets; movement/task keys ignored.',
                    'wbc': 'MIMIC_READY: M switches velocity/VLA; W/S forward/back, A/D strafe, Left/Right turn, Space stops; '
                           'VLA D/Right starts, A/Left/H resets; L locks; Q exits.',
                })
            if task_sequence is not None:
                right_key = (
                    'D/Right starts the sequence, switches directly between tasks, then resets after the last task. '
                    if task_sequence.switch_mode == 'continuous' else
                    'In VLA, D/Right completes the running task and starts reset; after reset, Right starts the next task. '
                )
                mode_messages['wbc'] = ('MIMIC_SEQUENCE_READY: ' +
                    ('M switches velocity/VLA; L locks; ' if velocity is not None else 'M locks; ') +
                    right_key + 'A/Left/H resets the same task; Q exits.')
            print(mode_messages[session.mode], flush=True)
            schedule = TickSchedule(online.max_tick_lateness_s)
            wall_started, tick = time.monotonic(), 0
            previous_timing = {}
            last_timing_notice = -math.inf
            while True:
                now = tick / 50
                actual, lateness = schedule.wait(tick)
                try:
                    previous_mode = session.mode
                    feedback = read(session=session, now=now)
                    if previous_mode != session.mode:
                        print(mode_messages[session.mode], flush=True)
                except (ValueError, TimeoutError):
                    print('MIMIC_FEEDBACK_FAULT ' + json.dumps({'tick': tick, 'mode': session.mode,
                        'vla_enabled': controller.enabled, 'accepted_chunks': controller.timeline.accepted,
                        'dropped_chunks': controller.dropped, 'previous_tick': previous_timing}), flush=True)
                    raise
                feedback_done = time.monotonic()
                velocity_input = velocity_keyboard is not None and session.mode == 'wbc' and not session.task_mode
                event = keyboard.poll()
                if velocity is not None and not velocity_input:
                    # A/D keep their original task actions and edge semantics outside velocity.
                    if isinstance(event, tuple):
                        event = task_actions.get(event[0], event[0]), event[1]
                    else:
                        event = task_actions.get(event, event)
                if isinstance(event, tuple):
                    action, kind = event
                    if not velocity_input or action not in {'forward', 'backward', 'left', 'right', 'strafe_left', 'strafe_right', 'halt'}:
                        event = action if kind == 'press' else None
                operator_event = None if event == 'terminal_alive' else event
                if velocity_input:
                    velocity_keyboard.probe_terminal(now)
                keyboard_done = time.monotonic()
                fingers = hand_recovery.read(hands, now, session, feedback) if hands else None
                event = hand_recovery.event(event)
                was_recovering = session.mode == 'recovering'
                if was_recovering:
                    session.observe_recovery(now, fresh.tilt_status, resume_blocked=hand_recovery.error is not None)
                    if event != 'stop':
                        event = None  # Never queue a task key across recovery completion.
                if lateness:
                    # A shifted clock invalidates in-flight VLA anchors. Keep the
                    # native WBC history and settle reference; never auto-resume.
                    if not was_recovering:
                        controller.pause(now)
                    if event == 'right' and not velocity_input:
                        event = None
                    if actual - last_timing_notice >= 1.:
                        print('MIMIC_TIMING_RECOVERED: VLA paused; WBC retained. D/Right resumes. ' +
                              json.dumps({'tick': tick, 'mode': session.mode, 'lateness_s': lateness,
                                          'reanchors': schedule.reanchors, 'previous_tick': previous_timing}), flush=True)
                        last_timing_notice = actual
                if args.seconds and actual - wall_started >= args.seconds:
                    session.stop(now)
                sequence_key = None
                if task_sequence is not None:
                    event, sequence_status = task_sequence.prepare_key(
                        event, controller, now, task_mode=session.task_mode and session.stopping is None,
                        config=config)
                    print_task_status(sequence_status)
                    if sequence_status is not None and sequence_status['event'] == 'completed':
                        keyboard.clear_pending()
                    if session.task_mode and session.stopping is None:
                        sequence_key = event
                observation = None
                camera_error = None
                try:
                    # Waiting/reset WBC does not consume images. Only build a VLA
                    # observation when a request can actually be submitted.
                    wants_observation = (session.task_mode and
                        ((event == 'right' and not controller.enabled) or controller.wants_observation(now)))
                    if session.task_mode and (controller.enabled or event == 'right'):
                        # Camera gaps must reset an executing chunk too, including
                        # while a reply is pending. This checks metadata only.
                        cameras.check_camera_freshness()
                    if wants_observation:
                        borrow = getattr(args, 'source_camera_jpeg', False)
                        head, stamp, pair = cameras.read_head_pair_snapshot(
                            borrow_images=borrow)
                        if time.monotonic() - stamp > online.camera_max_age_s:
                            raise TimeoutError('Selected head image is stale')
                        state_feedback = {'body_q_measured': feedback['joint_pos'],
                            'base_quat_measured': feedback['root_quat_w'], 'base_ang_vel': feedback['root_ang_vel_b']}
                        observation, _ = measured_observation(state_feedback, head, config['prompt'],
                            max(0., now - max(0., time.monotonic() - stamp)), borrow_head=borrow,
                            jpeg=pair['source_camera_jpeg_v1'] if args.compact_source_jpeg else None)
                        if profile.model_state_dim == 44:
                            from .observations import model_fields
                            observation.update(model_fields(state_feedback, profile, fingers if hands else None))
                        observation.update(pair)
                except TimeoutError as error:
                    camera_error = str(error)
                    if controller.enabled or event == 'right':
                        print('MIMIC_CAMERA_RESET: VLA paused; WBC retained; '
                              'M selects velocity; fresh images and Right resume. ' + camera_error, flush=True)
                    if controller.enabled:
                        controller.pause(now)
                    if event == 'right':
                        event = None  # Do not re-enable VLA in this failed camera tick.
                measured_hands = None
                if hands and event == 'mode' and session.mode in {'locked', 'wbc'}:
                    measured_hands = np.r_[fingers[0, 0], fingers[1, 0]]
                previous_mode = session.mode
                camera_done = time.monotonic()
                output = session.step(now, feedback, observation,
                                      feedback_stamp_s=now - max(0., time.monotonic() - fresh.stamp),
                                      event=event, measured_hands=measured_hands)
                if task_sequence is not None:
                    print_task_status(task_sequence.after_key(sequence_key, controller))
                elif config.get('operator_task') and session.task_mode and event in {'right', 'left', 'home'}:
                    print('G1_TASK_STATUS ' + json.dumps({**config['operator_task'], 'event': event,
                        'vla_enabled': controller.enabled, 'prompt': config['prompt']},
                        ensure_ascii=False), flush=True)
                session_done = time.monotonic()
                vla_diagnostics.report(now, operator_event, session, controller, observation,
                                       hand_error=hand_recovery.error, late=bool(lateness),
                                       camera_error=camera_error, observation_requested=wants_observation)
                policy_done = time.monotonic()
                control_diagnostics.update(phase='send',tick=tick,pending=controller.pending is not None,
                    accepted_chunks=controller.timeline.accepted,dropped_chunks=controller.dropped,
                    current_tick=dict(feedback_s=feedback_done-actual,keyboard_s=keyboard_done-feedback_done,
                        camera_s=camera_done-keyboard_done,policy_s=policy_done-camera_done,
                        session_step_s=session_done-camera_done,diagnostics_s=policy_done-session_done))
                send(output['joint_target'], output.get('kp', kp), output.get('kd', kd),
                     velocity_target=(velocity is not None and session.control_source == 'velocity'
                                      and session.mode in {'wbc', 'settling'}))
                if previous_mode != session.mode:
                    print(mode_messages[session.mode], flush=True)
                if hands:
                    hand_recovery.publish(hands, output['hand_target'], now, session, feedback)
                video.check()
                previous_timing = {'event': event, 'feedback_s': feedback_done - actual,
                    'keyboard_s': keyboard_done - feedback_done, 'camera_s': camera_done - keyboard_done,
                    'policy_s': policy_done - camera_done, 'session_step_s': session_done-camera_done,
                    'diagnostics_s': policy_done-session_done, 'send_s': time.monotonic() - policy_done}
                control_diagnostics['last_complete_tick'] = previous_timing
                if session.stopping is not None and now - session.stopping >= settings.stop_settle_s:
                    break
                tick += 1
            result.update(ticks=tick + 1, accepted_chunks=controller.timeline.accepted,
                          dropped_chunks=controller.dropped, model_error=controller.error, final_mode=session.mode,
                          timing_reanchors=schedule.reanchors)
            result['tilt_recoveries'] = session.recoveries - hand_recovery.recoveries
            result['hand_fault'] = hand_recovery.error
        except BaseException as error:
            print('MIMIC_SESSION_ERROR ' + json.dumps(dict(error_type=type(error).__name__,
                error=str(error),last_command_gap_s=None if last_command is None else time.monotonic()-last_command,
                **control_diagnostics)),flush=True)
            raise
        finally:
            # The bridge independently latches damping if this process stalls or disappears.
            for _ in range(5):
                io.write_command(zero, zero, zero, zero, np.full(29, 2.))
                time.sleep(.01)
            if hands:
                try:
                    hands.hold()
                except HandFaultRecovery.errors as error:
                    print('MIMIC_HAND_CLEANUP_UNAVAILABLE: ' + str(error), flush=True)
        # Stop the damped motor owner before potentially slow video finalization.
        bridge_stack.close()
        video.commit(0)
    return result
