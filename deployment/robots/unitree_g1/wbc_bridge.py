"""Explicitly owned native SDK bridge with command and measured-state deadlines."""

import argparse
from dataclasses import replace
import math
import os
import signal
import time

import numpy as np


class CommandDeadline:
    """Reject queued/replayed commands and latch deadline violations until restart."""

    def __init__(self, timeout_s):
        if not math.isfinite(timeout_s) or not .02 <= timeout_s <= .2:
            raise ValueError('Bridge watchdog must be between 20 and 200ms')
        self.timeout_s = timeout_s
        self.sequence = 0
        self.last_command = None
        self.fault = False

    def accept(self, message, now):
        age = now - message.source_time_ns / 1e9
        arrays = [message.q_target, message.dq_target, message.tau_ff, message.kp, message.kd]
        valid = (not self.fault and message.sequence > self.sequence and 0 <= age <= self.timeout_s
                 and all(np.asarray(value).shape == (29,) and np.isfinite(value).all() for value in arrays)
                 and np.all(message.kp >= 0) and np.all(message.kd >= 0))
        if not valid:
            self.fault = True
            return False
        self.sequence, self.last_command = message.sequence, now
        return True

    def expired(self, now):
        if self.last_command is not None and now - self.last_command > self.timeout_s:
            self.fault = True
        return self.fault


def publish_state_snapshot(state, joint_count, publisher):
    """Serialize the DDS sample already read by the watchdog, without taking twice."""
    from sim2real.utils.common import LowStateMessage
    import zmq
    if state is None:
        return
    motors, imu = state.motor_state[:joint_count], state.imu_state
    message = LowStateMessage(
        quaternion=np.asarray(imu.quaternion, np.float32),
        gyroscope=np.asarray(imu.gyroscope, np.float32),
        joint_positions=np.asarray([motor.q for motor in motors], np.float32),
        joint_velocities=np.asarray([motor.dq for motor in motors], np.float32),
        joint_torques=np.asarray([motor.tau_est for motor in motors], np.float32),
        tick=int(state.tick))
    try:
        publisher.send(message.to_bytes(), flags=zmq.DONTWAIT)
    except zmq.Again:
        pass


def notify_bridge_ready():
    """Acknowledge completed construction to the owning controller, without SDK IO."""
    descriptor = os.environ.pop('G1_MIMIC_READY_FD', None)
    if descriptor is not None:
        descriptor = int(descriptor)
        try:
            os.write(descriptor, b'ready\n')
        finally:
            os.close(descriptor)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--nic', required=True)
    parser.add_argument('--state-port', type=int, required=True)
    parser.add_argument('--command-port', type=int, required=True)
    parser.add_argument('--watchdog', type=float, required=True)
    args = parser.parse_args(argv)
    owner = int(os.environ.get('G1_MIMIC_OWNER_PID', '-1'))
    if not args.execute or owner != os.getppid():
        raise RuntimeError('Native bridge requires an explicitly armed owning process')
    # No SDK import, DDS participant, or motion-service release exists before this guard.
    from .application import ROOT
    from .logos_imports import install
    install(os.environ.get('G1_MIMIC_BRIDGE_REPO', ROOT / 'third_party/logosdeploy'))
    from .native_io import VELOCITY_PREFIX
    from .sdk_bridge import RealBridge
    from sim2real.config.robots.g1 import G1_CFG
    from sim2real.utils.common import LowCmdMessage
    import zmq

    class GuardedBridge(RealBridge):
        def __init__(self):
            self.deadline = CommandDeadline(args.watchdog)
            self.last_tick, self.last_state_s = None, None
            self.fault_reported = False
            self.stop_requested = False
            self.velocity_until = None
            self.next_velocity_state = 0.
            super().__init__(replace(G1_CFG, low_state_bind_addr='127.0.0.1',
                low_state_port=args.state_port, low_cmd_host='127.0.0.1', low_cmd_port=args.command_port),
                rate_hz=200, interface=args.nic)

        def damping(self):
            for command in self.low_cmd.motor_cmd[:29]:
                command.q = command.dq = command.tau = command.kp = 0.
                command.kd = 2.
            self.low_cmd.crc = self.crc.Crc(self.low_cmd)
            self.low_cmd_unitree_pub.Write(self.low_cmd)

        def _step(self):
            if self.stop_requested:
                # Raise in the native run loop, never inside a DDS finalizer.
                raise KeyboardInterrupt
            now = time.monotonic()
            if os.getppid() != owner:
                self.damping()
                raise RuntimeError('Owning controller exited')
            state = self.low_state_unitree_sub.Read()
            if state is not None and int(state.tick) != self.last_tick:
                self.last_tick, self.last_state_s = int(state.tick), now
            if self.last_state_s is not None and now - self.last_state_s > args.watchdog:
                self.deadline.fault = True
            if self.velocity_until is not None and now >= self.velocity_until:
                self.deadline.fault = True
            latest = None
            while True:
                try:
                    payload = self.low_cmd_zmq_sub.recv(flags=zmq.DONTWAIT)
                except zmq.Again:
                    break
                try:
                    velocity = payload.startswith(VELOCITY_PREFIX)
                    message = LowCmdMessage.from_bytes(payload[len(VELOCITY_PREFIX):] if velocity else payload)
                    # A command can arrive after the loop-start timestamp.
                    if self.deadline.accept(message, time.monotonic()):
                        latest = message
                        self.velocity_until = (message.source_time_ns / 1e9 + min(.1, args.watchdog)
                                               if velocity else None)
                        self.dt = .002 if velocity else .005
                except Exception:
                    self.deadline.fault = True
            if self.velocity_until is not None and time.monotonic() >= self.velocity_until:
                self.deadline.fault = True
            if self.deadline.fault and not self.fault_reported:
                print('MIMIC_BRIDGE_FAULT: command or feedback deadline latched damping; '
                      f'sequence={self.deadline.sequence} last_command={self.deadline.last_command} '
                      f'last_state={self.last_state_s} now={time.monotonic()}', flush=True)
                self.fault_reported = True
            if (self.last_state_s is None or self.deadline.expired(now)
                    or latest is None and self.deadline.last_command is None):
                self.damping()
            elif latest is not None:
                for index, command in enumerate(self.low_cmd.motor_cmd[:29]):
                    command.q = float(latest.q_target[index])
                    command.dq = float(latest.dq_target[index])
                    command.tau = float(latest.tau_ff[index])
                    command.kp = float(latest.kp[index])
                    command.kd = float(latest.kd[index])
                self.low_cmd.crc = self.crc.Crc(self.low_cmd)
                self.low_cmd_unitree_pub.Write(self.low_cmd)
            elif self.velocity_until is not None:
                # The packet already contains the validated target and its CRC.
                self.low_cmd_unitree_pub.Write(self.low_cmd)
            # Keep the upstream binary state ABI and hardware ordering.
            if state is not None and (self.velocity_until is None or now >= self.next_velocity_state):
                self.next_velocity_state = now + .01
                publish_state_snapshot(state, len(self.robot_cfg.joint_names), self.low_state_zmq_pub)

    bridge = GuardedBridge()
    previous_interrupt = signal.signal(signal.SIGINT,
        lambda signum, frame: setattr(bridge, 'stop_requested', True))
    try:
        notify_bridge_ready()
        bridge.run()
    finally:
        for _ in range(10):
            bridge.damping()
            time.sleep(.005)
        bridge.low_state_zmq_pub.close(linger=0)
        bridge.low_cmd_zmq_sub.close(linger=0)
        signal.signal(signal.SIGINT, previous_interrupt)


if __name__ == '__main__':
    main()
