"""Revo2 ROS transport in canonical joint order and radians."""

import importlib
import threading
import time

import numpy as np

from humaniom.contracts.unitree_g1_joints import REVO2_JOINT_NAMES
from .ros_observations import source_stamp


HAND_FEEDBACK_MAX_AGE_S = .5


# Training Revo2 geometry intersected with the onboard measured motor ranges:
# SDK 60/89/81/81/81/81 degrees, XML thumb opposition upper bound 1.5184 rad.
POSITION_HIGH = np.tile(np.array([np.deg2rad(60), 1.5184,
                                  *([np.deg2rad(81)] * 4)], np.float32), 2)
MOTOR_POSITION_HIGH = np.tile(np.deg2rad(np.array([60, 89, 81, 81, 81, 81], np.float32)), 2)


def physical_target(values):
    """Project regression onto actual actuator travel, without speed scaling."""
    values = np.asarray(values, np.float32)
    if values.shape != (12,) or not np.isfinite(values).all():
        raise ValueError("Revo2 target must contain twelve finite joint radians")
    return np.clip(values, 0, POSITION_HIGH)


HAND_TRANSPORTS = {
    "rpd": ("robot_policy_deploy_msgs", "/g1/robot_policy_deploy/hand/{name}"),
    "sim2real": ("sim2real_msgs", "/hand/{side}"),
    "logoscpp": ("robot_interfaces", "/hand/{side}"),
}


def hand_topic(transport, side):
    """Return the configured hand topic without contacting ROS."""
    _, template = HAND_TRANSPORTS[transport]
    return template.format(name=("left_hand", "right_hand")[side], side=("left", "right")[side])


def hand_messages(transport):
    package, _ = HAND_TRANSPORTS[transport]
    return importlib.import_module(package + ".msg")


class Revo2:
    """Receive physical hand feedback; publish only explicit current policy rows."""

    def __init__(self, actuate=False, transport="rpd"):
        if transport not in HAND_TRANSPORTS:
            raise ValueError("Select the reviewed rpd or sim2real hand transport")
        self.transport = transport
        self.actuate = actuate
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.states = {}
        self.error = None
        self.publishers = {}

    def accept(self, side, message):
        names = REVO2_JOINT_NAMES[side * 6:(side + 1) * 6]
        q, dq = np.asarray(message.joint_pos, np.float32), np.asarray(message.joint_vel, np.float32)
        identity = (str(message.stream_id), int(message.sequence), int(message.source_monotonic_ns))
        stamp = source_stamp(message)
        if (message.robot != "g1" or message.source_kind != "robot"
                or message.name != ("left_hand", "right_hand")[side]
                or tuple(message.joint_names) != names
                or q.shape != (6,) or dq.shape != (6,) or not np.isfinite(np.r_[q, dq]).all()
                or not identity[0] or identity[2] <= 0):
            raise ValueError("Invalid measured canonical Revo2 feedback")
        with self.lock:
            previous = self.states.get(side)
            if previous and (identity[0] != previous[2][0] or identity[1] <= previous[2][1]
                             or identity[2] <= previous[2][2] or stamp <= previous[3]):
                raise ValueError("Revo2 feedback identity/stamp stopped advancing")
            self.states[side] = (q.copy(), dq.copy(), identity, stamp, time.monotonic())

    def read(self):
        with self.lock:
            if self.error is not None:
                raise RuntimeError("Revo2 ROS receiver failed") from self.error
            if len(self.states) != 2:
                raise TimeoutError("Both measured Revo2 hands are required")
            result = []
            for side in (0, 1):
                q, dq, _, stamp, received = self.states[side]
                receive_age, source_age = time.monotonic() - received, time.time() - stamp
                if receive_age > HAND_FEEDBACK_MAX_AGE_S or not -.1 <= source_age <= HAND_FEEDBACK_MAX_AGE_S:
                    raise TimeoutError(f"Measured Revo2 feedback is stale: {('left', 'right')[side]} "
                                       f"receive_age={receive_age:.3f}s source_age={source_age:.3f}s "
                                       f"limit={HAND_FEEDBACK_MAX_AGE_S:.3f}s")
                result.append((q.copy(), dq.copy()))
            return result

    def publish(self, values):
        """No queue/replay: mode changes and reset send no new hand targets."""
        if values is None:
            return
        self._dispatch(physical_target(values))

    def hold(self):
        measured = self.read()
        values = np.r_[measured[0][0], measured[1][0]]
        self._dispatch(np.clip(values, 0, MOTOR_POSITION_HIGH))

    def _dispatch(self, values):
        if not self.actuate:
            raise RuntimeError("Receive-only Revo2 transport cannot publish")
        self.read()
        HandCommand = hand_messages(self.transport).HandCommand
        stamp = time.time_ns()
        for side in (0, 1):
            command = HandCommand()
            command.header.stamp.sec, command.header.stamp.nanosec = divmod(stamp, 10**9)
            command.joint_names = list(REVO2_JOINT_NAMES[side * 6:(side + 1) * 6])
            command.joint_pos = values[side * 6:(side + 1) * 6].tolist()
            self.publishers[side].publish(command)

    def _run(self):
        context = node = executor = None
        try:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from rclpy.qos import qos_profile_sensor_data
            messages = hand_messages(self.transport)
            context = Context()
            rclpy.init(context=context)
            node = Node("humaniom_g1_revo2", context=context)
            executor = SingleThreadedExecutor(context=context)
            executor.add_node(node)
            for side, name in enumerate(("left_hand", "right_hand")):
                topic = hand_topic(self.transport, side)
                node.create_subscription(messages.HandState, topic + "/state",
                                         lambda message, side=side: self.accept(side, message),
                                         qos_profile_sensor_data)
                if self.actuate:
                    self.publishers[side] = node.create_publisher(messages.HandCommand, topic + "/command", 1)
            while not self.stop.is_set() and context.ok():
                executor.spin_once(timeout_sec=.02)
        except BaseException as error:
            with self.lock:
                self.error = error
        finally:
            if executor is not None:
                executor.shutdown(timeout_sec=1)
            if node is not None:
                node.destroy_node()
            if context is not None and context.ok():
                context.shutdown()

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *error):
        self.stop.set()
        self.thread.join(2)
        if self.thread.is_alive():
            raise RuntimeError("Revo2 receiver did not stop")
