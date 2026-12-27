"""Receive-only G1 ROS observations; no publishers, native SDK or control RPC."""

import io
import math
import threading
import time

import numpy as np

from .live import measured_observation


JOINT_NAMES = tuple(
    f"{side}_{name}_joint"
    for side in ("left", "right")
    for name in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
) + ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") + tuple(
    f"{side}_{name}_joint"
    for side in ("left", "right")
    for name in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
)


def state_fields(message):
    """Validate physical ROS joint identities and reorder to hardware29 explicitly."""
    names = tuple(message.joint_names)
    if message.robot != "g1" or message.source_kind != "robot":
        raise ValueError("Shadow requires actual G1 robot feedback, not default/sim/reference")
    if len(names) != 29 or len(set(names)) != 29 or set(names) != set(JOINT_NAMES):
        raise ValueError("ROS joint names must match all reviewed G1 hardware29 joints")
    joints = np.asarray(message.joint_pos, np.float32)
    if joints.shape != (29,) or not np.isfinite(joints).all():
        raise ValueError("ROS measured joint positions must be finite29")
    order = [names.index(name) for name in JOINT_NAMES]
    result = {"body_q_measured": joints[order],
              "base_quat_measured": np.asarray(message.root_quat_wxyz, np.float64),
              "base_ang_vel": np.asarray(message.base_ang_vel_b, np.float64)}
    if hasattr(message, "joint_vel"):
        velocity = np.asarray(message.joint_vel, np.float32)
        if velocity.shape != (29,) or not np.isfinite(velocity).all():
            raise ValueError("ROS measured joint velocities must be finite29")
        result["body_dq"] = velocity[order]
    return result


def decode_image(message, layout):
    """Standard ROS JPEG is decoded as RGB; explicitly select the trained left eye."""
    from PIL import Image
    if "jpeg" not in message.format.lower() or not 0 < len(message.data) <= 8 * 1024 * 1024:
        raise ValueError("Expected a bounded standard JPEG compressed image")
    with Image.open(io.BytesIO(bytes(message.data))) as source:
        if not 1 <= source.width <= 4096 or not 1 <= source.height <= 2160:
            raise ValueError("Unexpected head image dimensions")
        image = np.asarray(source.convert("RGB"))
    if layout == "stereo-left":
        if image.shape[1] % 2:
            raise ValueError("Stereo head image must have even width")
        image = image[:, :image.shape[1] // 2]
    elif layout not in ("left", "stereo"):
        raise ValueError("Head layout must be explicitly left, stereo-left or stereo")
    return image.copy()


def source_stamp(message):
    stamp = message.header.stamp
    value = float(stamp.sec) + float(stamp.nanosec) * 1e-9
    if not math.isfinite(value) or value <= 0:
        raise ValueError("ROS source stamp must be positive")
    return value


class RosObservations:
    """Two subscriptions on an existing workstation ROS domain, never a DDS writer.

    Unix stamps are source software capture/read times, not sensor exposure clocks.
    Local receive age, source age, advancing identities and relative stamps are
    checked; this does not certify camera/IMU hardware synchronization.
    """

    def __init__(self, state_topic, image_topic, layout, prompt, *, source_jpeg_only=False):
        self.source_jpeg_only = source_jpeg_only
        self.state_topic, self.image_topic = state_topic, image_topic
        self.layout, self.prompt = layout, prompt
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.error = self.state = self.image = self.source_jpeg = None
        self.received = {"state": -math.inf, "image": -math.inf}
        self.stamps = {"state": -math.inf, "image": -math.inf}
        self.counts = {"state": 0, "image": 0}
        self.identity = None

    def accept_state(self, message, now=None):
        fields = state_fields(message)
        identity = (str(message.stream_id), int(message.sequence), int(message.source_tick))
        stamp = source_stamp(message)
        if not identity[0]:
            raise ValueError("Missing physical feedback stream identity")
        with self.lock:
            if self.identity is not None and (identity[0] != self.identity[0]
                    or identity[1] <= self.identity[1] or identity[2] <= self.identity[2]):
                raise ValueError("Physical feedback stream changed or stopped advancing")
            self.state, self.identity = fields, identity
            self.received["state"] = time.monotonic() if now is None else now
            self.stamps["state"] = stamp
            self.counts["state"] += 1

    def accept_image(self, message, now=None):
        stamp = source_stamp(message)
        if self.source_jpeg_only:
            # Pixels are decoded from these very bytes on the workstation.
            from PIL import Image
            if "jpeg" not in message.format.lower() or not 0 < len(message.data) <= 8 * 1024 * 1024:
                raise ValueError("Expected a bounded ROS JPEG")
            jpeg = bytes(message.data)
            with Image.open(io.BytesIO(jpeg)) as header:
                if (header.format != "JPEG" or not 1 <= header.width <= 4096 or not 1 <= header.height <= 2160
                        or self.layout == "stereo-left" and header.width % 2):
                    raise ValueError("Invalid ROS JPEG dimensions or format")
            image = None
        else:
            image = decode_image(message, self.layout)
            image.flags.writeable = False
            jpeg = bytes(message.data)
        with self.lock:
            if stamp <= self.stamps["image"]:
                raise ValueError("Head image source stamp did not advance")
            self.image = image
            self.source_jpeg = jpeg
            self.received["image"] = time.monotonic() if now is None else now
            self.stamps["image"] = stamp
            self.counts["image"] += 1

    def read(self, now=None, wall=None):
        now = time.monotonic() if now is None else now
        wall = time.time() if wall is None else wall
        with self.lock:
            if self.error:
                raise RuntimeError(f"Read-only ROS observation failed: {self.error}")
            if self.state is None or self.image is None or now - min(self.received.values()) > .2:
                raise TimeoutError("Physical state/head camera missing or receive age exceeds200ms")
            if any(not -.1 <= wall - stamp <= .5 for stamp in self.stamps.values()):
                raise TimeoutError("Source software capture/read stamp is stale or clocks disagree")
            if abs(self.stamps["image"] - self.stamps["state"]) > .1:
                raise TimeoutError("Physical image/state source stamps differ by more than100ms")
            return measured_observation(self.state, self.image.copy(), self.prompt, min(self.received.values()))

    def wait_ready(self, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                return self.read()
            except TimeoutError:
                time.sleep(.02)
        return self.read()

    def camera_snapshot(self, now=None, wall=None):
        """Return fresh RGB and receive time for the G1 client.

        With state_topic=None this object subscribes to the image only. Physical
        control must still use measured state from the native bridge.
        """
        image, received, _, _ = self.camera_packet(now, wall)
        return image.copy(), received

    def camera_packet(self, now=None, wall=None):
        """Return one immutable RGB frame and its matching metadata atomically.

        Only the image-only bridge borrows these references for serialization;
        consumers needing a writable image keep using camera_snapshot().
        """
        now = time.monotonic() if now is None else now
        wall = time.time() if wall is None else wall
        with self.lock:
            if self.error:
                raise RuntimeError(f"ROS head camera failed: {self.error}")
            if self.source_jpeg is None or now - self.received["image"] > .2:
                raise TimeoutError("ROS head camera missing/stale (>200ms)")
            if not -.1 <= wall - self.stamps["image"] <= .5:
                raise TimeoutError("ROS head source stamp is stale or clocks disagree")
            return (self.image, self.received["image"], self.stamps["image"],
                    self.source_jpeg)

    def _run(self):
        context = node = executor = None
        try:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from rclpy.qos import qos_profile_sensor_data, QoSProfile
            from sensor_msgs.msg import CompressedImage
            context = Context()
            rclpy.init(context=context)
            node = Node("humaniom_g1_readonly_observations", context=context)
            executor = SingleThreadedExecutor(context=context)
            executor.add_node(node)

            def receive(callback):
                def wrapped(message):
                    try:
                        callback(message)
                    except Exception as error:
                        with self.lock:
                            self.error = str(error)
                return wrapped

            if self.state_topic is not None:
                from robot_policy_deploy_msgs.msg import RobotState
                node.create_subscription(RobotState, self.state_topic, receive(self.accept_state), qos_profile_sensor_data)
            # Image consumers require the latest exposure. Five queued JPEGs
            # can preserve ~167ms of backlog at 30Hz when decoding is delayed.
            # Keep the sensor reliability/durability; do not alter state QoS.
            image_qos = QoSProfile(history=qos_profile_sensor_data.history, depth=1,
                reliability=qos_profile_sensor_data.reliability,
                durability=qos_profile_sensor_data.durability)
            node.create_subscription(CompressedImage, self.image_topic, receive(self.accept_image), image_qos)
            while not self.stop.is_set() and context.ok():
                executor.spin_once(timeout_sec=.05)
        except Exception as error:
            with self.lock:
                self.error = str(error)
        finally:
            if executor is not None:
                executor.shutdown(timeout_sec=1)
            if node is not None:
                node.destroy_node()
            if context is not None and context.ok():
                context.shutdown()

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, name="g1-ros-readonly", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exception):
        self.stop.set()
        self.thread.join(3)
        if self.thread.is_alive():
            raise RuntimeError("Read-only ROS receiver failed to close")
