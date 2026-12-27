"""Shared G1 observation transport and controller environment."""

import json
import math
import os
from pathlib import Path
import struct
import threading
import time

import numpy as np

from humaniom.serve.g1_contract import validate_observation
from .observations import CameraObservationUnavailable


def decode_head(message):
    """Decode the native 12-byte header and BGR stereo payload for the left RGB view."""
    if len(message) < 12:
        raise ValueError("Short native head-camera message")
    width, height, channels = struct.unpack("<iii", message[:12])
    if not (2 <= width <= 4096 and width % 2 == 0 and 1 <= height <= 2160 and channels in (3, 4)):
        raise ValueError("Invalid native stereo camera dimensions")
    if len(message) != 12 + width * height * channels:
        raise ValueError("Camera payload size mismatch")
    stereo = np.frombuffer(message, np.uint8, offset=12).reshape(height, width, channels)
    return stereo[:, :width // 2, :3][:, :, ::-1].copy()


def decode_head_views(message):
    """Keep both real eyes from the same native camera message and timestamp."""
    left = decode_head(message)
    width, height, channels = struct.unpack("<iii", message[:12])
    packed = np.frombuffer(message, np.uint8, offset=12).reshape(height, width, channels)
    return {"head": left, "head_right": packed[:, width // 2:, :3][:, :, ::-1].copy()}


def measured_observation(state, head, prompt, anchor, *, borrow_head=False, jpeg=None):
    """Map native MuJoCo/hardware29 + measured IMU to trained raw34."""
    from scipy.spatial.transform import Rotation
    body = np.asarray(state["body_q_measured"], np.float32)
    quat = np.asarray(state["base_quat_measured"], np.float64)
    omega = np.asarray(state["base_ang_vel"], np.float64)
    if body.shape != (29,) or quat.shape != (4,) or omega.shape != (3,) or not np.isfinite(np.r_[body, quat, omega]).all():
        raise ValueError("Invalid native measured state")
    if abs(np.linalg.norm(quat) - 1) > .01:
        raise ValueError("Measured quaternion is not normalized")
    rotation = Rotation.from_quat(quat[[1, 2, 3, 0]])
    roll, pitch, yaw = rotation.as_euler("xyz")
    if abs(math.cos(pitch)) < .2:
        raise ValueError("Base pitch is too close to the Euler singularity")
    # Body-frame gyro -> Euler yaw derivative, avoiding noisy frame differences.
    yaw_rate = (math.sin(roll) * omega[1] + math.cos(roll) * omega[2]) / math.cos(pitch)
    raw = np.zeros(34, np.float32)
    raw[:7], raw[8:15], raw[16:31] = body[15:22], body[22:29], body[:15]
    raw[31:] = [roll, pitch, yaw_rate]
    if jpeg is not None:
        if head is not None or not isinstance(prompt, str) or not prompt.strip() or not math.isfinite(anchor) or not np.isfinite(raw).all():
            raise ValueError("Invalid measured JPEG observation")
        return {"state": raw, "prompt": prompt, "anchor_s": anchor, "source_camera_jpeg_v1": jpeg}, float(yaw)
    return validate_observation({"state": raw, "head": head, "prompt": prompt, "anchor_s": anchor}, borrow_head=borrow_head), float(yaw)


class LiveObservations:
    """Receive-only IO on one thread. Receive time is not exposure time."""

    def __init__(self, camera_host, camera_port, state_port, prompt, camera_source="native-zmq", profile=None, *, geometry_head_pair=False, compact_source_jpeg=False):
        self.endpoints = (f"tcp://{camera_host}:{camera_port}", f"tcp://127.0.0.1:{state_port}")
        self.prompt = prompt
        self.lock = threading.Lock()
        self.head = self.state = self.error = None
        self.head_time = self.state_time = -math.inf
        self.state_index = -1
        self.stopping = threading.Event()
        self.camera_source = camera_source
        self.capture_time = -math.inf
        self.profile = profile
        self.geometry_head_pair = bool(geometry_head_pair)
        self.geometry_frame_ids = {}
        self.head_stereo_jpeg = None
        self.source_camera_jpeg = None
        self.compact_source_jpeg = compact_source_jpeg
        self.head_packet_index = 0
        self.images = {}
        self.image_stamps = {}
        self.hands = None

    def __enter__(self):
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()
        return self

    def _receive(self):
        import msgpack
        import zmq
        context = zmq.Context()
        sockets = []
        try:
            indexes = (0, 1)
            for index in indexes:
                endpoint, topic = self.endpoints[index], (b"", b"g1_debug")[index]
                socket = context.socket(zmq.SUB)
                socket.setsockopt(zmq.SUBSCRIBE, topic)
                socket.setsockopt(zmq.CONFLATE, 1)
                socket.setsockopt(zmq.MAXMSGSIZE, 40 * 1024 * 1024)
                socket.setsockopt(zmq.LINGER, 0)
                socket.connect(endpoint)
                sockets.append(socket)
            poller = zmq.Poller()
            for socket in sockets:
                poller.register(socket, zmq.POLLIN)
            while not self.stopping.is_set():
                events = dict(poller.poll(20))
                for index, socket in zip(indexes, sockets):
                    if socket not in events:
                        continue
                    message = socket.recv()
                    stamp = time.monotonic()
                    # Unpack multi-megabyte camera packets before taking the control tick's lock.
                    if index == 0 and self.camera_source == "ros":
                        from deployment.model_server.protocol import unpack
                        payload = unpack(message)
                        if self.compact_source_jpeg:
                            bundle, capture = payload['source_camera_jpeg_v1'], payload['capture_s']
                            frames = bundle['frames']
                            if set(frames) != set(self.profile.image_keys) or bundle['head_layout'] not in ('left','stereo-left'):
                                raise ValueError('Incomplete compact JPEG camera packet')
                            stamps = {key: float(frame['capture_s']) for key, frame in frames.items()}
                            if (stamps['head'] != capture or capture <= self.capture_time
                                    or not -.1 <= time.time() - capture <= .5
                                    or any(not math.isfinite(t) or abs(t-capture) > .1 for t in stamps.values())
                                    or any(not isinstance(f['data'],bytes) or not 0 < len(f['data']) <= 8*1024*1024
                                           for f in frames.values())):
                                raise ValueError('Invalid/stale compact camera packet')
                            with self.lock:
                                self.capture_time, self.head_time = capture, stamp
                                self.source_camera_jpeg, self.image_stamps = bundle, stamps
                            continue
                    with self.lock:
                        if index == 0:
                            if self.camera_source == "ros":
                                head = payload["head"]
                                capture = payload["capture_s"]
                                if (not isinstance(head, np.ndarray) or head.dtype != np.uint8
                                        or head.ndim != 3 or head.shape[2] != 3
                                        or not 1 <= head.shape[0] <= 2160 or not 1 <= head.shape[1] <= 4096
                                        or not math.isfinite(capture) or capture <= self.capture_time
                                        or not -.1 <= time.time() - capture <= .5):
                                    raise ValueError("ROS head bridge sent invalid/stale/repeated RGB")
                                self.head, self.capture_time = head, capture
                                self.images = {"head": head}
                                self.head_stereo_jpeg = None
                                self.source_camera_jpeg = payload.get('source_camera_jpeg_v1')
                                self.image_stamps = {"head": capture}
                                if self.profile is not None:
                                    for key in self.profile.image_keys[1:]:
                                        image = np.asarray(payload[key])
                                        image_stamp = float(payload[key + "_capture_s"])
                                        if (image.ndim != 3 or image.shape[2] != 3
                                                or image.dtype != np.uint8
                                                or not math.isfinite(image_stamp)
                                                or abs(image_stamp - capture) > .1):
                                            raise ValueError("Invalid wrist camera bridge payload")
                                        self.images[key] = image
                                        self.image_stamps[key] = image_stamp
                                if self.geometry_head_pair:
                                    self.geometry_frame_ids = {"left": repr(float(capture))}
                                    right = payload.get("head_right")
                                    right_stamp = payload.get("head_right_capture_s")
                                    if (isinstance(right, np.ndarray) and right.dtype == np.uint8
                                            and right.ndim == 3 and right.shape == head.shape
                                            and isinstance(right_stamp, (int, float)) and math.isfinite(right_stamp)):
                                        self.images["head_right"] = right
                                        self.image_stamps["head_right"] = float(right_stamp)
                                        self.geometry_frame_ids["right"] = repr(float(right_stamp))
                                        packet = payload.get("head_stereo_jpeg")
                                        if (right_stamp == capture and isinstance(packet, dict)
                                                and packet.get("capture_s") == capture
                                                and isinstance(packet.get("data"), bytes)):
                                            self.head_stereo_jpeg = dict(packet)
                            else:
                                self.head = decode_head(message)
                                if self.geometry_head_pair:
                                    self.images = decode_head_views(message)
                                    self.image_stamps = {key: time.time() for key in self.images}
                                    if self.geometry_head_pair:
                                        self.head_packet_index += 1
                                        identifier = "native-packed-message:" + str(self.head_packet_index)
                                        # The native header has no exposure timestamp.
                                        # This identity proves one received packed pair only.
                                        self.geometry_frame_ids = {"left": identifier, "right": identifier}
                            self.head_time = stamp
                        else:
                            state = msgpack.unpackb(message[len(b"g1_debug"):], raw=False)
                            sequence = state["index"]
                            if type(sequence) is not int or sequence <= self.state_index:
                                raise ValueError("Measured-state sequence did not advance")
                            self.state, self.state_index, self.state_time = state, sequence, stamp
        except BaseException as error:
            with self.lock:
                self.error = error
        finally:
            for socket in sockets:
                socket.close()
            context.term()

    def read(self):
        with self.lock:
            if self.error is not None:
                raise RuntimeError("Native observation receiver failed") from self.error
            now = time.monotonic()
            if self.state is None or now - self.state_time > .2:
                raise TimeoutError("Measured G1 state is missing/stale (>200ms)")
            if self.camera_source == "ros" and not -.1 <= time.time() - self.capture_time <= .5:
                raise CameraObservationUnavailable("ROS head source stamp is stale or clocks disagree")
            if self.head is None or now - self.head_time > .2:
                raise CameraObservationUnavailable("Head camera is missing/stale (>200ms)")
            if abs(self.head_time - self.state_time) > .1:
                raise CameraObservationUnavailable("Camera/state receive timestamps are misaligned (>100ms)")
            observation, yaw = measured_observation(self.state, self.head.copy(), self.prompt,
                                                     min(self.head_time, self.state_time))
            if self.profile is not None and self.profile.model_state_dim != 34:
                from .observations import model_fields
                hands = self.hands.read() if self.profile.hand_dim else None
                observation.update(model_fields(self.state, self.profile, hands))
                observation.update({key: value.copy() for key, value in self.images.items()})
                if any(not -.1 <= time.time() - stamp <= .5 for stamp in self.image_stamps.values()):
                    raise CameraObservationUnavailable("A required G1 camera source stamp is stale")
            if self.camera_source == 'ros':
                observation['image_capture_s'] = float(self.capture_time)
            return validate_observation(observation, self.profile), yaw

    def read_images(self):
        """Record camera frames without requiring an aligned model observation."""
        return self.read_camera_images()

    def read_camera_images(self):
        """All selected cameras, before body feedback or motor initialization."""
        with self.lock:
            self._check_camera_freshness()
            keys = self.profile.image_keys if self.profile else ("head",)
            if any(key not in self.images for key in keys):
                if keys == ("head",):
                    images = {"head": self.head}
                else:
                    raise TimeoutError("Required G1 wrist camera is missing")
            else:
                images = {key: self.images[key] for key in keys}
        return {key: frame.copy() for key, frame in images.items()}

    def read_state(self):
        """Keep planner/finished-session control independent of camera cadence."""
        with self.lock:
            if self.error is not None:
                raise RuntimeError("Native observation receiver failed") from self.error
            if self.state is None or time.monotonic() - self.state_time > .2:
                raise TimeoutError("Measured G1 state is missing/stale (>200ms)")
            head = self.head.copy() if self.head is not None else np.zeros((224, 224, 3), np.uint8)
            return measured_observation(self.state, head, self.prompt, self.state_time)

    def read_head(self):
        """Camera-only codec warmup before any native motor process exists."""
        return self.read_head_snapshot()[0]

    def read_native_state(self):
        """Copy the native body/IMU snapshot for posture recovery, without camera IO."""
        from types import SimpleNamespace
        with self.lock:
            if self.error is not None:
                raise RuntimeError('Native observation receiver failed') from self.error
            if self.state is None or time.monotonic() - self.state_time > .2:
                raise TimeoutError('Measured G1 state is missing/stale (>200ms)')
            state = self.state
            measured = SimpleNamespace(tick=state['index'],
                qpos=np.r_[np.zeros(3), state['base_quat_measured'], state['body_q_measured']],
                qvel=np.r_[np.zeros(3), state['base_ang_vel'], state['body_dq']])
            return measured, np.asarray(state['base_quat_target']).copy()

    def read_head_snapshot(self):
        """Return one image and its matching receive stamp under the same lock."""
        with self.lock:
            if self.error is not None:
                raise CameraObservationUnavailable("Camera receiver failed") from self.error
            if self.head is None or time.monotonic() - self.head_time > .2:
                raise TimeoutError("Head camera is missing/stale (>200ms)")
            if self.camera_source == "ros" and not -.1 <= time.time() - self.capture_time <= .5:
                raise TimeoutError("ROS head source stamp is stale or clocks disagree")
            return self.head.copy(), self.head_time

    def _check_camera_freshness(self):
        """Validate camera metadata while the caller owns the snapshot lock."""
        if self.error is not None:
            raise CameraObservationUnavailable("Camera receiver failed") from self.error
        if (self.head is None and self.source_camera_jpeg is None) or time.monotonic() - self.head_time > .2:
            # This timestamp belongs to the assembled camera packet. Keep source
            # ages in the raw log so a delayed bundle is not mistaken for proof
            # that the physical head camera stopped producing images.
            details = {'packet_receive_age_ms': round(1000 * (time.monotonic() - self.head_time), 1)}
            if self.camera_source == 'ros':
                wall = time.time()
                details['source_age_ms'] = {key: round(1000 * (wall - stamp), 1)
                                            for key, stamp in self.image_stamps.items()}
            raise CameraObservationUnavailable("Head camera is missing/stale (>200ms); " + json.dumps(details))
        if self.camera_source == "ros" and not -.1 <= time.time() - self.capture_time <= .5:
            raise CameraObservationUnavailable("ROS head source stamp is stale or clocks disagree")
        if self.profile is not None:
            for key in self.profile.image_keys[1:]:
                if key not in (self.image_stamps if self.compact_source_jpeg else self.images):
                    raise CameraObservationUnavailable('Required G1 wrist camera is missing')
                if not -.1 <= time.time() - self.image_stamps[key] <= .5:
                    raise CameraObservationUnavailable('Required G1 camera source stamp is stale')

    def check_camera_freshness(self):
        """Check every selected camera without copying images into the control tick."""
        with self.lock:
            self._check_camera_freshness()

    def read_head_pair_snapshot(self, *, borrow_images=False):
        """Snapshot one exposure. Published arrays are replaced, never modified by the receiver."""
        with self.lock:
            self._check_camera_freshness()
            extra = {}
            if self.compact_source_jpeg:
                if not borrow_images:
                    raise ValueError('Compressed-only camera requires a source JPEG inference consumer')
                extra.update(image_capture_s=self.capture_time, source_camera_jpeg_v1=self.source_camera_jpeg)
                return None, self.head_time, extra
            if self.profile is not None:
                for key in self.profile.image_keys[1:]:
                    extra[key] = self.images[key]
            if "head_right" in self.images:
                extra.update(head_right=self.images["head_right"],
                             geometry_frame_ids=self.geometry_frame_ids.copy())
                if self.head_stereo_jpeg is not None:
                    extra["head_stereo_jpeg"] = dict(self.head_stereo_jpeg)
            if self.camera_source == 'ros':
                extra['image_capture_s'] = float(self.capture_time)
                if self.source_camera_jpeg is not None:
                    extra['source_camera_jpeg_v1'] = self.source_camera_jpeg
            head, stamp = self.head, self.head_time
        if not borrow_images:
            head = head.copy()
            extra = {key: value.copy() if isinstance(value, np.ndarray) else value
                     for key, value in extra.items()}
        return head, stamp, extra

    def camera_ready(self):
        with self.lock:
            if self.error is not None:
                raise RuntimeError("Camera receiver failed") from self.error
            return self.head is not None and time.monotonic() - self.head_time <= .2

    def __exit__(self, *error):
        self.stopping.set()
        self.thread.join(2)
        if self.thread.is_alive():
            raise RuntimeError("Observation receiver did not stop")


def conflicting_controllers(process_root=Path("/proc")):
    """Conservative known-owner check, not discovery of every possible DDS writer."""
    found = []
    for process in process_root.glob("[0-9]*"):
        try:
            arguments = (process / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        names = {Path(value.decode(errors="replace")).name for value in arguments if value}
        native = "g1_deploy_onnx_ref" in names
        bridge = "gateway.py" in names and b"command" in arguments
        motion = bool(names & {"switch_to_ros.py", "deploy_g1.py", "g1_lowlevel_control",
                               "g1_controller", "run_vla_inference.py", "wbc_node", "g1_io_sidecar"})
        if native or bridge or motion:
            found.append(process.name)
    return found


def native_environment(gpu=None):
    """Keep camera ROS discovery/libraries out of the native Unitree DDS owner."""
    environment = os.environ.copy()
    prefixes = [Path(value) for value in environment.get("AMENT_PREFIX_PATH", "").split(os.pathsep)
                if value and Path(value).is_absolute()]
    libraries = [value for value in environment.get("LD_LIBRARY_PATH", "").split(os.pathsep)
                 if value and not any(Path(value).is_relative_to(prefix) for prefix in prefixes)]
    if libraries:
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(libraries)
    else:
        environment.pop("LD_LIBRARY_PATH", None)
    for name in ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY", "RMW_IMPLEMENTATION", "CYCLONEDDS_URI",
                 "AMENT_PREFIX_PATH"):
        environment.pop(name, None)
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = gpu
    return environment
