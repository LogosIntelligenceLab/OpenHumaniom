"""Owned image-only ROS bridge, isolated from the native motor-control process."""

from contextlib import contextmanager, ExitStack
import os
import subprocess
import time


def geometry_pair_capture(metadata, profile):
    """Opt in only for a checkpoint-declared auxiliary head pair."""
    capability = metadata.get("geometry_input")
    if capability is None:
        return False
    if (not isinstance(capability, dict)
            or capability.get("schema") != "humaniom.stereo_geometry_runtime.v1"
            or capability.get("mode") != "points"
            or capability.get("policy_rgb") != "head_left"
            or capability.get("cameras") != ["head", "head_right"]
            or capability.get("metric_scale_known") is not False
            or capability.get("teacher_warmed_up") is not True
            or profile.image_keys[:1] != ("head",)
            or not set(profile.image_keys[1:]).issubset({"wrist_l", "wrist_r"})):
        raise ValueError("Unsupported auxiliary head-pair capability")
    return True


def camera_worker(args):
    """Publish validated selected RGB images on loopback; no robot command topic."""
    import zmq
    from deployment.model_server.protocol import pack
    from .ros_observations import RosObservations
    from humaniom.serve.g1_contract import PROFILES
    pass_jpeg = os.environ.get('HUMANIOM_G1_SOURCE_CAMERA_JPEG') == '1'
    compact = os.environ.get('HUMANIOM_G1_COMPACT_SOURCE_JPEG') == '1'
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.LINGER, 0)
    publisher.setsockopt(zmq.SNDHWM, 1)
    try:
        publisher.bind(f"tcp://127.0.0.1:{args.camera_port}")
        with ExitStack() as stack:
            pair_capture = bool(getattr(args, "geometry_head_pair", False))
            topics = {"head": (args.image_topic, "stereo" if pair_capture else args.head_layout)}
            profile = PROFILES[args.backend]
            if "head_right" in profile.image_keys and args.head_layout != "stereo":
                raise ValueError("This task requires both physical eyes: --head-layout stereo")
            for key, topic in (("wrist_l", args.left_wrist_topic), ("wrist_r", args.right_wrist_topic)):
                if key in profile.image_keys:
                    topics[key] = (topic, "left")
            source_options = {'source_jpeg_only': True} if compact else {}
            cameras = {key: stack.enter_context(RosObservations(None, topic, layout, "", **source_options))
                       for key, (topic, layout) in topics.items()}
            previous = -float("inf")
            while True:
                try:
                    head, _, stamp, jpeg = cameras['head'].camera_packet()
                    if stamp == previous:
                        time.sleep(.005)
                        continue
                    payload = {'head': head, 'head_capture_s': stamp}
                    stamps = [stamp]
                    if pass_jpeg:
                        jpeg_bundle = {'head_layout': args.head_layout,
                                       'frames': {'head': {'data': jpeg, 'capture_s': stamp}}}
                    if pair_capture:
                        payload['head_stereo_jpeg'] = {'data': jpeg, 'capture_s': stamp}
                    for key, source in cameras.items():
                        if key == 'head':
                            continue
                        image, _, capture, jpeg_data = source.camera_packet()
                        if pass_jpeg:
                            jpeg_bundle['frames'][key] = {'data': jpeg_data, 'capture_s': capture}
                        payload[key], payload[key + '_capture_s'] = image, capture
                        stamps.append(capture)
                    if max(stamps) - min(stamps) > .1:
                        raise TimeoutError("G1 camera source stamps differ by more than100ms")
                    if pass_jpeg:
                        payload['source_camera_jpeg_v1'] = jpeg_bundle
                    if pair_capture or "head_right" in profile.image_keys:
                        stereo = payload["head"]
                        if stereo.shape[1] % 2:
                            raise ValueError("Packed stereo image width must be even")
                        middle = stereo.shape[1] // 2
                        payload["head"], payload["head_right"] = stereo[:, :middle].copy(), stereo[:, middle:].copy()
                        payload["head_right_capture_s"] = payload["head_capture_s"]
                except TimeoutError:
                    # Do not republish stale images or abandon a recoverable camera.
                    # Consumers pause inference on their existing freshness deadline.
                    time.sleep(.005)
                    continue
                # The callback replaces immutable arrays. pack() takes the sole
                # serialized copy, only for a new, aligned head packet.
                stamp = payload["head_capture_s"]
                if stamp != previous:
                    if compact:
                        # The workstation validates and decodes the original JPEGs for inference.
                        payload = {'source_camera_jpeg_v1': payload['source_camera_jpeg_v1']}
                    publisher.send(pack({**payload, "capture_s": stamp}), zmq.NOBLOCK)
                    previous = stamp
                time.sleep(.005)
    finally:
        publisher.close()
        context.term()


@contextmanager
def owned_ros_camera(args):
    """No bridge for native ZMQ. Only terminate the camera child we created."""
    if args.camera_source != "ros":
        yield None
        return
    from .application import ROOT, absolute, task_arguments
    environment = os.environ.copy()
    environment.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    command = [str(absolute(args.camera_python)), "-B", "-m", "deployment", "g1", "_camera",
               args.backend, "--head-layout", args.head_layout, "--image-topic", args.image_topic,
               "--camera-port", str(args.camera_port), "--left-wrist-topic", args.left_wrist_topic,
               "--right-wrist-topic", args.right_wrist_topic]
    if getattr(args, 'source_camera_jpeg', False):
        environment['HUMANIOM_G1_SOURCE_CAMERA_JPEG'] = '1'
    if getattr(args, 'compact_source_jpeg', False):
        environment['HUMANIOM_G1_COMPACT_SOURCE_JPEG'] = '1'
    if getattr(args, "geometry_head_pair", False):
        command += ["--geometry-head-pair"]
    command += task_arguments(args)
    command += ['--config', str(absolute(args.config))]
    for override in args.set:
        command += ['--set', override]
    process = subprocess.Popen(command, cwd=ROOT, env=environment, start_new_session=True)
    try:
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(3)
