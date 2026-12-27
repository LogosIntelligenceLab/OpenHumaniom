"""G1 humaniom inference and explicitly gated LogosDeploy v1.3 launch."""

import argparse
import glob
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from humaniom.config.structured import REPO_ROOT
from humaniom.serve.g1_contract import BACKEND, PROFILES, warmup_observation

ROOT = REPO_ROOT


def absolute(path):
    value = Path(path)
    value = value.absolute() if value.is_absolute() else ROOT / value
    return value


def same_python_environment(python):
    """Recognize a selected venv through an alias without conflating venvs."""
    python = Path(python).absolute()
    if Path(sys.executable).absolute() == python:
        return True
    environment = python.parent.parent
    return ((environment / 'pyvenv.cfg').is_file() and python.is_file()
            and environment.resolve() == Path(sys.prefix).resolve())


def client_environment(paths, gpu):
    """Retain explicitly sourced camera/hand libraries in the client only."""
    environment = worker_environment(paths, gpu)
    entries = [*environment['PYTHONPATH'].split(os.pathsep),
               *os.environ.get('PYTHONPATH', '').split(os.pathsep)]
    environment['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(p for p in entries if p))
    return environment


def task_arguments(args):
    """Propagate explicit task/checkpoint selection across isolated environments."""
    extra = ["--wbc", args.wbc]
    if getattr(args, "checkpoint", None):
        extra += ["--checkpoint", str(absolute(args.checkpoint))]
    if getattr(args, "client_contract", None):
        extra += ["--client-contract", args.client_contract]
    return extra


def resolve_checkpoint(spec):
    checkpoint = spec.get("checkpoint")
    if not isinstance(checkpoint, (str, os.PathLike)) or not str(checkpoint).strip():
        raise ValueError("Select an explicit humaniom checkpoint")
    matches = [Path(p).resolve() for p in glob.glob(str(absolute(checkpoint)))]
    if len(matches) != 1 or not matches[0].is_dir():
        raise ValueError(f"Expected one explicit final checkpoint, got {matches}")
    selected = matches[0]
    if not ((selected / "model.safetensors").is_file()
            or (selected / "model.safetensors.index.json").is_file()):
        raise FileNotFoundError(f"Final native weights are missing: {selected}")
    return selected


def worker_environment(source_paths, gpu):
    env = os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join([str(ROOT)] + [str(absolute(p)) for p in source_paths]),
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES=gpu,
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false",
               NO_ALBUMENTATIONS_UPDATE="1")
    return env


def checkpoint_weight_memory_mib(checkpoint):
    """Read the canonical tensor header for the native BF16 weight allocation floor.

    This excludes activations/workspaces: actual CUDA load and model warmup must
    still succeed before any hardware owner is started.
    """
    path = Path(checkpoint) / 'model.safetensors'
    with path.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        if not 0 < size < path.stat().st_size - 8:
            raise ValueError('Invalid canonical safetensors header')
        header = json.loads(stream.read(size))
    total = 0
    for name, tensor in header.items():
        if name == '__metadata__':
            continue
        if tensor['dtype'] in {'BF16', 'F16', 'F32', 'F64'}:
            total += math.prod(tensor['shape']) * 2
        else:
            total += tensor['data_offsets'][1] - tensor['data_offsets'][0]
    if total <= 0:
        raise ValueError('The checkpoint has no tensor payload')
    return total / (1024 * 1024)


def require_idle_gpus(gpu="0", *, allow_shared=False, minimum_free_mib=40000):
    """Check the explicitly selected inference GPU, without claiming other GPUs."""
    if re.fullmatch(r"[0-9]+", str(gpu)) is None:
        raise ValueError("Select exactly one numeric physical GPU")
    if type(allow_shared) is not bool or not math.isfinite(minimum_free_mib) or minimum_free_mib <= 0:
        raise ValueError("GPU sharing requires an explicit positive memory budget")
    for attempt in range(2):
        rows = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu}", "--query-gpu=name,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True).strip().splitlines()
        if len(rows) != 1:
            raise RuntimeError("The selected physical GPU is unavailable")
        for row in rows:
            name, free, utilization = [value.strip() for value in row.split(",")]
            # Desktop graphics can use this device without a compute workload.
            # Check model headroom and compute ownership independently below.
            if (not allow_shared and "RTX PRO 5000" not in name) or float(free) < minimum_free_mib:
                raise RuntimeError(f"Selected inference GPU needs at least {minimum_free_mib:g} MiB free")
        if allow_shared:
            return
        processes = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if processes:
            raise RuntimeError("An existing GPU compute process is present")
        # Also reject a training process which may not have allocated CUDA yet.
        for process in Path("/proc").glob("[0-9]*"):
            try:
                command = (process / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
            if re.search(r"(?:^|/|\s)(?:torchrun|train_pytorch\.py|finetune\.py|train\.py)(?:\s|$)", command):
                raise RuntimeError(f"Training may be initializing (PID {process.name}); refusing to start inference")
        if attempt == 0:
            time.sleep(10)


def native_worker(args, config):
    from humaniom.serve.loaders.g1_native import load
    spec = config["models"][args.backend]
    checkpoint = resolve_checkpoint(spec)
    with np.load(args.input, allow_pickle=False) as data:
        obs = {key: data[key] for key in data.files}
        obs.update(prompt=str(data["prompt"]), anchor_s=float(data["anchor_s"]))
    started = time.perf_counter()
    policy = load(args.backend, checkpoint, args.device, spec)
    loaded_s = time.perf_counter() - started
    started = time.perf_counter()
    first = policy.predict(obs)
    first_s = time.perf_counter() - started
    started = time.perf_counter()
    first = policy.predict(obs)
    warm_s = time.perf_counter() - started
    arrays = {"actions": first}
    timings = [warm_s]
    rtc_cold_s = None
    prefix_error = None
    metadata = {"backend": args.backend, "checkpoint": str(checkpoint), "load_s": loaded_s,
                "cold_inference_s": first_s, "denoise_steps": spec["denoise_steps"],
                "inference_s": timings, "native_rtc_replan_tested": rtc_cold_s is not None,
                "rtc_cold_inference_s": rtc_cold_s,
                "rtc_trained": spec["rtc_trained"], "motion": False}
    metadata["rtc_prefix_max_abs_error"] = prefix_error
    if getattr(policy, "acceleration", None) is not None:
        metadata["acceleration"] = policy.acceleration.status()
    if policy.profile.hand_dim:
        from humaniom.contracts.unitree_g1_joints import REVO2_JOINT_NAMES
        hand_values = first[:, policy.profile.body_dimension:]
        metadata["hand_output_range_rad"] = [float(hand_values.min()), float(hand_values.max())]
        metadata["hand_joint_names"] = list(REVO2_JOINT_NAMES)
    np.savez_compressed(args.output, **arrays, metadata=np.array(json.dumps(metadata)))
    print(json.dumps(metadata), flush=True)


def model_server(args, config):
    """Start the loopback policy service without a controller or hardware process."""
    spec = config["models"][args.backend]
    if args.mode == "server":
        if args.device.startswith("cuda"):
            shared = spec.get('allow_shared_gpu', False)
            requirement = checkpoint_weight_memory_mib(resolve_checkpoint(spec)) if shared else 40000
            require_idle_gpus(args.gpu, allow_shared=shared, minimum_free_mib=requirement)
        command = [str(absolute(spec["python"])), "-B", "-m", "deployment", "g1", "_server",
                   args.backend, "--config", str(absolute(args.config)), "--device", args.device,
                   "--port", str(args.port)]
        command += task_arguments(args)
        if getattr(args, "publish_client_identity", False):
            command.append("--publish-client-identity")
        for item in args.set:
            command += ["--set", item]
        os.chdir(absolute(spec["repo"]))
        os.execve(command[0], command, worker_environment(spec["source_paths"], args.gpu))
    from deployment.model_server.native_service import serve_native
    from humaniom.serve.loaders.g1_native import load
    profile = PROFILES[args.backend]
    checkpoint = resolve_checkpoint(spec)
    prompts = [config["prompt"]]
    sequence = config.get("task_sequence")
    if (sequence is not None
            and args.backend == BACKEND
            and spec.get("acceleration") in {"compiled_full5_vae_flex", "compiled_sampler_vae_flex"}):
        prompts.extend(task["prompt"] for task in sequence["tasks"])
        prompts = list(dict.fromkeys(prompts))
        spec = {**spec, "reasoner_graph_shapes": len(prompts)}
    policy = load(args.backend, checkpoint, args.device, spec)
    stereo_geometry = getattr(policy, "stereo_geometry", None)
    if stereo_geometry is not None:
        stereo_geometry.warmup()
    # Capture each configured shape before READY using discarded observations.
    # Both the first request and RTC requests must be warm before motor IO.
    prefix_steps = config.get('online', {}).get('rtc_prefix_steps', 0)
    for prompt in prompts:
        warmup = warmup_observation(profile, prompt,
                                    image_geometry=getattr(policy, "image_geometry", None))
        warm_actions = policy.predict(warmup)
        if prefix_steps:
            policy.predict(warmup, {'prefix': warm_actions[:prefix_steps].copy()})
    policy.reset()
    metadata = {"protocol": "g1_native_v2", "backend": args.backend, "checkpoint": str(checkpoint),
                "state_layout": "unitree_g1_wbc_34", "action_kind": profile.kind,
                "horizon": profile.horizon, "action_dim": profile.dimension, "action_fps": profile.fps,
                "rtc_trained": spec["rtc_trained"], "rtc_replan": bool(prefix_steps),
                "hardware_io": False}
    if stereo_geometry is not None:
        metadata["geometry_input"] = stereo_geometry.input_metadata()
    if (config.get('image_transport') == 'board_half_pad' and config.get('source_camera_jpeg') is True
            and getattr(policy, 'image_geometry', None) is not None):
        metadata['source_camera_jpeg_v1'] = True
    if prefix_steps:
        metadata['rtc_support'] = policy.rtc_support
        metadata['rtc_prefix_steps'] = prefix_steps
    if config.get('image_wire_encoding') is not None:
        metadata['image_wire_encoding'] = config['image_wire_encoding']
    if "wbc" in spec:
        metadata["wbc"] = spec["wbc"]
    if getattr(policy, "acceleration", None) is not None:
        metadata["acceleration"] = policy.acceleration.status()
    if getattr(args, "publish_client_identity", False):
        from .remote import identity
        metadata["identity"] = identity(args.backend, checkpoint, profile, config)
    serve_native(policy, metadata, "127.0.0.1", args.port)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "remote-check", "remote-replay", "launch", "server", "_camera", "_hands", "_server", "_native"))
    parser.add_argument("backend", choices=(BACKEND,))
    parser.add_argument("--config", required=True)
    from .wbc import WBC_APPLICATIONS
    parser.add_argument("--wbc", choices=tuple(WBC_APPLICATIONS), required=True)
    parser.set_defaults(task=None, reference_only=False, reference_bootstrap=False)
    parser.add_argument("--checkpoint", help="Explicit humaniom checkpoint")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=10200)
    parser.add_argument("--report")
    parser.add_argument("--seconds", type=float, default=None,
                        help="Optional live session time limit in seconds (default: unlimited)")
    parser.add_argument("--episodes", type=int, default=None,
                        help="The continuous G1 session accepts only 0 or no episode count")
    parser.add_argument("--timeout", type=float, default=30, help="Remote replay request timeout in seconds")
    parser.add_argument("--requests", type=int, default=3, help="Number of remote replay requests")
    parser.add_argument("--state-topic", default="/g1/robot_policy_deploy/robot/state")
    parser.add_argument("--image-topic", default="/g1/robot_policy_deploy/camera/head_rgb/image_raw/compressed")
    parser.add_argument("--head-layout", choices=("left", "stereo-left", "stereo"), help="Explicit ROS camera layout; never guessed")
    parser.add_argument("--geometry-head-pair", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--left-wrist-topic", default="/g1/robot_policy_deploy/camera/left_wrist_rgb/image_raw/compressed")
    parser.add_argument("--right-wrist-topic", default="/g1/robot_policy_deploy/camera/right_wrist_rgb/image_raw/compressed")
    parser.add_argument("--execute", action="store_true", help="Explicit real motor execution from an interactive terminal")
    parser.add_argument("--body-only", action="store_true",
                        help="Pose48/state34: retain model outputs but do not create a hand command writer")
    parser.add_argument("--client-contract", help="Explicit external-model client identity; no VLA weights on this host")
    parser.add_argument("--publish-client-identity", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--robot-ssh", help="Workstation launch: SSH host alias for the WBC host")
    parser.add_argument("--robot-root", help="Explicit deployment root on the WBC host")
    parser.add_argument("--robot-python", default=".venv/bin/python")
    parser.add_argument("--robot-config", help="Robot-local G1 configuration path")
    parser.add_argument("--robot-contract", help="Robot-local external-model client contract path")
    parser.add_argument("--native-init-blend", action="store_true",
                        help="Use native 3-second measured-to-default INIT without the extra joint-distance gate")
    parser.add_argument("--nic", help="Actual G1 DDS interface; never autodetected")
    parser.add_argument("--teleop", action="store_true", help="Unsupported in the continuous G1 session")
    parser.add_argument("--camera-host", default="127.0.0.1")
    parser.add_argument("--camera-source", choices=("native-zmq", "ros"), default="native-zmq",
                        help="Launch camera transport. The native bridge supplies measured body feedback")
    parser.add_argument("--camera-python", default=".venv/bin/python", help="ROS camera worker Python, with sourced ROS dependencies")
    parser.add_argument("--camera-port", type=int, default=5555)
    parser.add_argument("--pose-port", type=int, default=5556)
    parser.add_argument("--state-port", type=int, default=5557)
    parser.add_argument("--hand-state-port", type=int, default=5558)
    parser.add_argument("--hand-transport", choices=("rpd", "sim2real", "logoscpp"), default="rpd",
                        help="Explicit canonical-radian Revo2 ROS package and topic profile")
    parser.add_argument("--hand-command-port", type=int, default=5559)
    parser.add_argument("--video-dir", default="runs/inference/unitree_g1/videos")
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument("--no-video", action="store_true", help="Disable video recording")
    recording.add_argument("--record-video", dest="no_video", action="store_false",
                           help="Enable video recording for this session")
    parser.set_defaults(no_video=False)
    parser.add_argument("--input", help=argparse.SUPPRESS)
    parser.add_argument("--output", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.mode == "remote-check":
        from .remote import probe
        return probe(args)
    if args.mode == "remote-replay" and not args.robot_ssh:
        parser.error("remote-replay requires the explicit workstation/robot split configuration")
    if args.robot_ssh:
        from .remote import launch
        return launch(args)
    from .wbc import dispatch_wbc
    return dispatch_wbc(args)
