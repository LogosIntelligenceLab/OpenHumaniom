"""Serve a checkpoint-owned Policy through SIMPLE's NumPy JSON protocol."""

from __future__ import annotations

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
from pathlib import Path

import numpy as np


IMAGE_KEY = "observation.images.egocentric"


def checkpoint_id(root: Path) -> str:
    """Identify the selected directory without publishing its local path."""
    return hashlib.sha256(str(root.resolve()).encode()).hexdigest()


def decode_array(value: dict):
    if "__numpy__" not in value:
        return value
    dtype = np.dtype(value["dtype"])
    if dtype.kind not in "buif":
        raise ValueError("Only numeric arrays are supported")
    return np.frombuffer(base64.b64decode(value["__numpy__"], validate=True),
                         dtype=dtype).reshape(value["shape"]).copy()


def encode_array(value):
    if not isinstance(value, (np.ndarray, np.generic)):
        raise TypeError(f"Unsupported JSON value: {type(value)}")
    value = np.ascontiguousarray(value)
    return {"__numpy__": base64.b64encode(value.tobytes()).decode(),
            "dtype": value.dtype.str, "shape": list(value.shape)}


def validate_checkpoint(root: Path, *, native: bool = False) -> dict:
    """Reject mismatched or incomplete inference contracts before loading weights."""
    from humaniom.serve.loaders.simple_unified import inspect_checkpoint, read_mean_std

    if native:
        return inspect_checkpoint(root)
    config = json.loads((root / "processor_config.json").read_text())
    if config["image"]["order"] != [IMAGE_KEY]:
        raise ValueError("SIMPLE requires exactly the egocentric head camera")
    action, state = config["action"], config["state"]
    if (action["dim"], action["output_dim"], action["steps"]) != (36, 36, 80):
        raise ValueError("Expected action36 with 80 steps")
    if action["layout"] != "simple_36" or action["output_layout"] not in {"simple_36", "checkpoint"}:
        raise ValueError("Expected the native SIMPLE action layout")
    if action["active_indices"] != list(range(36)):
        raise ValueError("All 36 native action dimensions must be active")
    if not state["enabled"] or not state["required"] or state["dim"] != 32:
        raise ValueError("Expected required state32")
    if config["identity"]["robot_name"] != "unitree_g1":
        raise ValueError("Expected checkpoint-local unitree_g1 identity")
    video = config["video"]
    if (video["height"], video["width"], video["history_frames"], video["future_frames"]) != (224, 384, 0, 16):
        raise ValueError("Processor video contract differs from the SIMPLE training recipe")
    read_mean_std(root, config["artifacts"])
    return {"processor": config}


def predict_request(policy, request: dict, *, action_exec_horizon: int = 30) -> dict:
    """Pass physical state to the processor and return physical action targets."""
    if not 1 <= action_exec_horizon <= 80:
        raise ValueError("action_exec_horizon must be in [1, 80]")
    if request["dataset_name"] != "simple":
        raise ValueError("Expected dataset_name=simple")
    image = np.asarray(request["image"]["rgb_head_stereo_left"])
    state = np.asarray(request["state"]["states"], dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an HWC uint8 RGB image")
    if state.shape != (1, 32) or not np.isfinite(state).all():
        raise ValueError("Expected finite physical state with shape (1, 32)")
    instruction = request["instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Expected a nonempty task instruction")
    if request.get("history", {}).get("reset", False):
        policy.reset()
    result = policy.predict({"images": {IMAGE_KEY: image}, "state": state[0],
                             "task": instruction, "robot_name": "unitree_g1"})
    action = np.asarray(result["actions"], dtype=np.float32)
    if action.shape != (80, 36) or not np.isfinite(action).all():
        raise ValueError("Expected finite, denormalized actions with shape (80, 36)")
    return {"action": action[:action_exec_horizon], "err": 0.0,
            "traj_image": np.zeros((1, 1, 3), dtype=np.uint8)}


def make_handler(policy, metadata: dict, *, action_exec_horizon: int = 30):
    health = {key: metadata[key] for key in (
        "protocol", "checkpoint_id", "action_exec_horizon", "prediction_horizon",
        "action_fps", "execution", "denoising_steps", "seed",
    ) if key in metadata}

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, value: dict) -> None:
            body = json.dumps(value, default=encode_array, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self.respond(200, health)
            elif self.path == "/info":
                self.respond(200, {"policy": "humaniom"})
            else:
                self.respond(404, {"error": "Unknown route"})

        def do_POST(self) -> None:
            if self.path != "/act":
                self.respond(404, {"error": "Unknown route"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32 * 1024 * 1024:
                    raise ValueError("Invalid request size")
                request = json.loads(self.rfile.read(length), object_hook=decode_array)
                self.respond(200, predict_request(policy, request, action_exec_horizon=action_exec_horizon))
            except Exception:
                logging.exception("SIMPLE policy request failed")
                self.respond(500, {"error": "SIMPLE policy request failed"})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Self-describing portable release")
    parser.add_argument("--inference-config", type=Path)
    parser.add_argument("--training-checkpoint", action="store_true", help="Use the SIMPLE Unified training checkpoint profile")
    parser.add_argument("--steps", type=int, default=5, help="Denoising steps for native checkpoints")
    parser.add_argument("--xmove-task", help="Apply the single-task XMove input profile for this environment ID")
    parser.add_argument("--seed", type=int, default=42, help="Inference seed for native checkpoints")
    parser.add_argument("--action-exec-horizon", type=int, default=30,
                        help="Execute this prefix of each 80-step prediction (default: 30)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=21000)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = args.checkpoint.resolve()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if not 1 <= args.action_exec_horizon <= 80:
        parser.error("--action-exec-horizon must be in [1, 80]")
    if args.training_checkpoint and args.inference_config:
        parser.error("The native profile uses saved checkpoint contracts, not --inference-config")
    if args.training_checkpoint and not args.check_only:
        from humaniom.serve import Policy

        profile = Path(__file__).resolve().parents[3] / "configs/inference/simple/unified_training_checkpoint.yaml"
        policy = Policy.from_pretrained(
            root, config_path=profile, device=args.device,
            overrides=[f"performance.video_denoise_steps={args.steps}", f"runtime.seed={args.seed}"],
        )
        metadata = dict(policy.metadata)
    elif args.training_checkpoint:
        metadata = validate_checkpoint(root, native=True)
        metadata.update(denoising_steps=args.steps, seed=args.seed)
    else:
        from humaniom.serve.artifacts import CheckpointPackage

        metadata = validate_checkpoint(root)
        package = CheckpointPackage.from_pretrained(root)
        if not package.is_self_describing:
            raise ValueError("A self-describing SIMPLE inference release is required")
        package.require_capability("action_prediction", 1)
        package.validate_portable_code()
    metadata.update(protocol="humaniom.simple.action36.v1", checkpoint_id=checkpoint_id(root),
                    prediction_horizon=80, action_exec_horizon=args.action_exec_horizon,
                    action_fps=50, execution="prefix_then_replan")
    if args.check_only or args.training_checkpoint:
        print(json.dumps(metadata, indent=2), flush=True)
    if args.check_only:
        return
    if not args.training_checkpoint:
        from humaniom.serve import Policy

        policy = Policy.from_pretrained(root, config_path=args.inference_config, device=args.device)
        if policy.resolved_config.loader_key != "transformers_auto":
            raise ValueError("SIMPLE evaluation requires the checkpoint-owned Transformers processor")
    if args.xmove_task:
        from .xmove_input import XMovePolicy

        policy = XMovePolicy(policy, args.xmove_task, root, metadata)
        metadata["input_correction"] = "xmove-input-v1"
    handler = make_handler(policy, metadata, action_exec_horizon=args.action_exec_horizon)
    with HTTPServer((args.host, args.port), handler) as server:
        print(f"SIMPLE policy listening on {args.host}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
